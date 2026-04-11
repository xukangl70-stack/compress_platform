from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.quantization.config import QuantizationSpec
from src.quantization.quantizer import requantize_tensor
from src.tnc import TensorNetwork
from src.types import Tensor


@dataclass
class RequantizationTrace:
    requantize_count: int
    records: list[dict[str, Any]]


def _contract_pair(
    left_tensor: np.ndarray,
    left_indices: list[str],
    right_tensor: np.ndarray,
    right_indices: list[str],
) -> tuple[np.ndarray, list[str]]:
    shared = [idx for idx in left_indices if idx in right_indices]
    if not shared:
        dense = np.tensordot(left_tensor, right_tensor, axes=0)
        return np.asarray(dense), list(left_indices) + list(right_indices)

    left_axes = [left_indices.index(idx) for idx in shared]
    right_axes = [right_indices.index(idx) for idx in shared]
    dense = np.tensordot(left_tensor, right_tensor, axes=(left_axes, right_axes))
    remaining_left = [idx for idx in left_indices if idx not in shared]
    remaining_right = [idx for idx in right_indices if idx not in shared]
    return np.asarray(dense), remaining_left + remaining_right


def contract_with_requantization(
    network: TensorNetwork,
    spec: QuantizationSpec,
    policy: str = "none",
) -> tuple[Tensor, RequantizationTrace]:
    policy_key = str(policy).lower()
    nodes = [
        {
            "name": node.name,
            "indices": list(node.indices),
            "tensor": np.asarray(node.tensor),
        }
        for node in network.nodes
    ]

    trace: list[dict[str, Any]] = []
    count = 0

    if not nodes:
        dense = np.array(0.0, dtype=np.float64)
        return Tensor(shape=dense.shape, dense=dense), RequantizationTrace(requantize_count=0, records=[])

    if policy_key == "per_core":
        for item in nodes:
            q = requantize_tensor(item["tensor"], spec)
            item["tensor"] = np.asarray(q.dequantized)
            count += 1
            trace.append(
                {
                    "policy": policy_key,
                    "step": count,
                    "node": item["name"],
                    "quant_saturation_ratio": q.meta.get("quant_saturation_ratio"),
                    "quant_step_size_real": q.meta.get("quant_step_size_real"),
                    "quant_step_size_imag": q.meta.get("quant_step_size_imag"),
                }
            )

    current = nodes[0]
    for pos, nxt in enumerate(nodes[1:], start=1):
        merged_tensor, merged_indices = _contract_pair(
            np.asarray(current["tensor"]),
            list(current["indices"]),
            np.asarray(nxt["tensor"]),
            list(nxt["indices"]),
        )
        if policy_key == "per_step":
            q = requantize_tensor(merged_tensor, spec)
            merged_tensor = np.asarray(q.dequantized)
            count += 1
            trace.append(
                {
                    "policy": policy_key,
                    "step": count,
                    "node_pair": [str(current["name"]), str(nxt["name"])],
                    "pair_index": pos,
                    "quant_saturation_ratio": q.meta.get("quant_saturation_ratio"),
                    "quant_step_size_real": q.meta.get("quant_step_size_real"),
                    "quant_step_size_imag": q.meta.get("quant_step_size_imag"),
                }
            )

        current = {
            "name": f"{current['name']}__{nxt['name']}",
            "indices": merged_indices,
            "tensor": merged_tensor,
        }

    dense = np.asarray(current["tensor"])
    current_indices = list(current["indices"])
    if tuple(current_indices) != tuple(network.output_indices):
        perm = [current_indices.index(idx) for idx in network.output_indices]
        dense = np.transpose(dense, perm)

    if policy_key == "final_only":
        q = requantize_tensor(dense, spec)
        dense = np.asarray(q.dequantized)
        count += 1
        trace.append(
            {
                "policy": policy_key,
                "step": count,
                "node": "final_tensor",
                "quant_saturation_ratio": q.meta.get("quant_saturation_ratio"),
                "quant_step_size_real": q.meta.get("quant_step_size_real"),
                "quant_step_size_imag": q.meta.get("quant_step_size_imag"),
            }
        )

    return (
        Tensor(shape=dense.shape, dense=np.asarray(dense)),
        RequantizationTrace(requantize_count=count, records=trace),
    )
