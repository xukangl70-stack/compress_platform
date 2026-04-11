from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from src.quantization.config import QuantizationRuntimeConfig, QuantizationSpec
from src.quantization.quantizer import requantize_tensor
from src.tnc import TensorNetwork
from src.types import Tensor


@dataclass
class RequantizationTrace:
    requantize_count: int
    records: list[dict[str, Any]]


@dataclass(frozen=True)
class ContractionStep:
    left_name: str
    right_name: str
    left_indices: tuple[str, ...]
    right_indices: tuple[str, ...]
    left_tensor: np.ndarray
    right_tensor: np.ndarray
    step_index: int
    total_steps: int


def iter_contraction_steps(network: TensorNetwork) -> Iterable[ContractionStep]:
    """Yield left-to-right contraction steps without quantization side effects."""

    nodes = [
        {
            "name": node.name,
            "indices": tuple(node.indices),
            "tensor": np.asarray(node.tensor),
        }
        for node in network.nodes
    ]
    if len(nodes) <= 1:
        return

    total_steps = len(nodes) - 1
    current = nodes[0]
    for step in range(1, len(nodes)):
        nxt = nodes[step]
        yield ContractionStep(
            left_name=str(current["name"]),
            right_name=str(nxt["name"]),
            left_indices=tuple(current["indices"]),
            right_indices=tuple(nxt["indices"]),
            left_tensor=np.asarray(current["tensor"]),
            right_tensor=np.asarray(nxt["tensor"]),
            step_index=step,
            total_steps=total_steps,
        )
        merged_tensor, merged_indices = _contract_pair(
            np.asarray(current["tensor"]),
            list(current["indices"]),
            np.asarray(nxt["tensor"]),
            list(nxt["indices"]),
        )
        current = {
            "name": f"{current['name']}__{nxt['name']}",
            "indices": tuple(merged_indices),
            "tensor": np.asarray(merged_tensor),
        }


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


def apply_requant_policy(
    tensor: np.ndarray,
    spec: QuantizationSpec,
    *,
    policy: str,
    stage: str,
    context: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Apply requantization hook based on policy and stage."""

    policy_key = str(policy).lower()
    should_apply = (
        (policy_key == "per_core" and stage == "node_input")
        or (policy_key == "per_step" and stage == "step_output")
        or (policy_key == "final_only" and stage == "final_output")
    )
    if not should_apply:
        return np.asarray(tensor), None

    q = requantize_tensor(np.asarray(tensor), spec)
    record = {
        "policy": policy_key,
        "stage": stage,
        "quant_saturation_ratio": q.meta.get("quant_saturation_ratio"),
        "quant_step_size_real": q.meta.get("quant_step_size_real"),
        "quant_step_size_imag": q.meta.get("quant_step_size_imag"),
    }
    if context:
        record.update(context)
    return np.asarray(q.dequantized), record


def contract_steps_with_hooks(
    network: TensorNetwork,
    spec: QuantizationSpec,
    *,
    policy: str = "none",
) -> tuple[Tensor, RequantizationTrace]:
    """Run contraction executor and insert requant hooks per policy."""

    policy_key = str(policy).lower()
    if policy_key == "none":
        dense = network.contract().dense
        return Tensor(shape=np.asarray(dense).shape, dense=np.asarray(dense)), RequantizationTrace(0, [])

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
        return Tensor(shape=dense.shape, dense=dense), RequantizationTrace(0, [])

    if policy_key == "per_core":
        for item in nodes:
            q_tensor, record = apply_requant_policy(
                np.asarray(item["tensor"]),
                spec,
                policy=policy_key,
                stage="node_input",
                context={"node": item["name"]},
            )
            item["tensor"] = q_tensor
            if record is not None:
                count += 1
                record["step"] = count
                trace.append(record)

    current = nodes[0]
    for pos, nxt in enumerate(nodes[1:], start=1):
        merged_tensor, merged_indices = _contract_pair(
            np.asarray(current["tensor"]),
            list(current["indices"]),
            np.asarray(nxt["tensor"]),
            list(nxt["indices"]),
        )
        merged_tensor, record = apply_requant_policy(
            np.asarray(merged_tensor),
            spec,
            policy=policy_key,
            stage="step_output",
            context={"node_pair": [str(current["name"]), str(nxt["name"])], "pair_index": pos},
        )
        if record is not None:
            count += 1
            record["step"] = count
            trace.append(record)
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

    dense, record = apply_requant_policy(
        np.asarray(dense),
        spec,
        policy=policy_key,
        stage="final_output",
        context={"node": "final_tensor"},
    )
    if record is not None:
        count += 1
        record["step"] = count
        trace.append(record)

    return Tensor(shape=dense.shape, dense=np.asarray(dense)), RequantizationTrace(count, trace)


def maybe_apply_process_requant(
    network: TensorNetwork,
    runtime: QuantizationRuntimeConfig,
) -> tuple[Tensor, RequantizationTrace]:
    """Entry hook used by reconstructors for process requantization."""

    if not runtime.enabled or not runtime.process_requant or runtime.requant_policy == "none":
        dense = network.contract().dense
        return (
            Tensor(shape=np.asarray(dense).shape, dense=np.asarray(dense)),
            RequantizationTrace(requantize_count=0, records=[]),
        )

    spec = runtime.build_spec(granularity=runtime.process_granularity)
    return contract_steps_with_hooks(network, spec, policy=runtime.requant_policy)


def contract_with_requantization(
    network: TensorNetwork,
    spec: QuantizationSpec,
    policy: str = "none",
) -> tuple[Tensor, RequantizationTrace]:
    """Backward-compatible wrapper for existing callers."""

    return contract_steps_with_hooks(network, spec, policy=policy)
