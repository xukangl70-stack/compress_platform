from __future__ import annotations

from typing import Any

import numpy as np
from tensorly.decomposition import tucker

from src.methods.base import BaseCompressMethod
from src.quantization import QuantizationRuntimeConfig, merge_quant_config, quantize_param_storage
from src.tnc import TensorNetwork, TensorNetworkNode
from src.types import Tensor


class TuckerCompression(BaseCompressMethod):
    """Tucker decomposition with optional parameter quantization."""

    def __init__(self, **method_cfg: Any) -> None:
        super().__init__(**method_cfg)
        self.param_records: list[dict[str, Any]] = []
        self.storage_stats: dict[str, Any] = {}

    def fit(self, data: Tensor, logcallback) -> None:
        dense = np.asarray(data.dense)
        ranks = tuple(int(v) for v in self.cfg["ranks"])
        if len(ranks) != dense.ndim:
            raise ValueError(f"Tucker ranks length must match tensor ndim, got {len(ranks)} vs {dense.ndim}")

        core, factors = tucker(
            dense,
            rank=ranks,
            init=self.cfg.get("init", "svd"),
            n_iter_max=int(self.cfg.get("n_iter_max", 50)),
            tol=float(self.cfg.get("tol", 1e-5)),
            random_state=0,
        )

        self.core_float = np.asarray(core)
        self.factors_float = [np.asarray(factor) for factor in factors]
        self._build_param_storage()
        self.fitted = True

        if logcallback is not None:
            logcallback.addlog(
                {
                    "method": "tucker",
                    "ranks": list(ranks),
                    "params": int(self.get_num_params()),
                    "param_quant_enabled": bool(self.storage_stats.get("param_quant_enabled", False)),
                }
            )

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.factors)))
        core_indices = tuple(f"tucker_rank_{mode}" for mode in range(len(self.factors)))
        nodes: list[TensorNetworkNode] = [
            TensorNetworkNode(
                name="tucker_core",
                tensor=np.asarray(self.core),
                indices=core_indices,
            )
        ]

        for mode, factor in enumerate(self.factors):
            nodes.append(
                TensorNetworkNode(
                    name=f"tucker_factor_{mode}",
                    tensor=np.asarray(factor),
                    indices=(output_indices[mode], core_indices[mode]),
                )
            )

        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    def get_num_params(self) -> int:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_num_params.")
        count = int(np.asarray(self.core).size)
        for factor in self.factors:
            count += int(np.asarray(factor).size)
        return count

    def get_storage_stats(self) -> dict[str, Any]:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_storage_stats.")
        return dict(self.storage_stats)

    def get_param_records(self) -> list[dict[str, Any]]:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_param_records.")
        return list(self.param_records)

    def _build_param_storage(self) -> None:
        runtime_base = QuantizationRuntimeConfig(**self.quant_cfg) if self.quant_cfg else QuantizationRuntimeConfig()
        runtime_payload = merge_quant_config(runtime_base.to_dict(), self.cfg.get("quant"))
        runtime = QuantizationRuntimeConfig(**runtime_payload)
        params: list[tuple[str, str, np.ndarray]] = [("core", "core", np.asarray(self.core_float))]
        params.extend((f"factor_{idx}", "factor", np.asarray(factor)) for idx, factor in enumerate(self.factors_float))
        result = quantize_param_storage(
            params,
            runtime,
            granularity=str(runtime.param_granularity or runtime.granularity),
        )
        self.param_records = list(result.records)
        self.storage_stats = dict(result.stats)
        self.core = np.array(result.tensors[0], copy=True)
        self.factors = [np.array(item, copy=True) for item in result.tensors[1:]]
