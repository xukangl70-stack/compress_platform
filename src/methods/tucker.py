from __future__ import annotations

from typing import Any

import numpy as np
from tensorly.decomposition import tucker

from src.methods.base import BaseCompressMethod
from src.quantization import QuantizationRuntimeConfig, merge_quant_config, quantize_tensor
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

    @staticmethod
    def _meta_scale_count(meta: dict[str, Any]) -> int:
        count = 0
        for key in ("scale_real", "scale_imag"):
            value = meta.get(key)
            if value is None:
                continue
            count += int(np.asarray(value).size)
        return count

    def _build_param_storage(self) -> None:
        runtime_base = QuantizationRuntimeConfig(**self.quant_cfg) if self.quant_cfg else QuantizationRuntimeConfig()
        runtime_payload = merge_quant_config(runtime_base.to_dict(), self.cfg.get("quant"))
        runtime = QuantizationRuntimeConfig(**runtime_payload)

        param_quant_enabled = bool(runtime.enabled and runtime.param_quant and runtime.mode == "full_process_quant")
        self.param_records = []
        sat_values: list[float] = []

        float_bits = 0
        quant_bits = 0
        scale_count = 0

        core_granularity = str(runtime.param_granularity or "per_core")
        factor_granularity = str(runtime.param_granularity or "per_factor")
        core_spec = runtime.build_spec(granularity=core_granularity)
        factor_spec = runtime.build_spec(granularity=factor_granularity)

        core_np = np.asarray(self.core_float)
        float_bits += int(core_np.size * core_np.dtype.itemsize * 8)
        if param_quant_enabled:
            q_core = quantize_tensor(core_np, core_spec)
            self.core = np.asarray(q_core.dequantized)
            quant_bits += int(core_np.size * int(runtime.bitwidth) * (2 if np.iscomplexobj(core_np) else 1))
            scale_count += self._meta_scale_count(q_core.meta)
            if q_core.meta.get("quant_saturation_ratio") is not None:
                sat_values.append(float(q_core.meta["quant_saturation_ratio"]))
            self.param_records.append(
                {
                    "name": "core",
                    "kind": "core",
                    "float_tensor": np.array(core_np, copy=True),
                    "quantized_tensor": np.array(np.asarray(q_core.quantized), copy=True),
                    "dequantized_tensor": np.array(np.asarray(q_core.dequantized), copy=True),
                    "quant_meta": dict(q_core.meta),
                }
            )
        else:
            self.core = np.array(core_np, copy=True)
            self.param_records.append(
                {
                    "name": "core",
                    "kind": "core",
                    "float_tensor": np.array(core_np, copy=True),
                    "quantized_tensor": None,
                    "dequantized_tensor": np.array(core_np, copy=True),
                    "quant_meta": None,
                }
            )

        self.factors = []
        for idx, factor in enumerate(self.factors_float):
            fac_np = np.asarray(factor)
            float_bits += int(fac_np.size * fac_np.dtype.itemsize * 8)
            if param_quant_enabled:
                q_factor = quantize_tensor(fac_np, factor_spec)
                deq = np.asarray(q_factor.dequantized)
                self.factors.append(np.array(deq, copy=True))
                quant_bits += int(fac_np.size * int(runtime.bitwidth) * (2 if np.iscomplexobj(fac_np) else 1))
                scale_count += self._meta_scale_count(q_factor.meta)
                if q_factor.meta.get("quant_saturation_ratio") is not None:
                    sat_values.append(float(q_factor.meta["quant_saturation_ratio"]))
                self.param_records.append(
                    {
                        "name": f"factor_{idx}",
                        "kind": "factor",
                        "float_tensor": np.array(fac_np, copy=True),
                        "quantized_tensor": np.array(np.asarray(q_factor.quantized), copy=True),
                        "dequantized_tensor": np.array(deq, copy=True),
                        "quant_meta": dict(q_factor.meta),
                    }
                )
            else:
                self.factors.append(np.array(fac_np, copy=True))
                self.param_records.append(
                    {
                        "name": f"factor_{idx}",
                        "kind": "factor",
                        "float_tensor": np.array(fac_np, copy=True),
                        "quantized_tensor": None,
                        "dequantized_tensor": np.array(fac_np, copy=True),
                        "quant_meta": None,
                    }
                )

        effective_bits = int(quant_bits + scale_count * 32) if param_quant_enabled else int(float_bits)
        float_param_count = int(np.asarray(self.core_float).size + sum(np.asarray(f).size for f in self.factors_float))
        self.storage_stats = {
            "param_quant_enabled": param_quant_enabled,
            "param_quant_granularity": str(runtime.param_granularity),
            "float_param_count": float_param_count,
            "float_param_bits": int(float_bits),
            "param_bits": int(quant_bits if param_quant_enabled else float_bits),
            "effective_storage_bits": int(effective_bits),
            "param_quant_saturation_ratio": float(np.mean(sat_values)) if sat_values else 0.0,
        }
