from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.quantization.config import QuantizationRuntimeConfig
from src.quantization.quantizer import quantize_tensor


@dataclass
class ParamStorageQuantResult:
    """Quantized parameter-storage simulation result.

    Notes:
    - `param_bits` and `effective_storage_bits` are analysis metrics.
    - This module does not perform physical bit-packing or binary serialization.
    """

    enabled: bool
    tensors: list[np.ndarray]
    records: list[dict[str, Any]]
    stats: dict[str, Any]


def _meta_scale_count(meta: dict[str, Any]) -> int:
    count = 0
    for key in ("scale_real", "scale_imag"):
        value = meta.get(key)
        if value is None:
            continue
        count += int(np.asarray(value).size)
    return count


def quantize_param_storage(
    params: list[tuple[str, str, np.ndarray]],
    runtime: QuantizationRuntimeConfig,
    *,
    granularity: str | None = None,
) -> ParamStorageQuantResult:
    """Quantize parameter tensors for full_process_quant storage simulation."""

    quant_enabled = bool(runtime.enabled and runtime.mode == "full_process_quant" and runtime.param_quant)
    float_bits = 0
    quant_bits = 0
    scale_count = 0
    sat_values: list[float] = []
    records: list[dict[str, Any]] = []
    output_tensors: list[np.ndarray] = []

    target_granularity = str(granularity or runtime.param_granularity or runtime.granularity)
    spec = runtime.build_spec(granularity=target_granularity)

    for name, kind, value in params:
        value_np = np.asarray(value)
        float_bits += int(value_np.size * value_np.dtype.itemsize * 8)
        record = {
            "name": str(name),
            "kind": str(kind),
            "float_tensor": np.array(value_np, copy=True),
        }

        if quant_enabled:
            q = quantize_tensor(value_np, spec)
            dq = np.asarray(q.dequantized)
            output_tensors.append(np.array(dq, copy=True))
            bits_per_elem = int(runtime.bitwidth) * (2 if np.iscomplexobj(value_np) else 1)
            quant_bits += int(value_np.size * bits_per_elem)
            scale_count += _meta_scale_count(q.meta)
            if q.meta.get("quant_saturation_ratio") is not None:
                sat_values.append(float(q.meta["quant_saturation_ratio"]))
            record.update(
                {
                    "quantized_tensor": np.array(np.asarray(q.quantized), copy=True),
                    "dequantized_tensor": np.array(dq, copy=True),
                    "quant_meta": dict(q.meta),
                }
            )
        else:
            output_tensors.append(np.array(value_np, copy=True))
            record.update(
                {
                    "quantized_tensor": None,
                    "dequantized_tensor": np.array(value_np, copy=True),
                    "quant_meta": None,
                }
            )
        records.append(record)

    effective_bits = int(quant_bits + scale_count * 32) if quant_enabled else int(float_bits)
    stats = {
        "param_quant_enabled": quant_enabled,
        "param_quant_granularity": target_granularity,
        "float_param_count": int(sum(np.asarray(v).size for _, _, v in params)),
        "float_param_bits": int(float_bits),
        "param_bits": int(quant_bits if quant_enabled else float_bits),
        "effective_storage_bits": int(effective_bits),
        "param_quant_saturation_ratio": float(np.mean(sat_values)) if sat_values else 0.0,
    }
    return ParamStorageQuantResult(
        enabled=quant_enabled,
        tensors=output_tensors,
        records=records,
        stats=stats,
    )
