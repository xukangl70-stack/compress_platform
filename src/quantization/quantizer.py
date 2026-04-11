from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.quantization.config import QuantizationSpec
from src.quantization.utils import (
    from_numpy_like,
    quantize_real_array,
    resolve_axis,
    scale_from_values,
    scalar_summary,
    to_numpy,
)


@dataclass
class QuantizationResult:
    """Quantization payload with integer code and metadata."""

    quantized: Any
    dequantized: Any
    meta: dict[str, Any]


class ComplexUniformQuantizer:
    """Symmetric uniform quantizer for real/complex tensors."""

    def __init__(self, spec: QuantizationSpec) -> None:
        self.spec = spec

    def quantize(self, x: Any) -> QuantizationResult:
        x_np = to_numpy(x)
        granularity = str(self.spec.granularity).lower()

        if np.iscomplexobj(x_np):
            result = self._quantize_complex(x_np, granularity)
        else:
            result = self._quantize_real(x_np, granularity)

        return QuantizationResult(
            quantized=from_numpy_like(result["quantized"], x),
            dequantized=from_numpy_like(result["dequantized"], x),
            meta=result["meta"],
        )

    def dequantize(self, qx: Any, meta: dict[str, Any]) -> Any:
        q_np = to_numpy(qx)
        is_complex = bool(meta.get("is_complex", False))
        if is_complex:
            scale_real = np.asarray(meta["scale_real"], dtype=np.float64)
            scale_imag = np.asarray(meta["scale_imag"], dtype=np.float64)
            deq = np.real(q_np).astype(np.float64) * scale_real + 1j * np.imag(q_np).astype(np.float64) * scale_imag
        else:
            scale_real = np.asarray(meta["scale_real"], dtype=np.float64)
            deq = np.asarray(q_np).astype(np.float64) * scale_real
        return from_numpy_like(np.asarray(deq), qx)

    def requantize(self, x: Any) -> QuantizationResult:
        return self.quantize(x)

    def _quantize_real(self, x_np: np.ndarray, granularity: str) -> dict[str, Any]:
        if granularity == "per_mode":
            axis = resolve_axis(int(self.spec.mode_axis), x_np.ndim)
            reduce_axes = tuple(i for i in range(x_np.ndim) if i != axis)
            local_abs = np.abs(np.asarray(x_np))
            if str(self.spec.scale_strategy).lower() == "max_abs":
                dynamic = np.max(local_abs, axis=reduce_axes, keepdims=True)
            elif str(self.spec.scale_strategy).lower() == "std_based":
                dynamic = np.std(np.asarray(x_np), axis=reduce_axes, keepdims=True) * float(self.spec.std_factor)
            elif str(self.spec.scale_strategy).lower() == "percentile":
                pct = float(np.clip(float(self.spec.percentile) * 100.0, 0.0, 100.0))
                dynamic = np.percentile(local_abs, pct, axis=reduce_axes, keepdims=True)
            else:
                raise ValueError(f"Unsupported scale strategy: {self.spec.scale_strategy}")
            scale = dynamic / float(max(int(self.spec.qmax), 1))
            scale = np.where(scale <= np.finfo(np.float64).tiny, 1.0, scale)
        else:
            scale = scale_from_values(np.asarray(x_np), self.spec)

        q, deq, sat = quantize_real_array(np.asarray(x_np), scale, self.spec)
        return {
            "quantized": np.asarray(q),
            "dequantized": np.asarray(deq),
            "meta": {
                "is_complex": False,
                "dtype": str(x_np.dtype),
                "bitwidth": int(self.spec.bitwidth),
                "qmin": int(self.spec.qmin),
                "qmax": int(self.spec.qmax),
                "codebook": str(self.spec.codebook),
                "scale_strategy": str(self.spec.scale_strategy),
                "granularity": str(granularity),
                "scale_real": np.asarray(scale).tolist() if np.asarray(scale).ndim > 0 else float(np.asarray(scale)),
                "scale_imag": None,
                "quant_saturation_ratio": float(sat),
                "quant_step_size_real": float(scalar_summary(scale) or 0.0),
                "quant_step_size_imag": None,
            },
        }

    def _quantize_complex(self, x_np: np.ndarray, granularity: str) -> dict[str, Any]:
        real = np.real(np.asarray(x_np))
        imag = np.imag(np.asarray(x_np))

        scale_real: np.ndarray | float
        scale_imag: np.ndarray | float

        if granularity == "per_tensor":
            stacked = np.concatenate([real.reshape(-1), imag.reshape(-1)])
            shared = scale_from_values(stacked, self.spec)
            scale_real = shared
            scale_imag = shared
        elif granularity in {"per_component", "per_core", "per_factor"}:
            scale_real = scale_from_values(real, self.spec)
            scale_imag = scale_from_values(imag, self.spec)
        elif granularity == "per_mode":
            axis = resolve_axis(int(self.spec.mode_axis), x_np.ndim)
            reduce_axes = tuple(i for i in range(x_np.ndim) if i != axis)

            if str(self.spec.scale_strategy).lower() == "max_abs":
                range_real = np.max(np.abs(real), axis=reduce_axes, keepdims=True)
                range_imag = np.max(np.abs(imag), axis=reduce_axes, keepdims=True)
            elif str(self.spec.scale_strategy).lower() == "std_based":
                range_real = np.std(real, axis=reduce_axes, keepdims=True) * float(self.spec.std_factor)
                range_imag = np.std(imag, axis=reduce_axes, keepdims=True) * float(self.spec.std_factor)
            elif str(self.spec.scale_strategy).lower() == "percentile":
                pct = float(np.clip(float(self.spec.percentile) * 100.0, 0.0, 100.0))
                range_real = np.percentile(np.abs(real), pct, axis=reduce_axes, keepdims=True)
                range_imag = np.percentile(np.abs(imag), pct, axis=reduce_axes, keepdims=True)
            else:
                raise ValueError(f"Unsupported scale strategy: {self.spec.scale_strategy}")

            denom = float(max(int(self.spec.qmax), 1))
            scale_real = np.where(range_real / denom <= np.finfo(np.float64).tiny, 1.0, range_real / denom)
            scale_imag = np.where(range_imag / denom <= np.finfo(np.float64).tiny, 1.0, range_imag / denom)
        else:
            raise ValueError(f"Unsupported quantization granularity: {granularity}")

        q_real, deq_real, sat_real = quantize_real_array(real, scale_real, self.spec)
        q_imag, deq_imag, sat_imag = quantize_real_array(imag, scale_imag, self.spec)

        q_complex = np.asarray(q_real, dtype=np.float64) + 1j * np.asarray(q_imag, dtype=np.float64)
        deq_complex = np.asarray(deq_real, dtype=np.float64) + 1j * np.asarray(deq_imag, dtype=np.float64)

        return {
            "quantized": np.asarray(q_complex),
            "dequantized": np.asarray(deq_complex),
            "meta": {
                "is_complex": True,
                "dtype": str(x_np.dtype),
                "bitwidth": int(self.spec.bitwidth),
                "qmin": int(self.spec.qmin),
                "qmax": int(self.spec.qmax),
                "codebook": str(self.spec.codebook),
                "scale_strategy": str(self.spec.scale_strategy),
                "granularity": str(granularity),
                "scale_real": np.asarray(scale_real).tolist() if np.asarray(scale_real).ndim > 0 else float(np.asarray(scale_real)),
                "scale_imag": np.asarray(scale_imag).tolist() if np.asarray(scale_imag).ndim > 0 else float(np.asarray(scale_imag)),
                "quant_saturation_ratio": float(0.5 * (sat_real + sat_imag)),
                "quant_saturation_ratio_real": float(sat_real),
                "quant_saturation_ratio_imag": float(sat_imag),
                "quant_step_size_real": float(scalar_summary(scale_real) or 0.0),
                "quant_step_size_imag": float(scalar_summary(scale_imag) or 0.0),
            },
        }


def quantize_tensor(x: Any, spec: QuantizationSpec) -> QuantizationResult:
    quantizer = ComplexUniformQuantizer(spec)
    return quantizer.quantize(x)


def dequantize_tensor(qx: Any, meta: dict[str, Any]) -> Any:
    quantizer = ComplexUniformQuantizer(
        QuantizationSpec(
            enabled=True,
            bitwidth=int(meta.get("bitwidth", 6)),
            qmin=int(meta.get("qmin", -31)),
            qmax=int(meta.get("qmax", 31)),
        )
    )
    return quantizer.dequantize(qx, meta)


def requantize_tensor(x: Any, spec: QuantizationSpec) -> QuantizationResult:
    quantizer = ComplexUniformQuantizer(spec)
    return quantizer.requantize(x)
