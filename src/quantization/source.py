from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.quantization.config import QuantizationRuntimeConfig
from src.quantization.quantizer import QuantizationResult, quantize_tensor


@dataclass
class SourceQuantResult:
    """Source quantization outputs for fit/eval splits."""

    fit_dense: np.ndarray
    eval_dense: np.ndarray
    fit_quant: QuantizationResult | None
    eval_quant: QuantizationResult | None


def maybe_apply_source_quant(
    fit_dense: Any,
    eval_dense: Any,
    runtime: QuantizationRuntimeConfig,
) -> SourceQuantResult:
    """Apply source quantization only when enabled, otherwise pass-through."""

    fit_np = np.asarray(fit_dense)
    eval_np = np.asarray(eval_dense)
    if not runtime.enabled or not runtime.input_quant:
        return SourceQuantResult(
            fit_dense=np.array(fit_np, copy=True),
            eval_dense=np.array(eval_np, copy=True),
            fit_quant=None,
            eval_quant=None,
        )

    spec = runtime.build_spec(granularity=runtime.input_granularity)
    fit_q = quantize_tensor(fit_np, spec)
    eval_q = quantize_tensor(eval_np, spec)
    return SourceQuantResult(
        fit_dense=np.asarray(fit_q.dequantized),
        eval_dense=np.asarray(eval_q.dequantized),
        fit_quant=fit_q,
        eval_quant=eval_q,
    )
