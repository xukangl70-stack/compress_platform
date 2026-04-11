from __future__ import annotations

from typing import Any

import numpy as np

from src.quantization.config import QuantizationSpec

try:  # pragma: no cover - optional dependency
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


def is_torch_tensor(value: Any) -> bool:
    return bool(torch is not None and isinstance(value, torch.Tensor))


def to_numpy(value: Any) -> np.ndarray:
    if is_torch_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def from_numpy_like(array: np.ndarray, like: Any) -> Any:
    if is_torch_tensor(like):
        tensor = torch.from_numpy(np.asarray(array))
        return tensor.to(device=like.device)
    return np.asarray(array)


def resolve_axis(axis: int, ndim: int) -> int:
    if ndim <= 0:
        return 0
    return int(axis) % int(ndim)


def _safe_scale(scale: np.ndarray | float) -> np.ndarray:
    scale_np = np.asarray(scale, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    return np.where(scale_np <= tiny, 1.0, scale_np)


def dynamic_range_from_values(values: np.ndarray, spec: QuantizationSpec) -> np.ndarray:
    abs_values = np.abs(np.asarray(values))
    strategy = str(spec.scale_strategy).lower()
    if strategy == "max_abs":
        return np.max(abs_values)
    if strategy == "std_based":
        return np.std(np.asarray(values)) * float(spec.std_factor)
    if strategy == "percentile":
        pct = float(spec.percentile) * 100.0
        pct = float(np.clip(pct, 0.0, 100.0))
        return np.percentile(abs_values, pct)
    raise ValueError(f"Unsupported scale strategy: {spec.scale_strategy}")


def scale_from_values(values: np.ndarray, spec: QuantizationSpec) -> np.ndarray:
    qmax = max(int(spec.qmax), 1)
    rng = np.asarray(dynamic_range_from_values(values, spec), dtype=np.float64)
    return _safe_scale(rng / float(qmax))


def quantize_real_array(
    values: np.ndarray,
    scale: np.ndarray | float,
    spec: QuantizationSpec,
) -> tuple[np.ndarray, np.ndarray, float]:
    scale_arr = _safe_scale(scale)
    q = np.rint(np.asarray(values, dtype=np.float64) / scale_arr).astype(np.int32)
    q = np.clip(q, int(spec.qmin), int(spec.qmax))
    dequant = np.asarray(q, dtype=np.float64) * scale_arr
    sat = np.logical_or(q == int(spec.qmin), q == int(spec.qmax))
    saturation_ratio = float(np.count_nonzero(sat) / sat.size) if sat.size else 0.0
    return q, dequant, saturation_ratio


def scalar_summary(value: np.ndarray | float | None) -> float | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return None
    return float(np.mean(arr))
