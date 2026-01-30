"""Shared data structures and type aliases."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np


@dataclass
class TensorData:
    """Container for tensor data.

    For sparse data, use indices (N, ndim) and values (N,).
    """

    shape: Tuple[int, ...]
    dense: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def astype(self, dtype) -> "TensorData":
        """Cast underlying numpy arrays to dtype."""
        def _cast(x):
            if x is None:
                return None
            if hasattr(x, "astype"):
                return x.astype(dtype)
            return x

        return TensorData(
            shape=self.shape,
            dense=_cast(self.dense),
            meta=dict(self.meta),
        )

    def num_params(self) -> int:
        """Return total number of elements represented by this tensor."""
        return int(np.prod(self.shape))


@dataclass
class Result:
    metrics: Dict[str, Any]
    history: Iterable[Dict[str, Any]]
    artifacts: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    seed: int
    device: str
    exp_name: str
    dataset: Dict[str, Any] = field(default_factory=dict)
    task: Dict[str, Any] = field(default_factory=dict)
    method: Dict[str, Any] = field(default_factory=dict)
