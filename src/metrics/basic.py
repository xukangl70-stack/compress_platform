"""Metrics implementations."""
from __future__ import annotations

from typing import Dict

import numpy as np


def nmse_db(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = y_true - y_pred
    num = np.sum(np.abs(error) ** 2)
    denom = np.sum(np.abs(y_true) ** 2) + 1e-12
    nmse = num / denom
    return float(10 * np.log10(nmse))


def compression_rate(original_params: int, compressed_params: int) -> Dict[str, float]:
    return float(compressed_params) / float(original_params)
