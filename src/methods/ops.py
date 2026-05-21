from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from tensorly.tenalg.svd import svd_interface


def _to_int(value) -> int:
    return int(value)


def _truncated_svd_mac_count(shape: Sequence[int], rank: int) -> int:
    rows, cols = (_to_int(shape[0]), _to_int(shape[1]))
    return rows * cols * int(rank)


def _scale_rows_mac_count(num_rows: int, num_cols: int) -> int:
    return int(num_rows) * int(num_cols)


def _matmul_mac_count(left_shape: Sequence[int], right_shape: Sequence[int]) -> int:
    left_rows, inner = (_to_int(left_shape[0]), _to_int(left_shape[1]))
    right_rows, right_cols = (_to_int(right_shape[0]), _to_int(right_shape[1]))
    if inner != right_rows:
        raise ValueError(f"Incompatible matrix multiply shapes: {left_shape} and {right_shape}")
    return left_rows * right_cols * inner


@dataclass
class MacCounter:
    count: int = 0

    def add(self, mac_count: int) -> None:
        self.count += int(mac_count)

    def add_truncated_svd(self, shape: Sequence[int], rank: int) -> None:
        self.add(_truncated_svd_mac_count(shape, rank))

    def add_scale_rows(self, num_rows: int, num_cols: int) -> None:
        self.add(_scale_rows_mac_count(num_rows, num_cols))

    def add_matmul(self, left_shape: Sequence[int], right_shape: Sequence[int]) -> None:
        self.add(_matmul_mac_count(left_shape, right_shape))

    def counted_matmul(self, left, right):
        self.add_matmul(np.asarray(left).shape, np.asarray(right).shape)
        return left @ right

    def counted_scale_rows(self, values, matrix):
        values = np.asarray(values)
        matrix = np.asarray(matrix)
        self.add_scale_rows(values.size, matrix.shape[1])
        return np.reshape(values, (-1, 1)) * matrix

    def counted_svd_interface(
        self,
        matrix,
        *,
        n_eigenvecs: int | None = None,
        method: str = "truncated_svd",
        flip_sign: bool = False,
        **kwargs,
    ):
        matrix = np.asarray(matrix)
        rank = int(n_eigenvecs) if n_eigenvecs is not None else min(matrix.shape)
        self.add_truncated_svd(matrix.shape, rank)
        return svd_interface(
            matrix,
            n_eigenvecs=n_eigenvecs,
            method=method,
            flip_sign=flip_sign,
            **kwargs,
        )
