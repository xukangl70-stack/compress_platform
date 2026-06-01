from __future__ import annotations

from typing import Any

import numpy as np
from tensorly.tenalg.svd import svd_interface

from src.methods.base import BaseMethod
from src.methods.ops import MacCounter
from src.types import Array, Tensor, TensorNetwork, TensorNetworkNode


class MatrixSVDOps(MacCounter):
    def truncated_svd(self, matrix: Array, rank: int, svd_method: str):
        matrix = np.asarray(matrix)
        rank = min(int(rank), min(matrix.shape))
        self.add(int(matrix.shape[0] * matrix.shape[1] * rank))
        return svd_interface(
            matrix,
            n_eigenvecs=rank,
            method=svd_method,
            flip_sign=False,
        )

    def scale_columns(self, matrix: Array, values: Array) -> Array:
        matrix = np.asarray(matrix)
        values = np.asarray(values)
        self.add(int(matrix.shape[0] * values.size))
        return matrix * values.reshape(1, -1)


class MatrixSVDCompression(BaseMethod):
    ops_cls = MatrixSVDOps

    def _fit(self, data: Tensor) -> None:
        dense = np.asarray(data.dense)
        unfold_axis = int(self.cfg.get("unfold_axis", dense.ndim - 1))
        if not 0 <= unfold_axis < dense.ndim:
            raise ValueError(f"unfold_axis must be in [0, {dense.ndim - 1}], got {unfold_axis}.")

        rank = int(self.cfg["rank"])
        svd_method = str(self.cfg.get("svd_method", "truncated_svd"))
        order = tuple(axis for axis in range(dense.ndim) if axis != unfold_axis) + (unfold_axis,)
        matrix = np.transpose(dense, order).reshape(-1, dense.shape[unfold_axis])
        rank = min(rank, min(matrix.shape))

        u, s, vh = self.ops.truncated_svd(matrix, rank=rank, svd_method=svd_method)
        self.left = self.ops.scale_columns(u[:, :rank], s[:rank])
        self.right = np.asarray(vh[:rank, :])
        self.rank = int(rank)
        self.unfold_axis = unfold_axis
        self.rest_axes = tuple(axis for axis in range(dense.ndim) if axis != unfold_axis)
        self.rest_shape = tuple(int(dense.shape[axis]) for axis in self.rest_axes)
        self.original_shape = tuple(int(dim) for dim in dense.shape)

    def get_factors(self) -> dict[str, Array]:
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing factors.")
        return {
            "left": np.array(self.left, copy=True),
            "right": np.array(self.right, copy=True),
        }

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.original_shape)))
        rank_index = "matrix_svd_rank"
        left_tensor = np.asarray(self.left).reshape(*self.rest_shape, self.rank)
        right_tensor = np.asarray(self.right)
        left_indices = tuple(output_indices[axis] for axis in self.rest_axes) + (rank_index,)
        right_indices = (rank_index, output_indices[self.unfold_axis])
        return TensorNetwork(
            nodes=(
                TensorNetworkNode("matrix_svd_left", left_tensor, left_indices),
                TensorNetworkNode("matrix_svd_right", right_tensor, right_indices),
            ),
            output_indices=output_indices,
        )
