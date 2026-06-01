from __future__ import annotations

from typing import Sequence

import numpy as np
from tensorly.tenalg.svd import svd_interface

from src.methods.base import BaseMethod
from src.methods.ops import MacCounter
from src.types import Array, Tensor, TensorNetwork, TensorNetworkNode


def normalize_ranks(ranks: Sequence[int], shape: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(rank) for rank in ranks)
    if len(values) != len(shape):
        raise ValueError(f"ranks must have length {len(shape)}, got {len(values)}")
    if any(rank <= 0 for rank in values):
        raise ValueError(f"ranks must be positive, got {ranks}")
    return tuple(min(rank, int(dim)) for rank, dim in zip(values, shape))


def mode_unfold(tensor: Array, axis: int) -> Array:
    return np.moveaxis(tensor, axis, 0).reshape(tensor.shape[axis], -1)


def mode_dot_left(tensor: Array, matrix: Array, axis: int) -> Array:
    projected = np.tensordot(matrix, tensor, axes=([1], [axis]))
    return np.moveaxis(projected, 0, axis)


class TuckerHOSVDOps(MacCounter):
    def leading_left_singular_vectors(self, matrix: Array, rank: int, svd_method: str) -> Array:
        matrix = np.asarray(matrix)
        rank = min(int(rank), min(matrix.shape))
        self.add(int(matrix.shape[0] * matrix.shape[1] * rank))
        u, _, _ = svd_interface(
            matrix,
            n_eigenvecs=rank,
            method=svd_method,
            flip_sign=False,
        )
        return np.asarray(u[:, :rank])

    def mode_dot_left(self, tensor: Array, matrix: Array, axis: int) -> Array:
        tensor = np.asarray(tensor)
        matrix = np.asarray(matrix)
        self.add(int(tensor.size * matrix.shape[0]))
        return mode_dot_left(tensor, matrix, axis)


class TuckerHOSVDCompression(BaseMethod):
    ops_cls = TuckerHOSVDOps

    def _fit(self, data: Tensor) -> None:
        dense = np.asarray(data.dense)
        ranks = normalize_ranks(self.cfg["ranks"], dense.shape)
        svd_method = str(self.cfg.get("svd_method", "truncated_svd"))

        factors: list[Array] = []
        for axis, rank in enumerate(ranks):
            unfolded = mode_unfold(dense, axis)
            factors.append(self.ops.leading_left_singular_vectors(unfolded, rank, svd_method))

        core = dense
        for axis, factor in enumerate(factors):
            core = self.ops.mode_dot_left(core, factor.conj().T, axis)

        self.original_shape = tuple(int(dim) for dim in dense.shape)
        self.ranks = ranks
        self.core = np.asarray(core)
        self.factors = [np.asarray(factor) for factor in factors]

    def get_factors(self) -> dict[str, Array | list[Array]]:
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing factors.")
        return {
            "core": np.array(self.core, copy=True),
            "factors": [np.array(factor, copy=True) for factor in self.factors],
        }

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.original_shape)))
        core_indices = tuple(f"tucker_rank_{mode}" for mode in range(len(self.original_shape)))
        nodes: list[TensorNetworkNode] = [
            TensorNetworkNode("tucker_core", np.asarray(self.core), core_indices)
        ]
        for axis, factor in enumerate(self.factors):
            nodes.append(
                TensorNetworkNode(
                    name=f"tucker_factor_{axis}",
                    tensor=np.asarray(factor),
                    indices=(output_indices[axis], core_indices[axis]),
                )
            )
        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)
