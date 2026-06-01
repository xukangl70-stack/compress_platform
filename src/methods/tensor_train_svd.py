from __future__ import annotations

from typing import Sequence

import numpy as np
from tensorly.tenalg.svd import svd_interface

from src.methods.base import BaseMethod
from src.methods.ops import MacCounter
from src.types import Array, Tensor, TensorNetwork, TensorNetworkNode


def normalize_mode_order(mode_order: Sequence[int], ndim: int) -> tuple[int, ...]:
    order = tuple(int(i) for i in mode_order)
    if len(order) != ndim or sorted(order) != list(range(ndim)):
        raise ValueError(f"mode_order must be a permutation of 0..{ndim - 1}, got {mode_order}")
    return order


def normalize_tt_ranks(tt_ranks: Sequence[int], ndim: int) -> list[int]:
    ranks = [int(v) for v in tt_ranks]
    if len(ranks) != ndim + 1:
        raise ValueError(f"tt_ranks must have length {ndim + 1}, got {len(ranks)}")
    if ranks[0] != 1 or ranks[-1] != 1:
        raise ValueError(f"Tensor Train requires boundary ranks of 1, got {tt_ranks}")
    if any(v <= 0 for v in ranks):
        raise ValueError(f"tt_ranks must be positive, got {tt_ranks}")
    return ranks


class TensorTrainSVDOps(MacCounter):
    def svd_interface(self, matrix: Array, rank: int, svd_method: str):
        matrix = np.asarray(matrix)
        rank = min(int(rank), min(matrix.shape))
        self.add(int(matrix.shape[0] * matrix.shape[1] * rank))
        return svd_interface(
            matrix,
            n_eigenvecs=rank,
            method=svd_method,
            flip_sign=False,
        )

    def scale_rows(self, values: Array, matrix: Array) -> Array:
        values = np.asarray(values)
        matrix = np.asarray(matrix)
        self.add(int(values.size * matrix.shape[1]))
        return values.reshape(-1, 1) * matrix

    def tensor_train_svd(
        self,
        tensor: Array,
        tt_ranks: Sequence[int],
        svd_method: str,
    ) -> tuple[list[Array], list[int]]:
        tensor_shape = tuple(int(dim) for dim in tensor.shape)
        ranks = normalize_tt_ranks(tt_ranks, len(tensor_shape))
        unfolding = np.asarray(tensor)
        cores: list[Array] = []

        for mode, mode_dim in enumerate(tensor_shape[:-1]):
            unfolding = np.reshape(unfolding, (ranks[mode] * mode_dim, -1))
            rank = min(ranks[mode + 1], *unfolding.shape)
            u, s, vh = self.svd_interface(unfolding, rank=rank, svd_method=svd_method)
            ranks[mode + 1] = int(rank)
            cores.append(np.reshape(u[:, :rank], (ranks[mode], mode_dim, rank)))
            unfolding = self.scale_rows(s[:rank], vh[:rank, :])

        cores.append(np.reshape(unfolding, (ranks[-2], tensor_shape[-1], ranks[-1])))
        return cores, ranks


class TensorTrainSVDCompression(BaseMethod):
    ops_cls = TensorTrainSVDOps

    def _fit(self, data: Tensor) -> None:
        dense = np.asarray(data.dense)
        mode_order = normalize_mode_order(self.cfg["mode_order"], dense.ndim)
        permuted = np.transpose(dense, mode_order)
        tt_ranks = normalize_tt_ranks(self.cfg["tt_ranks"], permuted.ndim)

        self.mode_order = mode_order
        self.original_shape = tuple(int(v) for v in dense.shape)
        self.cores, self.ranks = self.ops.tensor_train_svd(
            permuted,
            tt_ranks=tt_ranks,
            svd_method=str(self.cfg.get("svd_method", "truncated_svd")),
        )

    def get_factors(self) -> dict[str, list[Array]]:
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing factors.")
        return {"cores": [np.array(core, copy=True) for core in self.cores]}

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.original_shape)))
        nodes: list[TensorNetworkNode] = []
        for pos, core in enumerate(self.cores):
            out_idx = output_indices[self.mode_order[pos]]
            core_array = np.asarray(core)
            if pos == 0:
                nodes.append(
                    TensorNetworkNode(
                        name=f"tt_svd_core_{pos}",
                        tensor=core_array[0],
                        indices=(out_idx, "tt_bond_1"),
                    )
                )
                continue
            if pos == len(self.cores) - 1:
                nodes.append(
                    TensorNetworkNode(
                        name=f"tt_svd_core_{pos}",
                        tensor=core_array[:, :, 0],
                        indices=(f"tt_bond_{pos}", out_idx),
                    )
                )
                continue
            nodes.append(
                TensorNetworkNode(
                    name=f"tt_svd_core_{pos}",
                    tensor=core_array,
                    indices=(f"tt_bond_{pos}", out_idx, f"tt_bond_{pos + 1}"),
                )
            )
        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)
