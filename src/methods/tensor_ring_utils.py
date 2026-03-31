from typing import Iterable, List, Sequence, Tuple

import numpy as np
import scipy.linalg as la

from src.types import Array


TRCores = List[Array]


def normalize_mode_order(mode_order: Sequence[int], ndim: int) -> Tuple[int, ...]:
    order = tuple(int(i) for i in mode_order)
    if len(order) != ndim or sorted(order) != list(range(ndim)):
        raise ValueError(f"mode_order must be a permutation of 0..{ndim - 1}, got {mode_order}")
    return order


def inverse_mode_order(mode_order: Sequence[int]) -> Tuple[int, ...]:
    inverse = [0] * len(mode_order)
    for idx, value in enumerate(mode_order):
        inverse[int(value)] = idx
    return tuple(inverse)


def normalize_rank_caps(rank_caps: Sequence[int], ndim: int) -> List[int]:
    caps = [int(v) for v in rank_caps]
    if len(caps) != ndim - 1:
        raise ValueError(f"rank_caps must have length {ndim - 1}, got {len(caps)}")
    if any(v <= 0 for v in caps):
        raise ValueError(f"rank_caps must be positive, got {rank_caps}")
    return caps


def tensor_ring_svd(tensor: Array, rank_caps: Sequence[int], svd_driver: str = "gesdd") -> Tuple[TRCores, List[int]]:
    shape = tensor.shape
    rank_caps = normalize_rank_caps(rank_caps, tensor.ndim)

    ranks = [1]
    cores: TRCores = []
    unfolding = np.asarray(tensor)

    for mode in range(tensor.ndim - 1):
        rank_prev = ranks[-1]
        unfolding = unfolding.reshape(rank_prev * shape[mode], -1)
        U, S, Vh = la.svd(unfolding, full_matrices=False, lapack_driver=svd_driver)
        rank = min(rank_caps[mode], len(S))
        U = U[:, :rank]
        S = S[:rank]
        Vh = Vh[:rank, :]
        cores.append(U.reshape(rank_prev, shape[mode], rank))
        ranks.append(rank)
        unfolding = S[:, None] * Vh

    cores.append(unfolding.reshape(ranks[-1], shape[-1], 1))
    return cores, ranks + [1]


def tensor_ring_to_dense(cores: Sequence[Array]) -> Array:
    dense = np.asarray(cores[0])
    for core in cores[1:]:
        dense = np.tensordot(dense, core, axes=([-1], [0]))
    return np.squeeze(dense, axis=(0, -1))


def tensor_ring_num_params(cores: Iterable[Array]) -> int:
    return int(sum(np.asarray(core).size for core in cores))


def tensor_ring_ranks(cores: Sequence[Array]) -> List[int]:
    if not cores:
        return []
    return [int(cores[0].shape[0])] + [int(core.shape[2]) for core in cores]


def truncate_tensor_ring_bond(
    cores: Sequence[Array],
    cut: int,
    projector_rank: int,
    svd_driver: str = "gesdd",
) -> TRCores:
    if cut < 0 or cut >= len(cores) - 1:
        raise ValueError(f"cut must be in [0, {len(cores) - 2}], got {cut}")

    approx_cores = [np.array(core, copy=True) for core in cores]
    left = approx_cores[cut]
    right = approx_cores[cut + 1]

    rank_left, size_left, bond_dim = left.shape
    bond_dim_right, size_right, rank_right = right.shape
    if bond_dim != bond_dim_right:
        raise ValueError("Adjacent cores have incompatible bond dimensions")

    merged = left.reshape(rank_left * size_left, bond_dim) @ right.reshape(bond_dim, size_right * rank_right)
    U, S, Vh = la.svd(merged, full_matrices=False, lapack_driver=svd_driver)
    rank = min(int(projector_rank), len(S))
    U = U[:, :rank]
    S = S[:rank]
    Vh = Vh[:rank, :]

    approx_cores[cut] = U.reshape(rank_left, size_left, rank)
    approx_cores[cut + 1] = (S[:, None] * Vh).reshape(rank, size_right, rank_right)
    return approx_cores
