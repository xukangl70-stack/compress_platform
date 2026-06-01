from __future__ import annotations

from typing import Any

import numpy as np

from src.methods.base import BaseMethod
from src.reconstructors.base import BaseReconstructor
from src.types import Tensor, TensorNetwork, TensorNetworkNode


def _dct_projector(dim: int, sketch_dim: int) -> np.ndarray:
    if sketch_dim <= 0 or sketch_dim > dim:
        raise ValueError(f"sketch_dim must be in [1, {dim}], got {sketch_dim}.")
    row = np.arange(dim, dtype=float)[:, None]
    col = np.arange(sketch_dim, dtype=float)[None, :]
    projector = np.cos((np.pi / float(dim)) * (row + 0.5) * col)
    projector *= np.where(col == 0, np.sqrt(1.0 / float(dim)), np.sqrt(2.0 / float(dim)))
    return projector


def _mode_project(tensor: np.ndarray, axis: int, projector: np.ndarray) -> np.ndarray:
    projected = np.tensordot(tensor, projector, axes=([axis], [0]))
    return np.moveaxis(projected, -1, axis)


def _countsketch_indices(dim: int, sketch_dim: int) -> tuple[np.ndarray, np.ndarray]:
    if sketch_dim <= 0 or sketch_dim > dim:
        raise ValueError(f"sketch_dim must be in [1, {dim}], got {sketch_dim}.")
    coords = np.arange(dim, dtype=np.int64)
    prime = np.int64(2_147_483_647)
    buckets = ((1_103_515_245 * coords + 12_345) % prime) % np.int64(sketch_dim)
    signs = np.where(((1_664_525 * coords + 1_013_904_223) % prime) & 1, -1.0, 1.0)
    return buckets.astype(np.int64), signs


def _mode_countsketch(tensor: np.ndarray, axis: int, sketch_dim: int) -> np.ndarray:
    dim = int(tensor.shape[axis])
    buckets, signs = _countsketch_indices(dim, sketch_dim)
    moved = np.moveaxis(tensor, axis, 0)
    sketched = np.zeros((sketch_dim, *moved.shape[1:]), dtype=tensor.dtype)
    np.add.at(sketched, buckets, moved * signs.reshape(-1, *([1] * (moved.ndim - 1))))
    return np.moveaxis(sketched, 0, axis)


def _edge_unfold(tensor: np.ndarray, axis: int) -> np.ndarray:
    return np.moveaxis(tensor, axis, 0).reshape(tensor.shape[axis], -1)


def _local_energy_projector(
    tensors: list[np.ndarray],
    attached: list[tuple[int, int]],
    sketch_dim: int,
) -> tuple[np.ndarray, int]:
    dim = int(tensors[attached[0][0]].shape[attached[0][1]])
    dtype = np.result_type(*[tensors[node_idx] for node_idx, _ in attached])
    gram = np.zeros((dim, dim), dtype=dtype)
    mac = 0
    for node_idx, axis in attached:
        unfolded = _edge_unfold(tensors[node_idx], axis)
        gram += unfolded @ unfolded.conj().T
        mac += int(dim * unfolded.shape[1] * dim)

    eigvals, eigvecs = np.linalg.eigh(gram)
    mac += int(dim**3)
    order = np.argsort(eigvals)[::-1][:sketch_dim]
    return eigvecs[:, order], mac


def _svd_mac(m: int, n: int) -> int:
    a = max(int(m), int(n))
    b = min(int(m), int(n))
    return int(max(0.0, (4.0 * a * b * b + 8.0 * b * b * b) / 2.0))


def _local_product_compress(
    tensors: list[np.ndarray],
    attached: list[tuple[int, int]],
    sketch_dim: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    left_node, left_axis = attached[0]
    right_node, right_axis = attached[1]
    left = tensors[left_node]
    right = tensors[right_node]
    dim = int(left.shape[left_axis])

    left_rest_shape = tuple(dim for axis, dim in enumerate(left.shape) if axis != left_axis)
    right_rest_shape = tuple(dim for axis, dim in enumerate(right.shape) if axis != right_axis)
    left_mat = np.moveaxis(left, left_axis, -1).reshape(-1, dim)
    right_mat = np.moveaxis(right, right_axis, 0).reshape(dim, -1)

    product = left_mat @ right_mat
    mac = int(left_mat.shape[0] * dim * right_mat.shape[1])
    mac += _svd_mac(product.shape[0], product.shape[1])
    u, s, vh = np.linalg.svd(product, full_matrices=False)
    rank = min(int(sketch_dim), len(s))

    left_factor = u[:, :rank] * s[:rank]
    right_factor = vh[:rank, :]
    new_left = left_factor.reshape(*left_rest_shape, rank)
    new_right = right_factor.reshape(rank, *right_rest_shape)
    return np.moveaxis(new_left, -1, left_axis), np.moveaxis(new_right, 0, right_axis), mac


def _coordinate_energy_compress(
    tensors: list[np.ndarray],
    attached: list[tuple[int, int]],
    sketch_dim: int,
    energy_keep: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    left_node, left_axis = attached[0]
    right_node, right_axis = attached[1]
    left = tensors[left_node]
    right = tensors[right_node]
    left_unfolded = _edge_unfold(left, left_axis)
    right_unfolded = _edge_unfold(right, right_axis)
    left_energy = np.sum(np.abs(left_unfolded) ** 2, axis=1)
    right_energy = np.sum(np.abs(right_unfolded) ** 2, axis=1)
    score = left_energy * right_energy
    order = np.argsort(score)[::-1]
    if energy_keep is not None:
        total = float(np.sum(score))
        if total > 0.0:
            cumulative = np.cumsum(score[order])
            sketch_dim = int(np.searchsorted(cumulative, float(energy_keep) * total, side="left") + 1)
    sketch_dim = min(int(left.shape[left_axis]), max(1, int(sketch_dim)))
    keep = order[:sketch_dim]
    mac = int(left.size + right.size)
    return np.take(left, keep, axis=left_axis), np.take(right, keep, axis=right_axis), mac, sketch_dim


class SketchEdgeReconstructor(BaseReconstructor):
    def __init__(self, **cfg: Any) -> None:
        super().__init__(**cfg)
        self.sketch_dim = cfg.get("sketch_dim")
        self.sketch_ratio = float(cfg.get("sketch_ratio", 0.5))
        self.energy_keep = cfg.get("energy_keep")
        if self.energy_keep is not None:
            self.energy_keep = float(self.energy_keep)
        self.basis = str(cfg.get("basis", "leverage_sketch"))
        if self.sketch_dim is None and not (0.0 < self.sketch_ratio <= 1.0):
            raise ValueError("sketch_ratio must be in (0, 1] when sketch_dim is not set.")
        if self.energy_keep is not None and not (0.0 < self.energy_keep <= 1.0):
            raise ValueError("energy_keep must be in (0, 1] when set.")
        if self.basis not in {
            "dct",
            "countsketch",
            "local_energy",
            "local_product",
            "coordinate_energy",
            "leverage_sketch",
        }:
            raise ValueError(f"Unknown deterministic edge sketch basis: {self.basis!r}.")

    def _target_dim(self, dim: int) -> int:
        if self.sketch_dim is not None:
            return min(dim, max(1, int(self.sketch_dim)))
        return min(dim, max(1, int(np.ceil(dim * self.sketch_ratio))))

    def _sketch_network(self, network: TensorNetwork) -> tuple[TensorNetwork, int, dict[str, int]]:
        occurrences = network._index_occurrences()
        output_set = set(network.output_indices)
        tensors = [np.asarray(node.tensor) for node in network.nodes]
        setup_mac = 0
        projection_mac = 0
        sketched_dims: dict[str, int] = {}

        for index, attached in occurrences.items():
            if index in output_set:
                if len(attached) != 1:
                    raise ValueError(f"Output index {index!r} must occur exactly once.")
                continue
            if len(attached) != 2:
                raise ValueError(f"Internal index {index!r} must occur exactly twice.")

            dims = [int(tensors[node_idx].shape[axis]) for node_idx, axis in attached]
            if dims[0] != dims[1]:
                raise ValueError(f"Internal index {index!r} has inconsistent dimensions: {dims}.")

            dim = dims[0]
            sketch_dim = self._target_dim(dim)
            coordinate_sketch = self.basis in {"coordinate_energy", "leverage_sketch"}
            if coordinate_sketch and self.energy_keep is not None:
                sketch_dim = dim
            adaptive_coordinate = coordinate_sketch and self.energy_keep is not None
            if sketch_dim >= dim and not adaptive_coordinate:
                sketched_dims[index] = sketch_dim
                continue

            if coordinate_sketch:
                tensors[attached[0][0]], tensors[attached[1][0]], edge_mac, chosen_dim = _coordinate_energy_compress(
                    tensors,
                    attached,
                    sketch_dim,
                    self.energy_keep,
                )
                setup_mac += edge_mac
                sketched_dims[index] = chosen_dim
                continue

            sketched_dims[index] = sketch_dim

            if self.basis == "local_product":
                tensors[attached[0][0]], tensors[attached[1][0]], edge_mac = _local_product_compress(
                    tensors,
                    attached,
                    sketch_dim,
                )
                setup_mac += edge_mac
                continue

            if self.basis == "countsketch":
                for node_idx, axis in attached:
                    tensor = tensors[node_idx]
                    projection_mac += int(tensor.size)
                    tensors[node_idx] = _mode_countsketch(tensor, axis, sketch_dim)
                continue

            if self.basis == "dct":
                projector = _dct_projector(dim, sketch_dim)
            else:
                projector, basis_mac = _local_energy_projector(tensors, attached, sketch_dim)
                setup_mac += basis_mac
            for node_idx, axis in attached:
                tensor = tensors[node_idx]
                projection_mac += int((tensor.size // dim) * dim * sketch_dim)
                tensors[node_idx] = _mode_project(tensor, axis, projector)

        nodes = tuple(
            TensorNetworkNode(name=node.name, tensor=tensors[pos], indices=node.indices)
            for pos, node in enumerate(network.nodes)
        )
        return TensorNetwork(nodes=nodes, output_indices=network.output_indices), setup_mac + projection_mac, sketched_dims

    def reconstruct(self, method: BaseMethod) -> Tensor:
        network = self.get_tensor_network(method)
        sketched, projection_mac, sketched_dims = self._sketch_network(network)
        contract_stats = sketched.contraction_stats()
        contract_mac = int(contract_stats["reconstruction_mac_count"])
        dense = sketched.contract().dense
        self.last_stats = {
            "reconstruction_mac_count": int(projection_mac + contract_mac),
            "sketch_edge_setup_mac_count": int(projection_mac),
            "sketch_edge_contraction_mac_count": int(contract_mac),
            "sketch_edge_dims": sketched_dims,
        }
        return Tensor(shape=tuple(int(dim) for dim in dense.shape), dense=np.asarray(dense))
