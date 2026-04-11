from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable

import numpy as np
import scipy.linalg as la

from src.methods.base import BaseMethod
from src.reconstructors.base import BaseReconstructor
from src.tnc import TensorNetwork, TensorNetworkNode
from src.types import Tensor


def _apply_axis_map(tensor: np.ndarray, axis: int, matrix: np.ndarray) -> np.ndarray:
    moved = np.moveaxis(np.asarray(tensor), axis, -1)
    updated = np.tensordot(moved, np.asarray(matrix), axes=([-1], [0]))
    return np.moveaxis(updated, -1, axis)


def _apply_axis_diag(tensor: np.ndarray, axis: int, diag: np.ndarray) -> np.ndarray:
    return _apply_axis_map(tensor, axis, np.diag(np.asarray(diag)))


def _safe_inverse(values: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    values = np.asarray(values)
    scale = float(np.max(np.abs(values))) if values.size else 0.0
    cutoff = rcond * scale if scale > 0.0 else 0.0
    inverse = np.zeros_like(values, dtype=np.result_type(values, np.float64))
    if cutoff == 0.0:
        mask = np.abs(values) > 0.0
    else:
        mask = np.abs(values) > cutoff
    inverse[mask] = 1.0 / values[mask]
    return inverse


def _normalize_weight_vector(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    norm = float(np.linalg.norm(weights))
    if norm == 0.0:
        return np.zeros_like(weights)
    return weights / norm


def _leading_subspace_basis(weights: np.ndarray, rank: int) -> np.ndarray:
    weights = np.asarray(weights)
    order = np.argsort(-np.abs(weights), kind="stable")
    cols = order[:rank]
    basis = np.zeros((weights.shape[0], rank), dtype=weights.dtype)
    basis[cols, np.arange(rank)] = 1.0
    return basis


def _complement_basis(weights: np.ndarray, rank: int) -> np.ndarray:
    weights = np.asarray(weights)
    if rank >= weights.shape[0]:
        return np.zeros((weights.shape[0], 0), dtype=weights.dtype)
    order = np.argsort(-np.abs(weights), kind="stable")
    cols = order[rank:]
    basis = np.zeros((weights.shape[0], len(cols)), dtype=weights.dtype)
    basis[cols, np.arange(len(cols))] = 1.0
    return basis


def _as_partition_group(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw,)
    if isinstance(raw, Iterable):
        values = tuple(str(v) for v in raw)
        if values:
            return values
    raise ValueError(f"Invalid partition specification: {raw!r}")


def _parse_partitions(cfg: dict[str, Any]) -> tuple[tuple[str, ...], ...]:
    if "partitions" in cfg and cfg["partitions"]:
        return tuple(_as_partition_group(item) for item in cfg["partitions"])

    partition_keys = cfg.get("partition_keys")
    if partition_keys:
        return tuple((str(key),) for key in partition_keys)

    partition_key = cfg.get("partition_key")
    if partition_key is not None:
        return ((str(partition_key),),)

    cut = cfg.get("cut")
    if cut is not None:
        return ((f"tr_bond_{int(cut)}",),)

    return ()


def _parse_projector_ranks(cfg: dict[str, Any], num_partitions: int) -> tuple[int, ...]:
    projector_ranks = cfg.get("projector_ranks")
    if projector_ranks:
        ranks = tuple(int(v) for v in projector_ranks)
        if len(ranks) != num_partitions:
            raise ValueError(
                f"projector_ranks must have length {num_partitions}, got {len(ranks)}"
            )
        return ranks

    projector_rank = cfg.get("projector_rank")
    if projector_rank is None:
        raise ValueError("PNETNCReconstructor requires `projector_rank` or `projector_ranks`.")
    return tuple(int(projector_rank) for _ in range(num_partitions))


@dataclass(frozen=True)
class _PartitionSpec:
    keys: tuple[str, ...]
    rank: int


@dataclass
class _WeightedNetworkState:
    nodes: tuple[TensorNetworkNode, ...]
    tensors: list[np.ndarray]
    output_indices: tuple[str, ...]
    occurrences: dict[str, list[tuple[int, int]]]
    weights: dict[str, np.ndarray]

    @classmethod
    def from_network(cls, network: TensorNetwork) -> "_WeightedNetworkState":
        occurrences = network._index_occurrences()
        weights: dict[str, np.ndarray] = {}
        for index, locs in occurrences.items():
            if len(locs) != 2:
                continue
            (left_node, left_axis), (right_node, right_axis) = locs
            left_dim = int(np.asarray(network.nodes[left_node].tensor).shape[left_axis])
            right_dim = int(np.asarray(network.nodes[right_node].tensor).shape[right_axis])
            if left_dim != right_dim:
                raise ValueError(f"Index {index} has inconsistent dimensions: {left_dim} != {right_dim}")
            weights[index] = np.ones(left_dim, dtype=np.float64)

        return cls(
            nodes=network.nodes,
            tensors=[np.array(node.tensor, copy=True) for node in network.nodes],
            output_indices=network.output_indices,
            occurrences=occurrences,
            weights=weights,
        )

    def copy(self) -> "_WeightedNetworkState":
        return _WeightedNetworkState(
            nodes=self.nodes,
            tensors=[np.array(tensor, copy=True) for tensor in self.tensors],
            output_indices=self.output_indices,
            occurrences=self.occurrences,
            weights={key: np.array(value, copy=True) for key, value in self.weights.items()},
        )

    def get_partition_dim(self, partition_key: str) -> int:
        if partition_key not in self.weights:
            raise ValueError(f"Unknown internal partition key: {partition_key}")
        return int(self.weights[partition_key].shape[0])

    def materialize(self) -> TensorNetwork:
        tensors = [np.array(tensor, copy=True) for tensor in self.tensors]
        for index, weight in self.weights.items():
            (left_node, left_axis), (right_node, right_axis) = self.occurrences[index]
            sqrt_weight = np.sqrt(np.asarray(weight))
            tensors[left_node] = _apply_axis_diag(tensors[left_node], left_axis, sqrt_weight)
            tensors[right_node] = _apply_axis_diag(tensors[right_node], right_axis, sqrt_weight)

        nodes = tuple(
            TensorNetworkNode(name=node.name, tensor=tensors[idx], indices=node.indices)
            for idx, node in enumerate(self.nodes)
        )
        return TensorNetwork(nodes=nodes, output_indices=self.output_indices)


def _matrix_from_tensor(
    tensor: np.ndarray,
    axis: int,
    bond_first: bool,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    other_axes = tuple(i for i in range(tensor.ndim) if i != axis)
    if bond_first:
        perm = (axis,) + other_axes
        moved = np.transpose(tensor, perm)
        shape = moved.shape[1:]
        matrix = moved.reshape(moved.shape[0], -1)
    else:
        perm = other_axes + (axis,)
        moved = np.transpose(tensor, perm)
        shape = moved.shape[:-1]
        matrix = moved.reshape(-1, moved.shape[-1])
    return matrix, perm, shape


def _weight_passing_update(
    state: _WeightedNetworkState,
    partition_key: str,
    alpha: float,
    svd_driver: str,
) -> None:
    if partition_key not in state.weights:
        raise ValueError(f"Unknown internal partition key: {partition_key}")

    (left_node_idx, left_axis), (right_node_idx, right_axis) = state.occurrences[partition_key]
    left_tensor = np.asarray(state.tensors[left_node_idx])
    right_tensor = np.asarray(state.tensors[right_node_idx])

    left_prime = np.array(left_tensor, copy=True)
    for axis, index in enumerate(state.nodes[left_node_idx].indices):
        if index in state.weights and index != partition_key:
            left_prime = _apply_axis_diag(left_prime, axis, state.weights[index])

    right_prime = np.array(right_tensor, copy=True)
    for axis, index in enumerate(state.nodes[right_node_idx].indices):
        if index in state.weights and index != partition_key:
            right_prime = _apply_axis_diag(right_prime, axis, state.weights[index])

    left_matrix, _, _ = _matrix_from_tensor(left_prime, left_axis, bond_first=False)
    right_matrix, _, _ = _matrix_from_tensor(right_prime, right_axis, bond_first=True)

    _, s_left, vh_left = la.svd(left_matrix, full_matrices=False, lapack_driver=svd_driver)
    u_right, s_right, _ = la.svd(right_matrix, full_matrices=False, lapack_driver=svd_driver)

    core = (
        np.diag(s_left)
        @ vh_left
        @ np.diag(np.asarray(state.weights[partition_key]))
        @ u_right
        @ np.diag(s_right)
    )
    u_core, s_core, vh_core = la.svd(core, full_matrices=False, lapack_driver=svd_driver)

    left_map = (
        vh_left.conj().T
        @ np.diag(_safe_inverse(s_left))
        @ u_core
        @ np.diag(np.power(s_core, (1.0 - alpha) / 2.0))
    )
    right_map = (
        np.diag(np.power(s_core, (1.0 - alpha) / 2.0))
        @ vh_core
        @ np.diag(_safe_inverse(s_right))
        @ u_right.conj().T
    )

    state.tensors[left_node_idx] = _apply_axis_map(left_tensor, left_axis, left_map)
    state.tensors[right_node_idx] = _apply_axis_map(
        right_tensor,
        right_axis,
        right_map.T,
    )
    state.weights[partition_key] = np.power(np.maximum(s_core, 0.0), alpha)


def _run_weight_passing(
    state: _WeightedNetworkState,
    alpha: float,
    max_iters: int,
    tol: float,
    svd_driver: str,
) -> None:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"weight_passing_alpha must be in [0, 1], got {alpha}")
    if max_iters <= 0:
        return

    for _ in range(max_iters):
        previous = {key: _normalize_weight_vector(value) for key, value in state.weights.items()}
        for partition_key in state.weights:
            _weight_passing_update(state, partition_key, alpha=alpha, svd_driver=svd_driver)

        delta = 0.0
        for key, value in state.weights.items():
            current = _normalize_weight_vector(value)
            delta = max(delta, float(np.max(np.abs(current - previous[key]))))
        if delta <= tol:
            return


def _validate_partitions(
    state: _WeightedNetworkState,
    partitions: tuple[tuple[str, ...], ...],
    ranks: tuple[int, ...],
) -> tuple[_PartitionSpec, ...]:
    seen: set[str] = set()
    specs: list[_PartitionSpec] = []

    for keys, rank in zip(partitions, ranks, strict=True):
        normalized_keys = tuple(str(key) for key in keys)
        for key in normalized_keys:
            if key in seen:
                raise ValueError(f"Partition key {key} appears in more than one partition group.")
            if key not in state.weights:
                raise ValueError(f"Partition key {key} is not an internal bond of the tensor network.")
            seen.add(key)

        dims = [state.get_partition_dim(key) for key in normalized_keys]
        if rank <= 0:
            raise ValueError(f"projector rank must be positive, got {rank}")
        if any(rank >= dim for dim in dims):
            continue

        specs.append(_PartitionSpec(keys=normalized_keys, rank=rank))

    return tuple(specs)


def _project_network(
    network: TensorNetwork,
    basis_map: dict[str, np.ndarray],
) -> TensorNetwork | None:
    tensors = [np.array(node.tensor, copy=True) for node in network.nodes]
    occurrences = network._index_occurrences()

    for partition_key, basis in basis_map.items():
        if basis.shape[1] == 0:
            return None
        (left_node, left_axis), (right_node, right_axis) = occurrences[partition_key]
        tensors[left_node] = _apply_axis_map(tensors[left_node], left_axis, basis)
        tensors[right_node] = _apply_axis_map(tensors[right_node], right_axis, np.conjugate(basis))

    nodes = tuple(
        TensorNetworkNode(name=node.name, tensor=tensors[idx], indices=node.indices)
        for idx, node in enumerate(network.nodes)
    )
    return TensorNetwork(nodes=nodes, output_indices=network.output_indices)


class PNETNCReconstructor(BaseReconstructor):
    def _build_projectors(
        self,
        method: BaseMethod,
    ) -> tuple[TensorNetwork, tuple[_PartitionSpec, ...], dict[str, dict[str, np.ndarray]]]:
        network = method.get_tensor_network()
        state = _WeightedNetworkState.from_network(network)

        partitions = _parse_partitions(self.cfg)
        if not partitions:
            return state.materialize(), (), {}

        projector_ranks = _parse_projector_ranks(self.cfg, len(partitions))
        svd_driver = self.cfg.get("svd_driver", "gesdd")
        alpha = float(self.cfg.get("weight_passing_alpha", 0.8))
        max_iters = int(self.cfg.get("weight_passing_max_iters", 20))
        tol = float(self.cfg.get("weight_passing_tol", 1e-8))
        _run_weight_passing(state, alpha=alpha, max_iters=max_iters, tol=tol, svd_driver=svd_driver)

        partition_specs = _validate_partitions(state, partitions, projector_ranks)
        materialized = state.materialize()

        projectors: dict[str, dict[str, np.ndarray]] = {}
        for spec in partition_specs:
            for key in spec.keys:
                weights = np.asarray(state.weights[key])
                projectors[key] = {
                    "P": _leading_subspace_basis(weights, spec.rank),
                    "Q": _complement_basis(weights, spec.rank),
                }

        return materialized, partition_specs, projectors

    def get_term_networks(self, method: BaseMethod) -> list[tuple[int, TensorNetwork]]:
        base_network, partition_specs, projectors = self._build_projectors(method)
        if not partition_specs:
            return [(1, base_network)]

        expansion = str(self.cfg.get("expansion", "combinatorial")).lower()
        include_residue = bool(self.cfg.get("include_residue", False))
        terms: list[tuple[int, TensorNetwork]] = []

        if expansion == "linear":
            for pos, spec in enumerate(partition_specs):
                basis_map: dict[str, np.ndarray] = {}
                for prev in partition_specs[:pos]:
                    for key in prev.keys:
                        basis_map[key] = projectors[key]["Q"]
                for key in spec.keys:
                    basis_map[key] = projectors[key]["P"]

                term_network = _project_network(base_network, basis_map)
                if term_network is not None:
                    terms.append((1, term_network))

            if include_residue:
                residue_basis = {key: projectors[key]["Q"] for spec in partition_specs for key in spec.keys}
                residue_network = _project_network(base_network, residue_basis)
                if residue_network is not None:
                    terms.append((1, residue_network))
            return terms

        if expansion != "combinatorial":
            raise ValueError(f"Unsupported expansion mode: {expansion}")

        for subset_size in range(1, len(partition_specs) + 1):
            coeff = 1 if subset_size % 2 == 1 else -1
            for subset in combinations(partition_specs, subset_size):
                basis_map = {
                    key: projectors[key]["P"]
                    for spec in subset
                    for key in spec.keys
                }
                term_network = _project_network(base_network, basis_map)
                if term_network is not None:
                    terms.append((coeff, term_network))

        if include_residue:
            residue_basis = {key: projectors[key]["Q"] for spec in partition_specs for key in spec.keys}
            residue_network = _project_network(base_network, residue_basis)
            if residue_network is not None:
                terms.append((1, residue_network))

        return terms

    def get_tensor_network(self, method: BaseMethod):
        terms = self.get_term_networks(method)
        if len(terms) == 1 and terms[0][0] == 1:
            return terms[0][1]
        raise ValueError(
            "PNE expansion contains multiple terms; call `reconstruct(method)` or `get_term_networks(method)`."
        )

    def reconstruct(self, method: BaseMethod) -> Tensor:
        terms = self.get_term_networks(method)
        dense = None

        for coeff, network in terms:
            contracted = np.asarray(network.contract().dense)
            if dense is None:
                dense = np.zeros_like(contracted)
            dense = dense + coeff * contracted

        if dense is None:
            reference = method.get_tensor_network().contract()
            dense = np.zeros_like(np.asarray(reference.dense))
            shape = reference.shape
        else:
            shape = dense.shape

        return Tensor(shape=shape, dense=np.asarray(dense))
