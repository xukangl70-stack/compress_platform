from dataclasses import dataclass
from string import ascii_letters
from typing import Dict, List, Sequence, Tuple

import numpy as np
import opt_einsum as oe
import scipy.linalg as la

from src.types import Array, Tensor


@dataclass(frozen=True)
class TensorNetworkNode:
    name: str
    tensor: Array
    indices: Tuple[str, ...]


@dataclass(frozen=True)
class TensorNetwork:
    nodes: Tuple[TensorNetworkNode, ...]
    output_indices: Tuple[str, ...]

    def _index_occurrences(self) -> Dict[str, List[Tuple[int, int]]]:
        occurrences: Dict[str, List[Tuple[int, int]]] = {}
        for node_idx, node in enumerate(self.nodes):
            if len(node.indices) != node.tensor.ndim:
                raise ValueError(f"Node {node.name} has mismatched tensor rank and indices.")
            for axis, index in enumerate(node.indices):
                occurrences.setdefault(index, []).append((node_idx, axis))
        return occurrences

    def _einsum_spec(self):
        occurrences = self._index_occurrences()
        all_indices = list(occurrences)
        if len(all_indices) > len(ascii_letters):
            raise ValueError("TensorNetwork has too many indices for the current einsum backend.")

        index_map = {index: ascii_letters[pos] for pos, index in enumerate(all_indices)}
        for index in self.output_indices:
            if index not in occurrences:
                raise ValueError(f"Output index {index} does not exist in the network.")

        subscripts = []
        operands = []
        for node in self.nodes:
            subscripts.append("".join(index_map[index] for index in node.indices))
            operands.append(np.asarray(node.tensor))

        output_subscript = "".join(index_map[index] for index in self.output_indices)
        expr = ",".join(subscripts) + "->" + output_subscript
        return expr, operands

    def contraction_stats(self) -> dict:
        expr, operands = self._einsum_spec()
        shapes = [operand.shape for operand in operands]
        _, path_info = oe.contract_path(expr, *shapes, shapes=True, optimize=True)
        flop_count = int(path_info.opt_cost)
        return {
            "reconstruction_mac_count": (flop_count + 1) // 2,
        }

    def contract(self) -> Tensor:
        expr, operands = self._einsum_spec()
        dense = np.einsum(expr, *operands, optimize=True)
        return Tensor(shape=dense.shape, dense=np.asarray(dense))

    def get_partition_dim(self, partition_key: str) -> int:
        occurrences = self._index_occurrences().get(partition_key)
        if occurrences is None:
            raise ValueError(f"Unknown partition key: {partition_key}")
        if len(occurrences) != 2:
            raise ValueError(f"Partition key {partition_key} must connect exactly two tensor axes.")

        (left_node_idx, left_axis), (right_node_idx, right_axis) = occurrences
        left_dim = int(self.nodes[left_node_idx].tensor.shape[left_axis])
        right_dim = int(self.nodes[right_node_idx].tensor.shape[right_axis])
        if left_dim != right_dim:
            raise ValueError(f"Partition key {partition_key} has inconsistent bond dimensions.")
        return left_dim

    def project_partition(
        self,
        partition_key: str,
        projector_rank: int,
        svd_driver: str = "gesdd",
    ) -> "TensorNetwork":
        occurrences = self._index_occurrences().get(partition_key)
        if occurrences is None:
            raise ValueError(f"Unknown partition key: {partition_key}")
        if len(occurrences) != 2:
            raise ValueError(f"Partition key {partition_key} must connect exactly two tensor axes.")

        bond_dim = self.get_partition_dim(partition_key)
        rank = int(projector_rank)
        if rank >= bond_dim:
            return self

        (left_node_idx, left_axis), (right_node_idx, right_axis) = occurrences
        left_node = self.nodes[left_node_idx]
        right_node = self.nodes[right_node_idx]

        left_other_axes = [axis for axis in range(left_node.tensor.ndim) if axis != left_axis]
        right_other_axes = [axis for axis in range(right_node.tensor.ndim) if axis != right_axis]

        left_perm = left_other_axes + [left_axis]
        right_perm = [right_axis] + right_other_axes

        left_tensor = np.transpose(left_node.tensor, left_perm)
        right_tensor = np.transpose(right_node.tensor, right_perm)

        left_other_shape = left_tensor.shape[:-1]
        right_other_shape = right_tensor.shape[1:]
        left_matrix = left_tensor.reshape(int(np.prod(left_other_shape, dtype=int)), bond_dim)
        right_matrix = right_tensor.reshape(bond_dim, int(np.prod(right_other_shape, dtype=int)))

        merged = left_matrix @ right_matrix
        U, S, Vh = la.svd(merged, full_matrices=False, lapack_driver=svd_driver)
        U = U[:, :rank]
        S = S[:rank]
        Vh = Vh[:rank, :]

        left_indices = tuple(left_node.indices[axis] for axis in left_other_axes) + (partition_key,)
        right_indices = (partition_key,) + tuple(right_node.indices[axis] for axis in right_other_axes)

        new_left = TensorNetworkNode(
            name=left_node.name,
            tensor=U.reshape(*left_other_shape, rank),
            indices=left_indices,
        )
        new_right = TensorNetworkNode(
            name=right_node.name,
            tensor=(S[:, None] * Vh).reshape(rank, *right_other_shape),
            indices=right_indices,
        )

        nodes = list(self.nodes)
        nodes[left_node_idx] = new_left
        nodes[right_node_idx] = new_right
        return TensorNetwork(nodes=tuple(nodes), output_indices=self.output_indices)
