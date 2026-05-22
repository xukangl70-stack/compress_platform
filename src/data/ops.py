from dataclasses import dataclass

import numpy as np
import opt_einsum as oe


@dataclass
class MacCounter:
    count: int = 0

    def add(self, mac_count: int) -> None:
        self.count += int(mac_count)

    def einsum(self, expr: str, *operands, optimize=True):
        shapes = [np.asarray(operand).shape for operand in operands]
        _, path_info = oe.contract_path(expr, *shapes, shapes=True, optimize=True)
        self.add((int(path_info.opt_cost) + 1) // 2)
        return np.einsum(expr, *operands, optimize=optimize)

    def matmul(self, left, right):
        left_shape = np.asarray(left).shape
        right_shape = np.asarray(right).shape
        if left_shape[1] != right_shape[0]:
            raise ValueError(f"Incompatible matrix multiply shapes: {left_shape} and {right_shape}")
        self.add(int(left_shape[0] * left_shape[1] * right_shape[1]))
        return left @ right

    def inverse(self, matrix):
        matrix = np.asarray(matrix)
        self.add(int(matrix.shape[0] ** 3))
        return np.linalg.inv(matrix)

    def svd(self, matrix, *, full_matrices: bool = True):
        matrix = np.asarray(matrix)
        rank = min(matrix.shape)
        self.add(int(matrix.shape[0] * matrix.shape[1] * rank))
        return np.linalg.svd(matrix, full_matrices=full_matrices)
