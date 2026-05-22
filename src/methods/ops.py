from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MacCounter:
    count: int = 0

    def add(self, mac_count: int) -> None:
        self.count += int(mac_count)

    def matmul(self, left, right):
        left_shape = np.asarray(left).shape
        right_shape = np.asarray(right).shape
        if left_shape[1] != right_shape[0]:
            raise ValueError(f"Incompatible matrix multiply shapes: {left_shape} and {right_shape}")
        self.add(int(left_shape[0] * left_shape[1] * right_shape[1]))
        return left @ right
