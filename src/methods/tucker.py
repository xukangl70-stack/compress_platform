from __future__ import annotations

from typing import Any

import numpy as np
from tensorly.decomposition import tucker

from src.methods.base import BaseCompressMethod
from src.tnc import TensorNetwork, TensorNetworkNode
from src.types import Tensor


class TuckerCompression(BaseCompressMethod):
    """Tucker decomposition."""

    def fit(self, data: Tensor, logcallback) -> None:
        dense = np.asarray(data.dense)
        ranks = tuple(int(v) for v in self.cfg["ranks"])
        if len(ranks) != dense.ndim:
            raise ValueError(f"Tucker ranks length must match tensor ndim, got {len(ranks)} vs {dense.ndim}")

        core, factors = tucker(
            dense,
            rank=ranks,
            init=self.cfg.get("init", "svd"),
            n_iter_max=int(self.cfg.get("n_iter_max", 50)),
            tol=float(self.cfg.get("tol", 1e-5)),
            random_state=0,
        )

        self.core = np.asarray(core)
        self.factors = [np.asarray(factor) for factor in factors]
        self.fitted = True

        if logcallback is not None:
            logcallback.addlog(
                {
                    "method": "tucker",
                    "ranks": list(ranks),
                    "params": int(self.get_num_params()),
                }
            )

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.factors)))
        core_indices = tuple(f"tucker_rank_{mode}" for mode in range(len(self.factors)))
        nodes: list[TensorNetworkNode] = [
            TensorNetworkNode(
                name="tucker_core",
                tensor=np.asarray(self.core),
                indices=core_indices,
            )
        ]

        for mode, factor in enumerate(self.factors):
            nodes.append(
                TensorNetworkNode(
                    name=f"tucker_factor_{mode}",
                    tensor=np.asarray(factor),
                    indices=(output_indices[mode], core_indices[mode]),
                )
            )

        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    def get_num_params(self) -> int:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_num_params.")
        count = int(np.asarray(self.core).size)
        for factor in self.factors:
            count += int(np.asarray(factor).size)
        return count
