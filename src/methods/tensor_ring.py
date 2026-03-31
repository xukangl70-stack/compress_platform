from typing import Any

import numpy as np

from src.methods.base import BaseCompressMethod
from src.tnc import TensorNetwork, TensorNetworkNode
from src.methods.tensor_ring_utils import (
    inverse_mode_order,
    normalize_mode_order,
    tensor_ring_num_params,
    tensor_ring_ranks,
    tensor_ring_svd,
)
from src.types import Tensor


class TensorRingCompression(BaseCompressMethod):
    def __init__(self, **method_cfg: Any) -> None:
        super().__init__(**method_cfg)

    def fit(self, data: Tensor, logcallback) -> None:
        dense = np.asarray(data.dense)
        mode_order = normalize_mode_order(self.cfg["mode_order"], dense.ndim)
        permuted = np.transpose(dense, mode_order)

        self.mode_order = mode_order
        self.inverse_order = inverse_mode_order(mode_order)
        self.original_shape = tuple(int(v) for v in dense.shape)
        self.permuted_shape = tuple(int(v) for v in permuted.shape)
        self.cores, self.ranks = tensor_ring_svd(
            permuted,
            rank_caps=self.cfg["rank_caps"],
            svd_driver=self.cfg["svd_driver"],
        )
        self.fitted = True

        if logcallback is not None:
            logcallback.addlog(
                {
                    "method": "tensor_ring",
                    "mode_order": list(self.mode_order),
                    "ranks": tensor_ring_ranks(self.cores),
                    "params": tensor_ring_num_params(self.cores),
                    "note": self.cfg.get("note"),
                }
            )

    def get_cores(self):
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing cores.")
        return [np.array(core, copy=True) for core in self.cores]

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.original_shape)))
        nodes: list[TensorNetworkNode] = []

        for pos, core in enumerate(self.cores):
            out_idx = output_indices[self.mode_order[pos]]
            if pos == 0:
                tensor = np.asarray(core[0, :, :])
                indices = (out_idx, "tr_bond_0")
            elif pos == len(self.cores) - 1:
                tensor = np.asarray(core[:, :, 0])
                indices = (f"tr_bond_{pos - 1}", out_idx)
            else:
                tensor = np.asarray(core)
                indices = (f"tr_bond_{pos - 1}", out_idx, f"tr_bond_{pos}")
            nodes.append(
                TensorNetworkNode(
                    name=f"tr_core_{pos}",
                    tensor=tensor,
                    indices=indices,
                )
            )

        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    def get_num_params(self) -> int:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_num_params.")
        return tensor_ring_num_params(self.cores)
