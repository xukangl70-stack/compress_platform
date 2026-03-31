from typing import Any
from src.methods.base import BaseCompressMethod
from src.tnc import TensorNetwork, TensorNetworkNode
from src.types import Tensor
import numpy as np
from tensorly.decomposition import parafac


def _copy_tensor(rank: int) -> np.ndarray:
    copy = np.zeros((rank, rank, rank), dtype=float)
    diag = np.arange(rank)
    copy[diag, diag, diag] = 1.0
    return copy


class CPCompression(BaseCompressMethod):

    def __init__(self, **method_cfg: Any) -> None:
        super().__init__(**method_cfg)

    def fit(self, data: Tensor, logcallback) -> None:
        dense = data.dense
        rank = self.cfg["rank"]
        weights, factors = parafac(
            dense,
            rank=rank,
            n_iter_max=self.cfg["n_iter_max"],
            init=self.cfg["init_method"],
            random_state=0,
        )
        if weights is None:
            weights = np.ones(factors[0].shape[1])

        self.weights = np.array(weights)
        self.factors = [np.array(f) for f in factors]

        self.fitted = True

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.factors)))
        rank = int(self.weights.shape[0])
        nodes: list[TensorNetworkNode] = []

        if len(self.factors) == 1:
            nodes.append(
                TensorNetworkNode(
                    name="cp_weighted_factor_0",
                    tensor=self.factors[0] * self.weights[None, :],
                    indices=(output_indices[0], "cp_rank_0"),
                )
            )
            nodes.append(
                TensorNetworkNode(
                    name="cp_sum",
                    tensor=np.ones((rank,), dtype=self.factors[0].dtype),
                    indices=("cp_rank_0",),
                )
            )
            return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

        nodes.append(
            TensorNetworkNode(
                name="cp_lambda",
                tensor=np.asarray(self.weights),
                indices=("cp_rank_0",),
            )
        )
        nodes.append(
            TensorNetworkNode(
                name="cp_factor_0",
                tensor=np.asarray(self.factors[0]),
                indices=(output_indices[0], "cp_rank_0"),
            )
        )

        for mode in range(1, len(self.factors) - 1):
            left_rank = f"cp_rank_{mode - 1}"
            right_rank = f"cp_rank_{mode}"
            factor_rank = f"cp_factor_rank_{mode}"
            nodes.append(
                TensorNetworkNode(
                    name=f"cp_copy_{mode}",
                    tensor=_copy_tensor(rank).astype(self.factors[mode].dtype, copy=False),
                    indices=(left_rank, right_rank, factor_rank),
                )
            )
            nodes.append(
                TensorNetworkNode(
                    name=f"cp_factor_{mode}",
                    tensor=np.asarray(self.factors[mode]),
                    indices=(output_indices[mode], factor_rank),
                )
            )

        nodes.append(
            TensorNetworkNode(
                name=f"cp_factor_{len(self.factors) - 1}",
                tensor=np.asarray(self.factors[-1]),
                indices=(output_indices[-1], f"cp_rank_{len(self.factors) - 2}"),
            )
        )
        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    def get_num_params(self) -> int:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_num_params.")

        count = int(np.prod(self.weights.shape))
        for factor in self.factors:
            count += int(np.prod(factor.shape))
        return count
