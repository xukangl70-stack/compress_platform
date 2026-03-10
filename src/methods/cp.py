from typing import Any, Dict, Optional
from src.methods.base import BaseCompressMethod
from src.types import Tensor
import numpy as np
import tensorly as tl
from tensorly.decomposition import parafac
from tensorly import cp_to_tensor


class CPCompression(BaseCompressMethod):

    def __init__(self, **method_cfg: Any) -> None:
        super().__init__()
        self.cfg = method_cfg
        self.fitted = False

    def fit(self, data, logcallback):

        for which in ["c", "w"]:
            dense = data[which].dense
            rank = self.cfg[which + "_rank"]

            weights, factors = parafac(dense, rank=rank, n_iter_max=self.cfg['n_iter_max'], init=self.cfg["init_method"])
            if weights is None:
                weights = np.ones(factors[0].shape[1])

            setattr(self, which + "_weights", np.array(weights))
            setattr(self, which + "_factors", [np.array(f) for f in factors])

        self.fitted = True

    def reconstruct(self) -> Dict[str, Tensor]:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")
        
        data = {}
        for which in ["c", "w"]:
            dense = cp_to_tensor((getattr(self, which + "_weights"), getattr(self, which + "_factors")))
            dense = np.array(dense)
            data[which] = Tensor(shape=dense.shape, dense=dense)
        return data

    def get_num_params(self) -> Dict[str, int]:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_num_params.")

        n_params = {}
        for which in ["c", "w"]:
            weights = getattr(self, which + "_weights")
            factors = getattr(self, which + "_factors")
            count = int(np.prod(weights.shape))
            for factor in factors:
                count += int(np.prod(factor.shape))
            n_params[which] = count
        return n_params
