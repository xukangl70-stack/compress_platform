"""CP compression method wrapper with graceful fallback."""
from __future__ import annotations

from typing import Any, List, Dict

import numpy as np

from src.methods.base import BaseCompressionMethod
from src.registry import register_method
from src.types import TensorData

from src.utils.validate import validate_cp_rank

import tensorly as tl
from tensorly.decomposition import parafac
from tensorly import cp_to_tensor


@register_method("CPCompressionMethod")
class CPCompressionMethod(BaseCompressionMethod):
    """
    CP decomposition for compression/representation.

    Params:
    - rank
    - n_iter
    - init_method
    """

    capabilities = {
        "supports_complex": True,
        "supports_gpu": False,
    }

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        for name in ["channel", "weights"]:
            setattr(self, name + "_" + "weights", None)
            setattr(self, name + "_" + "factors", None)
            setattr(self, name + "_" + "shape", None)

    def fit(self, pair: Dict[str, TensorData], callbacks=None) -> "CPCompressionMethod":
        n_iter = int(self.config.get("n_iter"))
        init_method = self.config.get("init_method")
        ranks = self.config.get("ranks")
        for name in ["channel", "weights"]:
            tensor = pair[name]
            rank = ranks[name]
            setattr(self, name + "_" + "shape", tensor.shape)
            rank = validate_cp_rank(rank)
            weights, factors = parafac(tensor.dense, rank=rank, n_iter_max=n_iter, init=init_method)
            setattr(self, name + "_" + "weights", np.array(weights))
            setattr(self, name + "_" + "factors", [np.array(f) for f in factors])
            self.history.append({"stage": "fit " + name, "rank": rank, "n_iter": n_iter})
        return self

    def reconstruct(self):
        recon = {}
        for name in ["channel", "weights"]:
            weights = getattr(self, name + "_" + "weights")
            factors = getattr(self, name + "_" + "factors")
            recon[name] = np.array(cp_to_tensor((weights, factors)))
        return recon

    def state_dict(self):
        sd = {}
        for name in ["channel", "weights"]:
            sd.update({name + "_" + "weights": getattr(self, name + "_" + "weights")})
            sd.update({name + "_" + "factors": getattr(self, name + "_" + "factors")})
            sd.update({name + "_" + "shape": getattr(self, name + "_" + "shape")})
        return sd

    def load_state_dict(self, state):
        for name in ["channel", "weights"]:
            setattr(self, name + "_" + "weights", state.get(name + "_" + "weights"))
            setattr(self, name + "_" + "factors", state.get(name + "_" + "factors"))
            setattr(self, name + "_" + "shape", state.get(name + "_" + "shape"))

    def num_params(self) -> List[int]:
        n_params = {}
        for name in ["channel", "weights"]:
            total = 0
            weights = getattr(self, name + "_" + "weights")
            factors = getattr(self, name + "_" + "factors")
            if weights is not None:
                total += int(np.prod(weights.shape))
            for f in factors:
                total += int(np.prod(f.shape))
            n_params[name] = total
        return n_params
