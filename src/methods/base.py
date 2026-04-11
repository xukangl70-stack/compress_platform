from abc import ABC, abstractmethod
from typing import Any
from src.tnc import TensorNetwork
from src.types import LogCallback
from src.types import Tensor
import numpy as np

class BaseMethod(ABC):
    def __init__(self, **method_cfg: Any) -> None:
        self.cfg = method_cfg
        self.fitted = False
        self.quant_cfg: dict[str, Any] = {}

    @abstractmethod
    def get_tensor_network(self) -> TensorNetwork:
        raise NotImplementedError
    
    @abstractmethod
    def get_num_params(self) -> int:
        raise NotImplementedError

    def set_quant_config(self, quant_cfg: dict[str, Any] | None) -> None:
        self.quant_cfg = dict(quant_cfg or {})

    def reconstruct(self) -> Tensor:
        return self.get_tensor_network().contract()

    def get_storage_stats(self) -> dict[str, Any]:
        num_params = int(self.get_num_params())
        bits_per_param = 64
        if hasattr(self, "cores"):
            sample = np.asarray(self.cores[0]) if self.cores else np.array([0.0])
            bits_per_param = int(sample.dtype.itemsize * 8)
        elif hasattr(self, "factors"):
            sample = np.asarray(self.factors[0]) if self.factors else np.array([0.0])
            bits_per_param = int(sample.dtype.itemsize * 8)
        elif hasattr(self, "weights"):
            sample = np.asarray(self.weights)
            bits_per_param = int(sample.dtype.itemsize * 8)

        param_bits = int(num_params * bits_per_param)
        return {
            "float_param_count": num_params,
            "param_bits": param_bits,
            "effective_storage_bits": param_bits,
        }


class BaseCompressMethod(BaseMethod):

    @abstractmethod
    def fit(self, data: Tensor, logcallback: LogCallback) -> None:
        raise NotImplementedError
