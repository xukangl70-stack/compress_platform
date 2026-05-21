from abc import ABC, abstractmethod
from typing import Any, Mapping
from src.tnc import TensorNetwork
from src.types import Tensor
import numpy as np

class BaseMethod(ABC):
    def __init__(self, **method_cfg: Any) -> None:
        self.cfg = method_cfg
        self.fitted = False
        self.last_stats: dict[str, Any] = {}

    @abstractmethod
    def get_tensor_network(self) -> TensorNetwork:
        raise NotImplementedError
    
    @abstractmethod
    def get_factors(self) -> Mapping[str, Any]:
        raise NotImplementedError

    def _iter_factor_arrays(self):
        factors = self.get_factors()

        def walk(value):
            if isinstance(value, Mapping):
                for item in value.values():
                    yield from walk(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from walk(item)
            else:
                yield np.asarray(value)

        yield from walk(factors)

    def get_num_params(self) -> int:
        return int(sum(array.size for array in self._iter_factor_arrays()))

    def reconstruct(self) -> Tensor:
        return self.get_tensor_network().contract()

    def get_storage_stats(self) -> dict[str, Any]:
        num_params = int(self.get_num_params())
        bits_per_param = 64
        for sample in self._iter_factor_arrays():
            bits_per_param = int(sample.dtype.itemsize * 8)
            break

        param_bits = int(num_params * bits_per_param)
        return {
            "float_param_count": num_params,
            "param_bits": param_bits,
            "effective_storage_bits": param_bits,
        }


class BaseCompressMethod(BaseMethod):

    @abstractmethod
    def fit(self, data: Tensor) -> None:
        raise NotImplementedError
