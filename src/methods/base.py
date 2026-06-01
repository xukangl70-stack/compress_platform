from abc import ABC, abstractmethod
from typing import Any, Mapping
from src.methods.ops import MacCounter
from src.types import Tensor, TensorNetwork
import numpy as np

class BaseMethod(ABC):

    def __init__(self, **method_cfg: Any) -> None:
        self.cfg = method_cfg
        self.fitted = False
        self.last_stats: dict[str, Any] = {}
        self.ops = self._make_ops()

    def _make_ops(self) -> MacCounter:
        ops_cls = getattr(type(self), "ops_cls", MacCounter)
        return ops_cls()

    @abstractmethod
    def get_tensor_network(self) -> TensorNetwork:
        raise NotImplementedError
    
    @abstractmethod
    def get_factors(self) -> Mapping[str, Any]:
        raise NotImplementedError

    def fit(self, data: Tensor) -> None:
        self.ops = self._make_ops()
        self.last_stats = {}
        self._fit(data)

        if "decomposition_mac_count" not in self.last_stats:
            self.last_stats["decomposition_mac_count"] = int(self.ops.count)

        self.fitted = True

    @abstractmethod
    def _fit(self, data: Tensor) -> None:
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
