from abc import ABC, abstractmethod
from typing import Any
from src.methods.ops import MacCounter
from src.types import Tensor, TensorNetwork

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

    def get_num_params(self) -> int:
        network = self.get_tensor_network()
        return int(sum(node.tensor.size for node in network.nodes))

    def reconstruct(self) -> Tensor:
        return self.get_tensor_network().contract()
