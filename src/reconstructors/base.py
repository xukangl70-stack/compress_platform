from abc import ABC
from typing import Any

from src.methods.base import BaseMethod
from src.types import TensorNetwork


class BaseReconstructor(ABC):
    def __init__(self, **cfg: Any) -> None:
        self.cfg = cfg
        self.last_stats: dict[str, Any] = {}

    def get_tensor_network(self, method: BaseMethod) -> TensorNetwork:
        return method.get_tensor_network()

    def reconstruct(self, method: BaseMethod):
        network = self.get_tensor_network(method)
        self.last_stats = network.contraction_stats()
        return network.contract()
