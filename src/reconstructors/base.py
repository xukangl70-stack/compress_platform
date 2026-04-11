from abc import ABC
from typing import Any

from src.methods.base import BaseMethod
from src.tnc import TensorNetwork


class BaseReconstructor(ABC):
    def __init__(self, **cfg: Any) -> None:
        self.cfg = cfg
        self.quant_cfg: dict[str, Any] = {}
        self.last_quant_process: dict[str, Any] | None = None

    def set_quant_config(self, quant_cfg: dict[str, Any] | None) -> None:
        self.quant_cfg = dict(quant_cfg or {})
        self.last_quant_process = None

    def get_tensor_network(self, method: BaseMethod) -> TensorNetwork:
        return method.get_tensor_network()

    def reconstruct(self, method: BaseMethod):
        return self.get_tensor_network(method).contract()
