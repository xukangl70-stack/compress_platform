from abc import ABC, abstractmethod
from typing import Any
from src.tnc import TensorNetwork
from src.types import LogCallback
from src.types import Tensor

class BaseMethod(ABC):
    def __init__(self, **method_cfg: Any) -> None:
        self.cfg = method_cfg
        self.fitted = False

    @abstractmethod
    def get_tensor_network(self) -> TensorNetwork:
        raise NotImplementedError
    
    @abstractmethod
    def get_num_params(self) -> int:
        raise NotImplementedError

    def reconstruct(self) -> Tensor:
        return self.get_tensor_network().contract()


class BaseCompressMethod(BaseMethod):

    @abstractmethod
    def fit(self, data: Tensor, logcallback: LogCallback) -> None:
        raise NotImplementedError
