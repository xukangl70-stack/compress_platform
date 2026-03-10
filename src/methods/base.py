from abc import ABC, abstractmethod
from typing import Dict
from src.types import LogCallback
from src.types import Tensor

class BaseMethod(ABC):
    def __init__(self) -> None:
        self.task_type: str

    @abstractmethod
    def reconstruct(self) -> Dict[str, Tensor]:
        raise NotImplementedError
    
    @abstractmethod
    def get_num_params(self) -> Dict[str, int]:
        raise NotImplementedError


class BaseCompressMethod(BaseMethod):

    @abstractmethod
    def fit(self, data: Dict[str, Tensor], logcallback: LogCallback) -> None:
        raise NotImplementedError
