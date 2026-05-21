from abc import ABC, abstractmethod
from src.types import Result
from typing import Optional
from src.data.base import BaseData
from src.methods.base import BaseCompressMethod
from src.reconstructors.base import BaseReconstructor


class BaseTask(ABC):

    def __init__(self) -> None:
        self.method: Optional[BaseCompressMethod] = None
        self.dataset: Optional[BaseData] = None
        self.reconstructor: Optional[BaseReconstructor] = None

    @abstractmethod
    def run(self) -> Result:
        raise NotImplementedError
    
    @abstractmethod
    def evaluate(self) -> dict:
        raise NotImplementedError
