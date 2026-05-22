from abc import ABC, abstractmethod
from src.types import Result
from typing import Any, Optional
from src.methods.base import BaseMethod
from src.reconstructors.base import BaseReconstructor


class BaseTask(ABC):

    def __init__(self) -> None:
        self.method: Optional[BaseMethod] = None
        self.dataset: Optional[Any] = None
        self.reconstructor: Optional[BaseReconstructor] = None

    @abstractmethod
    def run(self) -> Result:
        raise NotImplementedError
    
    @abstractmethod
    def evaluate(self) -> dict:
        raise NotImplementedError
