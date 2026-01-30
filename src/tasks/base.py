"""Task base class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from src.types import Result, TensorData


class BaseTask(ABC):
    """Base task interface."""

    def __init__(self, **config: Any) -> None:
        self.config = config

    @abstractmethod
    def setup(self, dataset) -> Dict[str, TensorData]:
        raise NotImplementedError

    @abstractmethod
    def run(self, method, pair: Dict[str, TensorData]) -> Result:
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, method, pair: Dict[str, TensorData]) -> Dict[str, Any]:
        raise NotImplementedError