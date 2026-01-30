"""Dataset base class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from src.types import TensorData


class BaseDataset(ABC):
    """Base dataset interface."""

    def __init__(self, **config: Any) -> None:
        self.config = config
        self.meta: Dict[str, Any] = {}

    @abstractmethod
    def get(self, split: str) -> TensorData:
        """Return TensorData for split: train/val/test."""
        raise NotImplementedError