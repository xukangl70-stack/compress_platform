"""Method base class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, Optional, List

from src.types import TensorData


class BaseMethod(ABC):
    """Base interface for tensor methods."""

    capabilities: Dict[str, bool] = {
        "supports_complex": False,
        "supports_gpu": False,
    }

    def __init__(self, **config: Any) -> None:
        self.config = config
        self.history: list[Dict[str, Any]] = []

    @abstractmethod
    def fit(self, pair: Dict[str, TensorData], callbacks: Optional[Iterable[Any]] = None) -> "BaseMethod":
        raise NotImplementedError

    def reconstruct(self):
        return None

    def get_params(self) -> Dict[str, Any]:
        return dict(self.config)

    def state_dict(self) -> Dict[str, Any]:
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        _ = state

    def num_params(self) -> List[int]:
        return 0


class BaseCompressionMethod(BaseMethod):
    """Base interface for compression/representation methods."""

    @abstractmethod
    def reconstruct(self):
        raise NotImplementedError
