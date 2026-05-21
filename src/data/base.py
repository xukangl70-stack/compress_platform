from abc import ABC, abstractmethod
from src.types import Tensor, Array
from typing import Any
import copy


class BaseData(ABC):

    def __init__(self, **data_cfg: Any):
        self.cfg = data_cfg
        self.tensor_name = self.cfg["tensor_name"]
        self.last_stats: dict[str, Any] = {}
        self._raw_data = self._make_data()
        self._raw_data_eval = copy.deepcopy(self._raw_data)
        self._data = copy.deepcopy(self._raw_data)
        self._data_eval = copy.deepcopy(self._raw_data_eval)
    
    @abstractmethod
    def _make_data(self) -> Array:
        raise NotImplementedError
    
    def get_name(self) -> str:
        return self.tensor_name

    def get_size(self) -> int:
        return int(self._data.size)

    def get_stats(self) -> dict[str, Any]:
        return dict(self.last_stats)

    def get(self, split: str) -> Tensor:
        if split == 'fit':
            dense = self._data
        elif split == 'eval':
            dense = self._data_eval
        else:
            raise ValueError(f"Unsupported split: {split}")

        return Tensor(shape=dense.shape, dense=dense)
