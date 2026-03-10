from abc import ABC, abstractmethod
from src.types import Tensor, Array
from typing import Optional, Any, Dict
import copy


class BaseData(ABC):

    def __init__(self, **data_cfg: Any):
        self.cfg = data_cfg
        self._data = self._make_data()
        self._data_eval = copy.deepcopy(self._data)
    
    @abstractmethod
    def _make_data(self) -> Dict[str, Array]:
        raise NotImplementedError
    
    def get_size(self) -> Dict[str, int]:
        weights = self._data["w"]
        channel = self._data["c"]
        return {
            "w": int(weights.size),
            "c": int(channel.size)
        }

    def get(self, split: str) -> Dict[str, Tensor]:
        if split == 'fit':
            weights = self._data["w"]
            channel = self._data["c"]
        elif split == 'eval':
            weights = self._data_eval["w"]
            channel = self._data_eval["c"]
        else:
            raise ValueError(f"Unsupported split: {split}")
        
        weights_tensor = Tensor(shape=weights.shape, dense=weights)
        channel_tensor = Tensor(shape=channel.shape, dense=channel)
        return {
            "w": weights_tensor,
            "c": channel_tensor
        }
