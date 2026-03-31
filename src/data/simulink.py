from typing import Any
from src.data.base import BaseData
from src.types import Array
import numpy as np


class SimulinkData(BaseData):
    def __init__(self, **data_cfg: Any) -> None:
        super().__init__(**data_cfg)

    def _make_data(self) -> Array:
        path = self.cfg["path"]
        weights_var = self.cfg["weights_var"]
        channel_var = self.cfg["channel_var"]
        tensor_name = self.cfg["tensor_name"]
        src_data = np.load(path)
        if tensor_name == "channel":
            return src_data[channel_var]
        if tensor_name == "weights":
            return src_data[weights_var]
        raise ValueError(f"Unsupported tensor_name: {tensor_name}")
