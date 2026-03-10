from typing import Any, Dict
from pathlib import Path
from src.data.base import BaseData
from src.types import Array
import numpy as np


class SimulinkData(BaseData):
    def __init__(self, **data_cfg: Any) -> None:
        super().__init__(**data_cfg)

    def _make_data(self) -> Dict[str, Array]:
        path = self.cfg["path"]
        weights_var = self.cfg["weights_var"]
        channel_var = self.cfg["channel_var"]
        src_data = np.load(path)
        data = {}
        for var, name in [(channel_var, "c"), (weights_var, "w")]:
            data[name] = src_data[var]
        return data
