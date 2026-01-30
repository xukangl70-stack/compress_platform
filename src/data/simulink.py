from __future__ import annotations

from typing import Any, Dict, Tuple, List

import numpy as np

from src.data.base import BaseDataset
from src.registry import register_dataset
from src.types import TensorData


@register_dataset("SimulinkDataset")
class SimulinkDataset(BaseDataset):
    """Simulink channel tensor with weight computed"""

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        path = config.get("path")
        weights_var = config.get("weights_var")
        channel_var = config.get("channel_var")
        dataset = np.load(path)

        self._tensors: Dict[str, TensorData] = {}
        for var, name in [(channel_var, "channel"), (weights_var, "weights")]:
            data = dataset[var]
            self._tensors[name] = TensorData(
                shape = data.shape,
                dense = data,
                meta={'name': name}
            )

        self.meta = {
            "name": "SimulinkDataset"
        }

    def get(self, name: str) -> TensorData:
        if name not in self._tensors:
            raise KeyError(f"Unknown name '{name}'.")
        return self._tensors[name]
