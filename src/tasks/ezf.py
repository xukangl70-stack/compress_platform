from typing import Any

from src.methods.base import BaseMethod
from src.reconstructors.base import BaseReconstructor
from src.tasks.base import BaseTask
from src.types import Result


class EZFTask(BaseTask):
    def __init__(self, **task_cfg: Any) -> None:
        super().__init__()
        self.cfg = task_cfg

    def setup(
        self,
        dataset: Any,
        method: BaseMethod,
        reconstructor: BaseReconstructor,
    ) -> None:
        self.dataset = dataset
        self.method = method
        self.reconstructor = reconstructor

    def run(self) -> Result:
        if self.method is None or not self.method.fitted:
            raise ValueError("EZFTask requires a fitted compression method.")
        return Result(self.evaluate())

    def evaluate(self) -> dict:
        if self.method is None or self.dataset is None or self.reconstructor is None:
            raise ValueError("Method, data, and reconstructor must be set before EZF evaluation.")
        if self.dataset.get_name() != "channel":
            return {}

        if "reconstruction_mac" not in self.reconstructor.last_stats:
            self.reconstructor.reconstruct(self.method)

        ezf_mac = int(self.dataset.get_stats().get("ezf_mac", 0))
        decomposition_mac = int(self.method.last_stats.get("decomposition_mac", 0))
        reconstruction_mid_mac = int(self.method.last_stats.get("reconstruction_mid_mac", 0))
        reconstruction_mac = int(self.reconstructor.last_stats.get("reconstruction_mac", 0))
        dense_ezf_mac = ezf_mac

        numerator = decomposition_mac + reconstruction_mid_mac + reconstruction_mac + dense_ezf_mac
        return {
            "ezf_mac": ezf_mac,
            "dense_ezf_mac": dense_ezf_mac,
            "calculation_expansion_ratio": numerator / ezf_mac if ezf_mac else float("inf"),
        }
