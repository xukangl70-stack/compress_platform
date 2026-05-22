from src.tasks.base import BaseTask
from src.types import Result
from src.methods.base import BaseMethod
from typing import Any
from src.metrics import CR, NMSE, NMSE_dB, RMSE
from src.reconstructors.base import BaseReconstructor


class CompressTask(BaseTask):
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
        if not isinstance(self.method, BaseMethod) or self.dataset is None:
            raise ValueError("Method and data must be set before running the task.")
        data = self.dataset.get_data()
        self.method.fit(data)
        eval = self.evaluate()
        return Result(eval)

    def evaluate(self) -> dict:
        if self.method is None or self.dataset is None or self.reconstructor is None:
            raise ValueError("Method, data, and reconstructor must be set before evaluation.")
        data = self.dataset.get_data()
        size = self.dataset.get_size()
        tensor_name = self.dataset.get_name()

        reconstructor = self.reconstructor
        rec = reconstructor.reconstruct(self.method)

        rec_size = self.method.get_num_params()
        eval = {}
        eval.update(CR(size, rec_size, tensor_name))
        eval.update(RMSE(data, rec, tensor_name))
        eval.update(NMSE(data, rec, tensor_name))
        eval.update(NMSE_dB(data, rec, tensor_name))
        eval.update(self.dataset.get_stats())
        eval.update(self.method.last_stats)
        eval.update(reconstructor.last_stats)
        ezf_mac_count = int(eval.get("ezf_mac_count", 0))
        if tensor_name == "channel":
            eval["calculation_expansion_ratio"] = (
                int(eval.get("decomposition_mac_count", 0))
                + int(eval.get("reconstruction_mac_count", 0))
                + ezf_mac_count
            ) / ezf_mac_count
        return eval
