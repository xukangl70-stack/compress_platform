from src.tasks.base import BaseTask
from src.types import Result, LogCallback
from src.methods.base import BaseCompressMethod
from typing import Any
from src.data.base import BaseData
from src.metrics import CR, NMSE, NMSE_dB, RMSE
from src.reconstructors.base import BaseReconstructor


class CompressTask(BaseTask):
    def __init__(self, **task_cfg: Any) -> None:
        super().__init__()
        self.cfg = task_cfg
        self.logcallback = LogCallback(log_level=self.cfg["log_level"])

    def setup(
        self,
        dataset: BaseData,
        method: BaseCompressMethod,
        reconstructor: BaseReconstructor | None = None,
    ) -> None:
        self.dataset = dataset
        self.method = method
        self.reconstructor = reconstructor

    def run(self) -> Result:
        if not isinstance(self.method, BaseCompressMethod) or not isinstance(self.dataset, BaseData):
            raise ValueError("Method and data must be set before running the task.")
        data_fit = self.dataset.get(split="fit")
        self.method.fit(data_fit, self.logcallback)
        eval = self.evaluate()
        logs = self.logcallback.logs
        return Result(eval, logs)
    
    def evaluate(self) -> dict:
        if self.method is None or self.dataset is None:
            raise ValueError("Method and data must be set before evaluation.")
        data_eval = self.dataset.get(split='eval')
        size = self.dataset.get_size()
        tensor_name = self.dataset.get_name()
        if self.reconstructor is None:
            rec = self.method.reconstruct()
        else:
            rec = self.reconstructor.reconstruct(self.method)
        rec_size = self.method.get_num_params()
        eval = {}
        eval.update(CR(size, rec_size, tensor_name))
        eval.update(RMSE(data_eval, rec, tensor_name))
        eval.update(NMSE(data_eval, rec, tensor_name))
        eval.update(NMSE_dB(data_eval, rec, tensor_name))
        return eval

