from src.tasks.base import BaseTask
from src.types import Result, LogCallback
from src.methods.base import BaseCompressMethod
from typing import Any, Dict
import numpy as np
from src.data.base import BaseData
from src.metrics import CR, NMSE, NMSE_dB, RMSE


class CompressTask(BaseTask):
    def __init__(self, **task_cfg: Any) -> None:
        super().__init__()
        self.cfg = task_cfg
        self.logcallback = LogCallback(log_level=self.cfg["log_level"])

    def setup(self, dataset: BaseData, method: BaseCompressMethod) -> None:
        self.dataset = dataset
        self.method = method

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
        rec = self.method.reconstruct()
        rec_size = self.method.get_num_params()
        eval = {}
        for which in ['c', 'w']:
            eval.update(CR(size[which], rec_size[which], which))
            eval.update(RMSE(data_eval[which], rec[which], which))
            eval.update(NMSE(data_eval[which], rec[which], which))
            eval.update(NMSE_dB(data_eval[which], rec[which], which))
        return eval

