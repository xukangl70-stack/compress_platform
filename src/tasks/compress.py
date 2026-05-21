from src.tasks.base import BaseTask
from src.types import Result
from src.methods.base import BaseCompressMethod
from typing import Any
from src.data.base import BaseData
from src.metrics import CR, NMSE, NMSE_dB, RMSE
from src.reconstructors.base import BaseReconstructor
from src.reconstructors.exact import ExactTNCReconstructor


class CompressTask(BaseTask):
    def __init__(self, **task_cfg: Any) -> None:
        super().__init__()
        self.cfg = task_cfg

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
        self.method.fit(data_fit)
        eval = self.evaluate()
        return Result(eval)

    def evaluate(self) -> dict:
        if self.method is None or self.dataset is None:
            raise ValueError("Method and data must be set before evaluation.")
        data_eval = self.dataset.get(split='eval')
        size = self.dataset.get_size()
        tensor_name = self.dataset.get_name()

        if self.reconstructor is None:
            reconstructor = ExactTNCReconstructor()
            reconstructor_name = "exact_tnc"
        else:
            reconstructor = self.reconstructor
            reconstructor_name = reconstructor.cfg.get("_name", type(reconstructor).__name__)

        rec = reconstructor.reconstruct(self.method)

        rec_size = self.method.get_num_params()
        eval = {}
        eval.update(CR(size, rec_size, tensor_name))
        eval.update(RMSE(data_eval, rec, tensor_name))
        eval.update(NMSE(data_eval, rec, tensor_name))
        eval.update(NMSE_dB(data_eval, rec, tensor_name))
        eval["reconstructor_name"] = reconstructor_name
        eval.update(self.dataset.get_stats())
        eval.update(self.method.last_stats)
        eval.update(reconstructor.last_stats)
        ezf_mac_count = int(eval.get("ezf_mac_count", 0))
        if ezf_mac_count > 0:
            eval["calculation_expansion_ratio"] = (
                int(eval.get("decomposition_mac_count", 0))
                + int(eval.get("reconstruction_mac_count", 0))
                + ezf_mac_count
            ) / ezf_mac_count
        return eval
