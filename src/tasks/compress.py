from src.tasks.base import BaseTask
from src.types import Result, LogCallback
from src.methods.base import BaseCompressMethod
from typing import Any
from src.data.base import BaseData
from src.metrics import CR, NMSE, NMSE_dB, RMSE
from src.reconstructors.base import BaseReconstructor
from src.reconstructors.exact import ExactTNCReconstructor
from time import perf_counter
from statistics import median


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
        return Result(eval, self.logcallback.logs)

    def _benchmark_reconstruction(self, fn):
        warmup = int(self.cfg.get("benchmark_warmup", 3))
        repeats = int(self.cfg.get("benchmark_repeats", 21))
        for _ in range(max(warmup, 0)):
            fn()
        timings = []
        last = None
        for _ in range(max(repeats, 1)):
            start = perf_counter()
            last = fn()
            timings.append(perf_counter() - start)
        return last, float(median(timings))
    
    def evaluate(self) -> dict:
        if self.method is None or self.dataset is None:
            raise ValueError("Method and data must be set before evaluation.")
        data_eval = self.dataset.get(split='eval')
        size = self.dataset.get_size()
        tensor_name = self.dataset.get_name()
        exact_reconstructor = ExactTNCReconstructor()

        if self.reconstructor is None:
            rec, reconstruction_time_sec = self._benchmark_reconstruction(self.method.reconstruct)
            exact_rec = rec
            exact_time_sec = reconstruction_time_sec
            reconstructor_name = "method_reconstruct"
        elif isinstance(self.reconstructor, ExactTNCReconstructor):
            rec, reconstruction_time_sec = self._benchmark_reconstruction(lambda: self.reconstructor.reconstruct(self.method))
            exact_rec = rec
            exact_time_sec = reconstruction_time_sec
            reconstructor_name = "exact_tnc"
        else:
            rec, reconstruction_time_sec = self._benchmark_reconstruction(lambda: self.reconstructor.reconstruct(self.method))
            exact_rec, exact_time_sec = self._benchmark_reconstruction(lambda: exact_reconstructor.reconstruct(self.method))
            reconstructor_name = type(self.reconstructor).__name__

        rec_size = self.method.get_num_params()
        eval = {}
        eval.update(CR(size, rec_size, tensor_name))
        eval.update(RMSE(data_eval, rec, tensor_name))
        eval.update(NMSE(data_eval, rec, tensor_name))
        eval.update(NMSE_dB(data_eval, rec, tensor_name))
        eval["quant_enabled"] = bool(self.dataset.cfg.get("quant_enabled", False))
        eval["bitwidth"] = int(self.dataset.cfg.get("quant_bitwidth", 6))
        eval["reconstructor_name"] = reconstructor_name
        eval["reconstruction_time_sec"] = float(reconstruction_time_sec)
        eval["exact_reconstruction_time_sec"] = float(exact_time_sec)
        eval["reconstruction_speedup_vs_exact"] = float(exact_time_sec / reconstruction_time_sec) if reconstruction_time_sec > 0.0 else float("inf")
        exact_nmse_db_key = f"exact_baseline_{tensor_name}_NMSE_dB"
        eval[exact_nmse_db_key] = float(NMSE_dB(data_eval, exact_rec, tensor_name)[f"{tensor_name}_NMSE_dB"])
        return eval

