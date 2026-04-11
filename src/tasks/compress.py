from src.tasks.base import BaseTask
from src.types import Result, LogCallback
from src.methods.base import BaseCompressMethod
from typing import Any
from src.data.base import BaseData
import numpy as np
from src.metrics import CR, NMSE, NMSE_dB, RMSE, val_NMSE_dense, val_RMSE_dense
from src.quantization import (
    QuantizationRuntimeConfig,
    maybe_apply_source_quant,
    merge_quant_config,
    quantize_tensor,
)
from src.reconstructors.base import BaseReconstructor
from src.types import Tensor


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
        quant_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.method = method
        self.reconstructor = reconstructor
        self.quant_cfg = dict(quant_cfg or {})
        self.runtime_quant = QuantizationRuntimeConfig(**self.quant_cfg) if self.quant_cfg else QuantizationRuntimeConfig()

    @staticmethod
    def _to_tensor(dense: np.ndarray | Any) -> Tensor:
        arr = np.asarray(dense)
        return Tensor(shape=arr.shape, dense=arr)

    def _resolve_method_quant_cfg(self) -> dict[str, Any]:
        override = {}
        if hasattr(self.method, "cfg"):
            override = dict(getattr(self.method, "cfg", {}).get("quant", {}))
        if "granularity" in override and "param_granularity" not in override:
            override["param_granularity"] = override["granularity"]
        return merge_quant_config(self.runtime_quant.to_dict(), override)

    def _resolve_reconstructor_quant_cfg(self) -> dict[str, Any]:
        if self.reconstructor is None:
            return dict(self.runtime_quant.to_dict())
        override = dict(getattr(self.reconstructor, "cfg", {}).get("quant", {}))
        return merge_quant_config(self.runtime_quant.to_dict(), override)

    def run(self) -> Result:
        if not isinstance(self.method, BaseCompressMethod) or not isinstance(self.dataset, BaseData):
            raise ValueError("Method and data must be set before running the task.")
        data_fit_float = self.dataset.get(split="fit")
        data_eval_float = self.dataset.get(split="eval")
        source_quant = maybe_apply_source_quant(
            data_fit_float.dense,
            data_eval_float.dense,
            self.runtime_quant,
        )
        self.source_quant_fit = source_quant.fit_quant
        self.source_quant_eval = source_quant.eval_quant
        data_fit = self._to_tensor(source_quant.fit_dense)
        self.data_eval_quant_ref = self._to_tensor(source_quant.eval_dense)

        self.data_fit_float = self._to_tensor(data_fit_float.dense)
        self.data_eval_float = self._to_tensor(data_eval_float.dense)
        self.data_fit_quant = data_fit

        self.method_quant_cfg = self._resolve_method_quant_cfg()
        self.reconstructor_quant_cfg = self._resolve_reconstructor_quant_cfg()
        if hasattr(self.method, "set_quant_config"):
            self.method.set_quant_config(self.method_quant_cfg)
        if self.reconstructor is not None and hasattr(self.reconstructor, "set_quant_config"):
            self.reconstructor.set_quant_config(self.reconstructor_quant_cfg)

        self.method.fit(data_fit, self.logcallback)
        eval = self.evaluate()
        logs = self.logcallback.logs
        if self.runtime_quant.enabled and self.runtime_quant.log_process:
            quant_log = {
                "quant": {
                    "mode": self.runtime_quant.mode,
                    "enabled": bool(self.runtime_quant.enabled),
                    "input_quant": bool(self.runtime_quant.input_quant),
                    "param_quant": bool(self.runtime_quant.param_quant),
                    "process_requant": bool(self.runtime_quant.process_requant),
                    "requant_policy": str(self.runtime_quant.requant_policy),
                }
            }
            if logs is None:
                logs = [quant_log]
            else:
                logs.append(quant_log)
        return Result(eval, logs)
    
    def evaluate(self) -> dict:
        if self.method is None or self.dataset is None:
            raise ValueError("Method and data must be set before evaluation.")
        data_eval = self.data_eval_float
        data_quant_ref = self.data_eval_quant_ref
        size = self.dataset.get_size()
        tensor_name = self.dataset.get_name()
        if self.reconstructor is None:
            rec_float = self.method.reconstruct()
            requantize_count = 0
            process_records = []
        else:
            rec_float = self.reconstructor.reconstruct(self.method)
            process_meta = getattr(self.reconstructor, "last_quant_process", None) or {}
            requantize_count = int(process_meta.get("requantize_count", 0))
            process_records = process_meta.get("records", [])

        if self.runtime_quant.enabled and self.runtime_quant.output_quant:
            output_spec = self.runtime_quant.build_spec(granularity=self.runtime_quant.output_granularity)
            output_quant = quantize_tensor(rec_float.dense, output_spec)
            rec_quant = self._to_tensor(output_quant.dequantized)
            output_quant_meta = dict(output_quant.meta)
        else:
            rec_quant = self._to_tensor(rec_float.dense)
            output_quant_meta = {}

        rec_size = self.method.get_num_params()
        eval = {}
        eval.update(CR(size, rec_size, tensor_name))
        eval.update(RMSE(data_eval, rec_float, tensor_name))
        eval.update(NMSE(data_eval, rec_float, tensor_name))
        eval.update(NMSE_dB(data_eval, rec_float, tensor_name))

        nmse_float_ref = val_NMSE_dense(data_eval.dense, rec_float.dense)
        nmse_quant_ref = val_NMSE_dense(data_quant_ref.dense, rec_quant.dense)
        rmse_quant_ref = val_RMSE_dense(data_quant_ref.dense, rec_quant.dense)

        source_meta = dict(self.source_quant_eval.meta) if self.source_quant_eval is not None else {}
        quant_saturation_ratio = source_meta.get("quant_saturation_ratio", 0.0)
        quant_step_size_real = source_meta.get("quant_step_size_real", None)
        quant_step_size_imag = source_meta.get("quant_step_size_imag", None)

        storage_stats = (
            self.method.get_storage_stats()
            if hasattr(self.method, "get_storage_stats")
            else {"param_bits": rec_size * 64, "effective_storage_bits": rec_size * 64}
        )
        effective_param_quant = bool(storage_stats.get("param_quant_enabled", self.runtime_quant.param_quant))
        original_bits = int(np.asarray(data_eval.dense).size * np.asarray(data_eval.dense).dtype.itemsize * 8)
        effective_storage_bits = int(storage_stats.get("effective_storage_bits", rec_size * 64))
        storage_cr_bits = float(original_bits / effective_storage_bits) if effective_storage_bits > 0 else float("inf")
        process_policy = getattr(self.reconstructor, "last_quant_process", {}) or {}
        effective_requant_policy = process_policy.get("policy", str(self.runtime_quant.requant_policy))

        eval.update(
            {
                "quant_enabled": bool(self.runtime_quant.enabled),
                "quant_mode": str(self.runtime_quant.mode),
                "input_quant": bool(self.runtime_quant.input_quant),
                "param_quant": effective_param_quant,
                "process_requant": bool(self.runtime_quant.process_requant),
                "requant_policy": str(effective_requant_policy),
                "bitwidth": int(self.runtime_quant.bitwidth),
                "scale_strategy": str(self.runtime_quant.scale_strategy),
                "granularity": str(self.runtime_quant.granularity),
                "nmse_float_ref": float(nmse_float_ref),
                "nmse_quant_ref": float(nmse_quant_ref),
                "nmse_quantized_output_vs_quantized_ref": float(nmse_quant_ref),
                "rmse_quant_ref": float(rmse_quant_ref),
                "quant_saturation_ratio": float(quant_saturation_ratio),
                "quant_step_size_real": quant_step_size_real,
                "quant_step_size_imag": quant_step_size_imag,
                "output_quant_saturation_ratio": output_quant_meta.get("quant_saturation_ratio"),
                "param_bits": int(storage_stats.get("param_bits", rec_size * 64)),
                "effective_storage_bits": int(effective_storage_bits),
                "storage_compression_ratio_bits": float(storage_cr_bits),
                "requantize_count": int(requantize_count),
                "requantize_records": process_records,
            }
        )
        return eval

