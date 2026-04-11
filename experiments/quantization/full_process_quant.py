from __future__ import annotations

from typing import Any

from experiments.base import BaseExperiment
from experiments.quantization.source_quant import (
    SOURCE_QUANT_CONFIG,
    SOURCE_QUANT_DATA_CONFIG,
    SOURCE_QUANT_TR_CONFIG,
)
from src.data import SimulinkData
from src.methods import TensorRingSVDCompression
from src.reconstructors import ExactTNCReconstructor
from src.tasks.compress import CompressTask


FULL_PROCESS_CONFIG: dict[str, Any] = {
    **dict(SOURCE_QUANT_CONFIG),
    "mode": "full_process_quant",
    "param_quant": True,
    "process_requant": True,
    "requant_policy": "per_step",
    "param_granularity": "per_core",
    "process_granularity": "per_component",
}


class FullProcessQuantExperiment(BaseExperiment):
    name = "full_process_quant"
    description = "Full-process quantization prototype on TR + exact reconstruction."

    def get_config(self) -> dict[str, Any]:
        return {
            "data": dict(SOURCE_QUANT_DATA_CONFIG),
            "method": {
                "name": "tensor_ring_svd",
                **dict(SOURCE_QUANT_TR_CONFIG),
                "quant": {"param_quant": True, "granularity": "per_core"},
            },
            "reconstructor": "exact_tnc",
            "quant": dict(FULL_PROCESS_CONFIG),
            "compare_against": "source_quant",
        }

    def _run_case(self, tensor_name: str, quant_cfg: dict[str, Any]) -> dict[str, Any]:
        dataset = SimulinkData(tensor_name=tensor_name, **SOURCE_QUANT_DATA_CONFIG)
        method = TensorRingSVDCompression(**SOURCE_QUANT_TR_CONFIG, quant={"param_quant": quant_cfg.get("param_quant", False)})
        reconstructor = ExactTNCReconstructor()
        task = CompressTask(log_level=0)
        task.setup(dataset, method, reconstructor, quant_cfg=quant_cfg)
        return dict(task.run().eval)

    def run_once(self) -> dict[str, Any]:
        results: dict[str, Any] = {"source_quant": {}, "full_process_quant": {}}
        for tensor_name in ("channel", "weights"):
            results["source_quant"][tensor_name] = self._run_case(tensor_name, dict(SOURCE_QUANT_CONFIG))
            results["full_process_quant"][tensor_name] = self._run_case(tensor_name, dict(FULL_PROCESS_CONFIG))
        return results

    def analyze_results(self, results: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for mode in ("source_quant", "full_process_quant"):
            for tensor_name in ("channel", "weights"):
                item = results[mode][tensor_name]
                rows.append(
                    [
                        "tr_svd",
                        tensor_name,
                        mode,
                        item.get("bitwidth"),
                        f"{item.get('nmse_float_ref', float('nan')):.6e}",
                        f"{item.get('nmse_quant_ref', float('nan')):.6e}",
                        item.get("param_bits"),
                        item.get("effective_storage_bits"),
                        f"{item.get('storage_compression_ratio_bits', float('nan')):.6f}",
                        item.get("requantize_count"),
                    ]
                )

        return {
            "summary": {
                "experiment": self.name,
                "baseline_mode": "source_quant",
                "target_mode": "full_process_quant",
                "num_rows": len(rows),
            },
            "table": {
                "headers": [
                    "Method",
                    "Tensor",
                    "Mode",
                    "Bitwidth",
                    "NMSE(float ref)",
                    "NMSE(quant ref)",
                    "param_bits",
                    "effective_storage_bits",
                    "CR(bits)",
                    "requantize_count",
                ],
                "rows": rows,
            },
        }
