from __future__ import annotations

from typing import Any

from experiments.base import BaseExperiment
from src.data import SimulinkData
from src.methods import TensorRingSVDCompression
from src.reconstructors import ExactTNCReconstructor
from src.tasks.compress import CompressTask


PREPROCESS_QUANT_DATA_CONFIG: dict[str, Any] = {
    "path": "data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat",
    "cache_path": "data/preprocessed_tensors.npz",
    "use_cache": True,
    "num_users": 16,
    "num_tx": 256,
    "num_rx": 4,
    "num_subc": 816,
    "num_time": 8,
    "subc_per_rbg": 48,
    "num_sum": 12,
    "num_streams": 4,
    "alpha": 1e-9,
    "quant_enabled": True,
    "quant_bitwidth": 6,
}


PREPROCESS_QUANT_TR_CONFIG: dict[str, Any] = {
    "mode_order": (0, 2, 3, 1, 4),
    "tr_ranks": (1, 2, 4, 4, 8, 1),
    "start_mode": 0,
    "svd_method": "truncated_svd",
    "note": "source quant experiment",
}


class PreprocessQuantExperiment(BaseExperiment):
    name = "preprocess_quant"
    description = "Data preprocessing quantization only: quantize data once before compression."

    def get_config(self) -> dict[str, Any]:
        return {
            "data": dict(PREPROCESS_QUANT_DATA_CONFIG),
            "method": {"name": "tensor_ring_svd", **dict(PREPROCESS_QUANT_TR_CONFIG)},
            "reconstructor": "exact_tnc",
        }

    def _run_case(self, tensor_name: str) -> dict[str, Any]:
        dataset = SimulinkData(tensor_name=tensor_name, **PREPROCESS_QUANT_DATA_CONFIG)
        method = TensorRingSVDCompression(**PREPROCESS_QUANT_TR_CONFIG)
        reconstructor = ExactTNCReconstructor()
        task = CompressTask(log_level=0)
        task.setup(dataset, method, reconstructor)
        result = task.run()
        return dict(result.eval)

    def run_once(self) -> dict[str, Any]:
        return {
            "channel": self._run_case("channel"),
            "weights": self._run_case("weights"),
        }

    def analyze_results(self, results: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for tensor_name in ("channel", "weights"):
            item = results[tensor_name]
            rows.append(
                [
                    "tr_svd",
                    tensor_name,
                    "yes" if item.get("quant_enabled") else "no",
                    item.get("bitwidth"),
                    f"{item.get(f'{tensor_name}_CR', float('nan')):.6f}",
                    f"{item.get(f'{tensor_name}_NMSE', float('nan')):.6e}",
                    f"{item.get(f'{tensor_name}_NMSE_dB', float('nan')):.6e}",
                ]
            )

        return {
            "summary": {
                "experiment": self.name,
                "bitwidth": PREPROCESS_QUANT_DATA_CONFIG["quant_bitwidth"],
                "num_tensors": 2,
            },
            "table": {
                "headers": [
                    "Method",
                    "Tensor",
                    "QuantEnabled",
                    "Bitwidth",
                    "CR",
                    "NMSE",
                    "NMSE_dB",
                ],
                "rows": rows,
            },
        }
