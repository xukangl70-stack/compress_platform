from __future__ import annotations

from typing import Any

from experiments.base import BaseExperiment
from src.data import SimulinkData
from src.methods import TensorRingSVDCompression
from src.reconstructors import ExactTNCReconstructor
from src.tasks.compress import CompressTask


SOURCE_QUANT_DATA_CONFIG: dict[str, Any] = {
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
}


SOURCE_QUANT_TR_CONFIG: dict[str, Any] = {
    "mode_order": (0, 2, 3, 1, 4),
    "tr_ranks": (1, 2, 4, 4, 8, 1),
    "start_mode": 0,
    "svd_method": "truncated_svd",
    "note": "source quant experiment",
}


SOURCE_QUANT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "mode": "source_quant",
    "bitwidth": 6,
    "signed": True,
    "codebook": "symmetric",
    "qmin": -31,
    "qmax": 31,
    "scale_strategy": "max_abs",
    "granularity": "per_component",
    "input_quant": True,
    "param_quant": False,
    "process_requant": False,
    "output_quant": True,
    "requant_policy": "none",
    "percentile": 0.999,
    "input_granularity": "per_component",
    "param_granularity": "per_core",
    "process_granularity": "per_component",
    "output_granularity": "per_component",
}


class SourceQuantExperiment(BaseExperiment):
    name = "source_quant"
    description = "Source quantization only: X -> X_q -> compress(X_q) -> reconstruct -> Xhat_q."

    def get_config(self) -> dict[str, Any]:
        return {
            "data": dict(SOURCE_QUANT_DATA_CONFIG),
            "method": {"name": "tensor_ring_svd", **dict(SOURCE_QUANT_TR_CONFIG)},
            "reconstructor": "exact_tnc",
            "quant": dict(SOURCE_QUANT_CONFIG),
        }

    def _run_case(self, tensor_name: str) -> dict[str, Any]:
        dataset = SimulinkData(tensor_name=tensor_name, **SOURCE_QUANT_DATA_CONFIG)
        method = TensorRingSVDCompression(**SOURCE_QUANT_TR_CONFIG)
        reconstructor = ExactTNCReconstructor()
        task = CompressTask(log_level=0)
        task.setup(dataset, method, reconstructor, quant_cfg=SOURCE_QUANT_CONFIG)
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
                    f"{item.get('nmse_float_ref', float('nan')):.6e}",
                    f"{item.get('nmse_quant_ref', float('nan')):.6e}",
                ]
            )

        return {
            "summary": {
                "experiment": self.name,
                "quant_mode": SOURCE_QUANT_CONFIG["mode"],
                "bitwidth": SOURCE_QUANT_CONFIG["bitwidth"],
                "num_tensors": 2,
            },
            "table": {
                "headers": [
                    "Method",
                    "Tensor",
                    "QuantEnabled",
                    "Bitwidth",
                    "CR",
                    "NMSE(float ref)",
                    "NMSE(quant ref)",
                ],
                "rows": rows,
            },
        }
