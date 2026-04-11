from __future__ import annotations

from typing import Any

from experiments.base import BaseExperiment
from src.data import SimulinkData
from src.methods import TensorRingSVDCompression
from src.metrics import val_NMSE_dB
from src.reconstructors import ExactTNCReconstructor
from src.types import Tensor


TR_SVD_DATA_CONFIG: dict[str, Any] = {
    "path": "data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat",
    "cache_path": "data/preprocessed_tensors.npz",
    "use_cache": False,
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

TR_SVD_CHANNEL_BEST_METHOD: dict[str, Any] = {
    "mode_order": [0, 2, 3, 1, 4],
    "tr_ranks": [1, 8, 64, 224, 256, 1],
    "start_mode": 0,
}

TR_SVD_WEIGHTS_LOW_LOSS_METHOD: dict[str, Any] = {
    "mode_order": [0, 2, 3, 1, 4],
    "tr_ranks": [1, 8, 64, 224, 256, 1],
    "start_mode": 0,
}


class TensorRingSVDExperiment(BaseExperiment):
    name = "tr_svd"
    description = "Tensor Ring SVD baseline using tensor-specific low-loss parameter settings."

    @staticmethod
    def _data_config() -> dict[str, Any]:
        return dict(TR_SVD_DATA_CONFIG)

    @staticmethod
    def _method_config(tensor_name: str) -> dict[str, Any]:
        if tensor_name == "channel":
            return dict(TR_SVD_CHANNEL_BEST_METHOD)
        if tensor_name == "weights":
            return dict(TR_SVD_WEIGHTS_LOW_LOSS_METHOD)
        raise ValueError(f"Unsupported tensor_name: {tensor_name}")

    def get_config(self) -> dict[str, Any]:
        return {
            "data": self._data_config(),
            "method": {
                "svd_method": "truncated_svd",
                "channel": self._method_config("channel"),
                "weights": self._method_config("weights"),
            },
            "reconstructor": "exact_tnc",
            "note": "Channel and weights both use the shared TR-SVD rank setting (1, 8, 64, 224, 256, 1).",
        }

    def _evaluate_one(
        self,
        tensor_name: str,
        mode_order: tuple[int, ...],
        tr_ranks: tuple[int, ...],
        start_mode: int,
    ) -> dict[str, Any]:
        dataset = SimulinkData(tensor_name=tensor_name, **self._data_config())
        tensor = dataset.get("fit")
        method = TensorRingSVDCompression(
            mode_order=mode_order,
            tr_ranks=tr_ranks,
            start_mode=start_mode,
            svd_method="truncated_svd",
            note="Rank-1-closure Tensor Ring exact baseline",
        )
        method.fit(tensor, logcallback=None)
        reconstructed = ExactTNCReconstructor().reconstruct(method).dense
        nmse_db = val_NMSE_dB(
            Tensor(tensor.dense.shape, tensor.dense),
            Tensor(reconstructed.shape, reconstructed),
        )

        return {
            "tensor_name": tensor_name,
            "shape": list(tensor.dense.shape),
            "mode_order": list(mode_order),
            "tr_ranks": [int(v) for v in method.ranks],
            "start_mode": int(start_mode),
            "params": int(method.get_num_params()),
            "compression_ratio": float(tensor.dense.size / method.get_num_params()),
            "nmse_db": float(nmse_db),
        }

    def run_once(self) -> dict[str, Any]:
        return {
            "channel": self._evaluate_one("channel", (0, 2, 3, 1, 4), (1, 8, 64, 224, 256, 1), 0),
            "weights": self._evaluate_one("weights", (0, 2, 3, 1, 4), (1, 8, 64, 224, 256, 1), 0),
        }

    def analyze_results(self, results: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for tensor_name in ("channel", "weights"):
            item = results[tensor_name]
            rows.append(
                [
                    tensor_name,
                    tuple(item["shape"]),
                    tuple(item["mode_order"]),
                    tuple(item["tr_ranks"]),
                    item["start_mode"],
                    item["params"],
                    f"{item['compression_ratio']:.4f}",
                    f"{item['nmse_db']:.4f}",
                ]
            )

        return {
            "summary": {
                "num_tensors": 2,
                "experiment": self.name,
            },
            "table": {
                "headers": ["Tensor", "Shape", "Mode Order", "TR Ranks", "StartMode", "Params", "CR", "NMSE_dB"],
                "rows": rows,
            },
        }
