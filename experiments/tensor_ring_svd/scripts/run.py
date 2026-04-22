from __future__ import annotations

from typing import Any

from experiments.base import BaseExperiment
from src.data import SimulinkData
from src.methods import TensorRingSVDCompression
from src.reconstructors import SimpleSVDReconstructor
from src.tasks.compress import CompressTask


TR_SVD_DATA_CONFIG: dict[str, Any] = {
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
    description = "Tensor Ring SVD with simple_svd reconstruction and automatic exact_tnc baseline metrics."

    TARGET_NMSE_DB = -30.0
    CANDIDATE_CONFIGS: dict[str, list[tuple[str, int]]] = {
        "channel": [("tr_bond_0", 2)],
        "weights": [("tr_bond_0", 2)],
    }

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

    @staticmethod
    def _task_config() -> dict[str, Any]:
        return {
            "log_level": 0,
            "benchmark_warmup": 3,
            "benchmark_repeats": 21,
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "data": self._data_config(),
            "method": {
                "svd_method": "truncated_svd",
                "channel": self._method_config("channel"),
                "weights": self._method_config("weights"),
            },
            "task": self._task_config(),
            "reconstructor": {
                "name": "simple_svd",
                "svd_driver": "gesdd",
            },
            "target_nmse_db": self.TARGET_NMSE_DB,
            "search": {
                "candidate_configs": {
                    key: [{"partition_key": partition_key, "projector_rank": rank} for partition_key, rank in value]
                    for key, value in self.CANDIDATE_CONFIGS.items()
                },
            },
        }

    def _evaluate_candidate(self, tensor_name: str, partition_key: str, projector_rank: int) -> dict[str, Any]:
        dataset = SimulinkData(tensor_name=tensor_name, **self._data_config())
        method = TensorRingSVDCompression(
            **self._method_config(tensor_name),
            svd_method="truncated_svd",
            note="TR-SVD method with tensor-specific low-loss configuration",
        )
        reconstructor = SimpleSVDReconstructor(
            partition_key=partition_key,
            projector_rank=projector_rank,
            svd_driver="gesdd",
        )
        task = CompressTask(**self._task_config())
        task.setup(dataset, method, reconstructor)
        result = task.run()
        eval_dict = dict(result.eval)
        bond_dim = int(method.get_tensor_network().get_partition_dim(partition_key))

        return {
            "tensor_name": tensor_name,
            "shape": list(dataset.get("eval").dense.shape),
            "method_mode_order": list(self._method_config(tensor_name)["mode_order"]),
            "method_tr_ranks": list(method.ranks),
            "method_params": int(method.get_num_params()),
            "partition_key": partition_key,
            "bond_dim": bond_dim,
            "projector_rank": int(projector_rank),
            "eval": eval_dict,
            "meets_target": bool(eval_dict[f"{tensor_name}_NMSE_dB"] <= self.TARGET_NMSE_DB),
        }

    def run_once(self) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for tensor_name in ("channel", "weights"):
            trials = [
                self._evaluate_candidate(tensor_name, partition_key, projector_rank)
                for partition_key, projector_rank in self.CANDIDATE_CONFIGS[tensor_name]
            ]
            feasible = [item for item in trials if item["meets_target"]]
            feasible.sort(
                key=lambda item: (
                    -item["eval"]["reconstruction_speedup_vs_exact"],
                    item["eval"][f"{tensor_name}_NMSE_dB"],
                    item["eval"]["reconstruction_time_sec"],
                )
            )
            results[tensor_name] = {
                "target_nmse_db": self.TARGET_NMSE_DB,
                "trials": trials,
                "num_feasible_trials": len(feasible),
                "best_feasible": feasible[0] if feasible else None,
            }
        return results

    def analyze_results(self, results: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for tensor_name in ("channel", "weights"):
            item = results[tensor_name]["best_feasible"]
            if item is None:
                rows.append([tensor_name, "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"])
                continue
            eval_dict = item["eval"]
            rows.append(
                [
                    tensor_name,
                    tuple(item["shape"]),
                    tuple(item["method_mode_order"]),
                    tuple(item["method_tr_ranks"]),
                    item["partition_key"],
                    item["projector_rank"],
                    item["method_params"],
                    f"{eval_dict[f'{tensor_name}_CR']:.4f}",
                    f"{eval_dict[f'{tensor_name}_NMSE_dB']:.4f}",
                    f"{eval_dict['exact_reconstruction_time_sec']:.6f}",
                    f"{eval_dict['reconstruction_time_sec']:.6f}",
                    f"{eval_dict['reconstruction_speedup_vs_exact']:.4f}",
                ]
            )

        return {
            "summary": {
                "num_tensors": 2,
                "experiment": self.name,
                "target_nmse_db": self.TARGET_NMSE_DB,
            },
            "table": {
                "headers": [
                    "Tensor",
                    "Shape",
                    "Mode Order",
                    "TR Ranks",
                    "Partition",
                    "ProjectorRank",
                    "Params",
                    "CR",
                    "NMSE_dB",
                    "ExactSec",
                    "ReconSec",
                    "Speedup",
                ],
                "rows": rows,
            },
        }
