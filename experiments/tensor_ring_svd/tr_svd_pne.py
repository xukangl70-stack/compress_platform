from __future__ import annotations

from statistics import median
from time import perf_counter
from typing import Any

from experiments.base import BaseExperiment
from experiments.tensor_ring_svd.tr_svd import (
    TR_SVD_CHANNEL_BEST_METHOD,
    TR_SVD_DATA_CONFIG,
    TR_SVD_WEIGHTS_LOW_LOSS_METHOD,
)
from src.data import SimulinkData
from src.methods import TensorRingSVDCompression
from src.metrics import val_NMSE_dB
from src.reconstructors import ExactTNCReconstructor, SimplePNETNCReconstructor
from src.types import Tensor


class TensorRingSVDPNEExperiment(BaseExperiment):
    name = "tr_svd_pne"
    description = "Test whether simple_pne can speed up TR-SVD reconstruction while keeping NMSE_dB at or below -30."

    TARGET_NMSE_DB = -30.0
    CANDIDATE_CONFIGS: dict[str, list[tuple[str, int]]] = {
        "channel": [
            ("tr_bond_0", 2),
        ],
        "weights": [
            ("tr_bond_0", 2),
        ],
    }

    @staticmethod
    def _data_config() -> dict[str, Any]:
        cfg = dict(TR_SVD_DATA_CONFIG)
        cfg["use_cache"] = True
        return cfg

    @staticmethod
    def _method_config(tensor_name: str) -> dict[str, Any]:
        if tensor_name == "channel":
            return dict(TR_SVD_CHANNEL_BEST_METHOD)
        if tensor_name == "weights":
            return dict(TR_SVD_WEIGHTS_LOW_LOSS_METHOD)
        raise ValueError(f"Unsupported tensor_name: {tensor_name}")

    @staticmethod
    def _benchmark(fn, warmup: int = 0, repeats: int = 1) -> float:
        for _ in range(warmup):
            fn()
        measurements: list[float] = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            measurements.append(perf_counter() - start)
        return float(median(measurements))

    def _benchmark_config(self) -> dict[str, int]:
        bench_cfg = self.get_config().get("benchmark", {})
        return {
            "warmup": int(bench_cfg.get("warmup", 3)),
            "repeats": int(bench_cfg.get("repeats", 21)),
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "data": self._data_config(),
            "method": {
                "svd_method": "truncated_svd",
                "channel": self._method_config("channel"),
                "weights": self._method_config("weights"),
            },
            "target_nmse_db": self.TARGET_NMSE_DB,
            "benchmark": {
                "warmup": 3,
                "repeats": 21,
            },
            "search": {
                "candidate_configs": {
                    key: [{"partition_key": partition_key, "projector_rank": rank} for partition_key, rank in value]
                    for key, value in self.CANDIDATE_CONFIGS.items()
                },
            },
            "reconstructor": {
                "name": "simple_pne",
                "svd_driver": "gesdd",
            },
        }

    def _fit_method(self, tensor_name: str) -> tuple[Tensor, TensorRingSVDCompression]:
        dataset = SimulinkData(tensor_name=tensor_name, **self._data_config())
        tensor = dataset.get("fit")
        method = TensorRingSVDCompression(
            **self._method_config(tensor_name),
            svd_method="truncated_svd",
            note="TR-SVD method with tensor-specific low-loss configuration",
        )
        method.fit(tensor, logcallback=None)
        return tensor, method

    def _evaluate_one(self, tensor_name: str) -> dict[str, Any]:
        tensor, method = self._fit_method(tensor_name)
        bench_cfg = self._benchmark_config()
        exact_reconstructor = ExactTNCReconstructor()
        exact_dense = exact_reconstructor.reconstruct(method).dense
        exact_nmse_db = float(val_NMSE_dB(tensor, Tensor(shape=exact_dense.shape, dense=exact_dense)))
        exact_time = self._benchmark(
            lambda: exact_reconstructor.reconstruct(method).dense,
            warmup=bench_cfg["warmup"],
            repeats=bench_cfg["repeats"],
        )

        network = method.get_tensor_network()
        trials: list[dict[str, Any]] = []
        feasible: list[dict[str, Any]] = []

        for partition_key, projector_rank in self.CANDIDATE_CONFIGS[tensor_name]:
            bond_dim = network.get_partition_dim(partition_key)
            reconstructor = SimplePNETNCReconstructor(
                partition_key=partition_key,
                projector_rank=projector_rank,
                svd_driver="gesdd",
            )
            pne_dense = reconstructor.reconstruct(method).dense
            pne_nmse_db = float(val_NMSE_dB(tensor, Tensor(shape=pne_dense.shape, dense=pne_dense)))
            projected_network = reconstructor.get_tensor_network(method)
            truncate_time = self._benchmark(
                lambda: reconstructor.get_tensor_network(method),
                warmup=bench_cfg["warmup"],
                repeats=bench_cfg["repeats"],
            )
            contract_time = self._benchmark(
                lambda: projected_network.contract().dense,
                warmup=bench_cfg["warmup"],
                repeats=bench_cfg["repeats"],
            )
            pne_time = self._benchmark(
                lambda: reconstructor.reconstruct(method).dense,
                warmup=bench_cfg["warmup"],
                repeats=bench_cfg["repeats"],
            )
            speedup = float(exact_time / pne_time) if pne_time > 0.0 else float("inf")
            item = {
                "partition_key": partition_key,
                "bond_dim": int(bond_dim),
                "projector_rank": int(projector_rank),
                "nmse_db": pne_nmse_db,
                "exact_time_sec": exact_time,
                "truncate_time_sec": truncate_time,
                "contract_time_sec": contract_time,
                "pne_time_sec": pne_time,
                "speedup": speedup,
                "meets_target": bool(pne_nmse_db <= self.TARGET_NMSE_DB),
            }
            trials.append(item)
            if item["meets_target"]:
                feasible.append(item)

        feasible.sort(key=lambda row: (-row["speedup"], row["nmse_db"], row["pne_time_sec"]))
        trials.sort(key=lambda row: (-row["meets_target"], -row["speedup"], row["nmse_db"]))
        best = feasible[0] if feasible else None

        return {
            "tensor_name": tensor_name,
            "shape": list(tensor.dense.shape),
            "method_mode_order": list(self._method_config(tensor_name)["mode_order"]),
            "method_tr_ranks": list(self._method_config(tensor_name)["tr_ranks"]),
            "method_params": int(method.get_num_params()),
            "exact_nmse_db": exact_nmse_db,
            "exact_time_sec": exact_time,
            "target_nmse_db": self.TARGET_NMSE_DB,
            "achieves_speedup_under_target": bool(best is not None and best["speedup"] > 1.0),
            "best_feasible": best,
            "num_feasible_trials": len(feasible),
            "trials": trials,
        }

    def run_once(self) -> dict[str, Any]:
        return {
            "channel": self._evaluate_one("channel"),
            "weights": self._evaluate_one("weights"),
        }

    def analyze_results(self, results: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for tensor_name in ("channel", "weights"):
            item = results[tensor_name]
            best = item.get("best_feasible")
            rows.append(
                [
                    tensor_name,
                    tuple(item["shape"]),
                    "yes" if item["achieves_speedup_under_target"] else "no",
                    best["partition_key"] if best else "-",
                    best["projector_rank"] if best else "-",
                    f"{best['nmse_db']:.4f}" if best else "-",
                    f"{best['exact_time_sec']:.6f}" if best else f"{item['exact_time_sec']:.6f}",
                    f"{best['pne_time_sec']:.6f}" if best else "-",
                    f"{best['speedup']:.4f}" if best else "-",
                ]
            )

        return {
            "summary": {
                "experiment": self.name,
                "target_nmse_db": self.TARGET_NMSE_DB,
                "num_tensors": 2,
            },
            "table": {
                "headers": [
                    "Tensor",
                    "Shape",
                    "TargetMet+Speedup",
                    "BestPartition",
                    "ProjectorRank",
                    "BestNMSE_dB",
                    "ExactSec",
                    "PNESec",
                    "Speedup",
                ],
                "rows": rows,
            },
        }
