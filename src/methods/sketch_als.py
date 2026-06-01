from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.methods.base import BaseMethod
from src.methods.ops import MacCounter
from src.methods.sketch_utils import normalize_name, normalize_sketch_size
from src.methods.sketch_fctn import fctn_decompose, estimate_fctn_macs, rank_matrix
from src.methods.sketch_tr import estimate_tr_macs, tr_decompose
from src.types import Array, Tensor, TensorNetwork, TensorNetworkNode


def normalize_mode_order(mode_order: Sequence[int], ndim: int) -> tuple[int, ...]:
    order = tuple(int(i) for i in mode_order)
    if len(order) != ndim or sorted(order) != list(range(ndim)):
        raise ValueError(f"mode_order must be a permutation of 0..{ndim - 1}, got {mode_order}")
    return order


def normalize_framework(framework: str) -> str:
    key = normalize_name(framework)
    if key in {"tr", "tensorring", "tensor_ring"}:
        return "tr"
    if key in {"fctn", "fullyconnectedtensornetwork"}:
        return "fctn"
    raise ValueError(f"Unknown tensor sketch framework {framework!r}")


def normalize_method(method: str) -> str:
    key = normalize_name(method)
    if key == "exact":
        return "exact"
    if key in {"leverage", "leveragesampling", "sampled"}:
        return "leverage"
    if key == "ksrft":
        return "ksrft"
    if key in {"tensorsketch", "ts"}:
        return "tensorsketch"
    raise ValueError(f"Unknown tensor sketch method {method!r}")


def normalize_tr_als_ranks(ranks: Sequence[int], ndim: int) -> list[int]:
    values = [int(v) for v in ranks]
    if len(values) != ndim:
        raise ValueError(f"TR ALS ranks must have one entry per mode, got {len(values)} for ndim={ndim}")
    if any(v <= 0 for v in values):
        raise ValueError(f"TR ALS ranks must be positive, got {ranks}")
    return values


def normalize_explicit_sketch_size(sketch_size):
    if sketch_size is None or normalize_name(sketch_size) == "auto":
        raise ValueError(
            "TensorSketchALS requires an explicit method.sketch_size. "
            "The old auto heuristic is disabled because it can choose full-row sketches for high ranks."
        )
    return sketch_size


def _tr_cols_per_update(ranks: Sequence[int]) -> list[int]:
    ranks = [int(rank) for rank in ranks]
    return [int(ranks[k - 1] * ranks[k]) for k in range(len(ranks))]


def _fctn_cols_per_update(ranks, ndim: int) -> list[int]:
    R = rank_matrix(ranks, ndim)
    return [int(np.prod([R[k, j] for j in range(ndim) if j != k])) for k in range(ndim)]


def validate_sketch_rows(method: str, sketch_size, shape: Sequence[int], cols_per_update: Sequence[int]) -> list[int]:
    sketch_dims = normalize_sketch_size(sketch_size, list(shape), cols_per_update)
    if method == "exact":
        return [int(v) for v in sketch_dims]

    too_small = [
        (mode, int(sketch_dims[mode]), int(cols))
        for mode, cols in enumerate(cols_per_update)
        if int(sketch_dims[mode]) < int(cols)
    ]
    if too_small:
        detail = ", ".join(f"mode {mode}: sketch_size={rows} < cols={cols}" for mode, rows, cols in too_small)
        raise ValueError(
            "TensorSketchALS sketch_size is too small for the chosen ranks. "
            f"Sketch least-squares should be overdetermined; {detail}. "
            "Increase method.sketch_size or lower method.ranks."
        )
    return [int(v) for v in sketch_dims]


class TensorSketchALSOps(MacCounter):
    def decompose_tr(
        self,
        tensor: Array,
        ranks: Sequence[int],
        method: str,
        *,
        sketch_size=None,
        init="random",
        maxiters: int = 50,
        tol: float = 1e-3,
        conv_crit: str = "relative_error",
        alpha: float = 0.0,
        rrf_options: dict | None = None,
        random_state=None,
    ):
        run = tr_decompose(
            tensor,
            ranks,
            method,
            sketch_size=sketch_size,
            init=init,
            maxiters=maxiters,
            tol=tol,
            conv_crit=conv_crit,
            alpha=alpha,
            rrf_options=rrf_options,
            random_state=random_state,
        )
        self.add(int(run.macs.get("estimated_lstsq_macs", 0)))
        return run

    def decompose_fctn(
        self,
        tensor: Array,
        ranks,
        method: str,
        *,
        sketch_size=None,
        init="random",
        maxiters: int = 50,
        tol: float = 1e-3,
        conv_crit: str = "relative_error",
        alpha: float = 0.0,
        rrf_options: dict | None = None,
        random_state=None,
    ):
        run = fctn_decompose(
            tensor,
            ranks,
            method,
            sketch_size=sketch_size,
            init=init,
            maxiters=maxiters,
            tol=tol,
            conv_crit=conv_crit,
            alpha=alpha,
            rrf_options=rrf_options,
            random_state=random_state,
        )
        self.add(int(run.macs.get("estimated_lstsq_macs", 0)))
        return run

    def estimate_macs(self, shape, framework: str, ranks, method: str, sketch_size=None, maxiters: int = 1):
        if framework == "tr":
            return estimate_tr_macs(shape, ranks, method, sketch_size, maxiters)
        if framework == "fctn":
            return estimate_fctn_macs(shape, ranks, method, sketch_size, maxiters)
        raise ValueError(f"Unsupported framework {framework!r}")


class TensorSketchALSCompression(BaseMethod):
    ops_cls = TensorSketchALSOps

    def _fit(self, data: Tensor) -> None:
        dense = np.asarray(data.dense)
        mode_order = normalize_mode_order(self.cfg.get("mode_order", tuple(range(dense.ndim))), dense.ndim)
        permuted = np.transpose(dense, mode_order)

        framework = normalize_framework(str(self.cfg.get("framework", "tr")))
        method = normalize_method(str(self.cfg.get("sketch_method", "tensorsketch")))
        maxiters = int(self.cfg.get("maxiters", 50))
        tol = float(self.cfg.get("tol", 1e-3))
        conv_crit = str(self.cfg.get("conv_crit", "relative_error"))
        alpha = float(self.cfg.get("alpha", 0.0))
        sketch_size = normalize_explicit_sketch_size(self.cfg.get("sketch_size", None))
        init = self.cfg.get("init", "random")
        random_state = self.cfg.get("random_state", None)
        rrf_options = self.cfg.get("rrf_options", None)

        self.mode_order = mode_order
        self.original_shape = tuple(int(v) for v in dense.shape)
        self.framework = framework
        self.method = method

        if framework == "tr":
            ranks = normalize_tr_als_ranks(self.cfg["ranks"], permuted.ndim)
            sketch_dims = validate_sketch_rows(method, sketch_size, permuted.shape, _tr_cols_per_update(ranks))
            run = self.ops.decompose_tr(
                permuted,
                ranks,
                method,
                sketch_size=sketch_dims,
                init=init,
                maxiters=maxiters,
                tol=tol,
                conv_crit=conv_crit,
                alpha=alpha,
                rrf_options=rrf_options,
                random_state=random_state,
            )
        else:
            ranks = rank_matrix(self.cfg["ranks"], permuted.ndim)
            sketch_dims = validate_sketch_rows(method, sketch_size, permuted.shape, _fctn_cols_per_update(ranks, permuted.ndim))
            run = self.ops.decompose_fctn(
                permuted,
                ranks,
                method,
                sketch_size=sketch_dims,
                init=init,
                maxiters=maxiters,
                tol=tol,
                conv_crit=conv_crit,
                alpha=alpha,
                rrf_options=rrf_options,
                random_state=random_state,
            )

        self.cores = [np.asarray(core) for core in run.cores]
        self.ranks = np.asarray(ranks, dtype=np.int64)
        self.errors = list(run.errors)
        self.run_macs = dict(run.macs)
        actual_lstsq_macs = int(run.macs.get("estimated_lstsq_macs", 0))
        estimated_total_macs = int(run.macs.get("estimated_total_macs", actual_lstsq_macs))
        per_sweep_lstsq = float(
            self.ops.estimate_macs(
                tuple(int(v) for v in permuted.shape),
                framework,
                ranks,
                method,
                sketch_dims,
                maxiters=1,
            ).get("method_lstsq_macs_per_sweep", 0.0)
        )
        iterations = (
            max(1, int(round(actual_lstsq_macs / per_sweep_lstsq)))
            if per_sweep_lstsq > 0 and actual_lstsq_macs > 0
            else int(maxiters)
        )
        iterations = max(0, iterations)

        exact_baseline = self.ops.estimate_macs(
            tuple(int(v) for v in permuted.shape),
            framework,
            ranks,
            method,
            sketch_dims,
            maxiters=maxiters,
        )
        build_macs = int(run.macs.get("estimated_subchain_build_macs", run.macs.get("estimated_design_build_macs", 0)))
        leverage_macs = int(run.macs.get("estimated_leverage_score_macs", 0))
        fft_macs = int(run.macs.get("estimated_fft_macs", 0))
        rhs_macs = int(run.macs.get("estimated_rhs_macs", 0))
        denom = max(1, iterations)
        exact_total = int(round(float(exact_baseline.get("exact_total_macs_per_sweep", 0.0)) * iterations))

        self.last_stats.update(
            {
                "tensor_sketch_framework": framework,
                "tensor_sketch_method": method,
                "tensor_sketch_size": sketch_dims,
                "tensor_sketch_iterations": iterations,
                "decomposition_mac_count": estimated_total_macs,
                "tensor_sketch_init_mac_count": int(run.macs.get("estimated_init_macs", 0)),
                "tensor_sketch_lstsq_mac_count": actual_lstsq_macs,
                "tensor_sketch_build_mac_count": build_macs,
                "tensor_sketch_leverage_score_mac_count": leverage_macs,
                "tensor_sketch_fft_mac_count": fft_macs,
                "tensor_sketch_rhs_mac_count": rhs_macs,
                "tensor_sketch_lstsq_macs_per_sweep": float(actual_lstsq_macs / denom),
                "tensor_sketch_build_macs_per_sweep": float(build_macs / denom),
                "tensor_sketch_leverage_score_macs_per_sweep": float(leverage_macs / denom),
                "tensor_sketch_fft_macs_per_sweep": float(fft_macs / denom),
                "tensor_sketch_rhs_macs_per_sweep": float(rhs_macs / denom),
                "tensor_sketch_total_macs_per_sweep": float(estimated_total_macs / denom),
                "tensor_sketch_exact_total_mac_count": exact_total,
                "tensor_sketch_speedup_vs_exact": float(exact_total / estimated_total_macs) if estimated_total_macs else float("inf"),
            }
        )
        if self.errors:
            self.last_stats["tensor_sketch_error"] = float(self.errors[-1])

    def get_factors(self) -> dict[str, Any]:
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing factors.")
        return {
            "cores": [np.array(core, copy=True) for core in self.cores],
        }

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")
        if self.framework == "tr":
            return self._tr_tensor_network()
        if self.framework == "fctn":
            return self._fctn_tensor_network()
        raise ValueError(f"Unsupported framework {self.framework!r}")

    def _tr_tensor_network(self) -> TensorNetwork:
        output_indices = tuple(f"out_{mode}" for mode in range(len(self.original_shape)))
        nodes: list[TensorNetworkNode] = []
        num_cores = len(self.cores)
        for pos, core in enumerate(self.cores):
            out_idx = output_indices[self.mode_order[pos]]
            nodes.append(
                TensorNetworkNode(
                    name=f"sketch_tr_core_{pos}",
                    tensor=np.asarray(core),
                    indices=(f"sketch_tr_bond_{(pos - 1) % num_cores}", out_idx, f"sketch_tr_bond_{pos}"),
                )
            )
        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    def _fctn_tensor_network(self) -> TensorNetwork:
        output_indices = tuple(f"out_{mode}" for mode in range(len(self.original_shape)))
        nodes: list[TensorNetworkNode] = []
        num_cores = len(self.cores)
        for pos, core in enumerate(self.cores):
            indices = []
            for other in range(num_cores):
                if other == pos:
                    indices.append(output_indices[self.mode_order[pos]])
                else:
                    left, right = sorted((pos, other))
                    indices.append(f"sketch_fctn_bond_{left}_{right}")
            nodes.append(
                TensorNetworkNode(
                    name=f"sketch_fctn_core_{pos}",
                    tensor=np.asarray(core),
                    indices=tuple(indices),
                )
            )
        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)
