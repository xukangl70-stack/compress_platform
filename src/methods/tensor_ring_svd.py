from typing import Any, Iterable, List, Sequence, Tuple

import numpy as np
from tensorly.tenalg.svd import svd_interface
from tensorly.tr_tensor import TRTensor, validate_tr_rank

from src.methods.base import BaseCompressMethod
from src.quantization import QuantizationRuntimeConfig, merge_quant_config, quantize_tensor
from src.tnc import TensorNetwork, TensorNetworkNode
from src.types import Array
from src.types import Tensor


TRCores = List[Array]


def normalize_mode_order(mode_order: Sequence[int], ndim: int) -> Tuple[int, ...]:
    order = tuple(int(i) for i in mode_order)
    if len(order) != ndim or sorted(order) != list(range(ndim)):
        raise ValueError(f"mode_order must be a permutation of 0..{ndim - 1}, got {mode_order}")
    return order


def inverse_mode_order(mode_order: Sequence[int]) -> Tuple[int, ...]:
    inverse = [0] * len(mode_order)
    for idx, value in enumerate(mode_order):
        inverse[int(value)] = idx
    return tuple(inverse)


def normalize_tr_ranks(tr_ranks: Sequence[int], ndim: int) -> List[int]:
    ranks = [int(v) for v in tr_ranks]
    if len(ranks) != ndim + 1:
        raise ValueError(f"tr_ranks must have length {ndim + 1}, got {len(ranks)}")
    if any(v <= 0 for v in ranks):
        raise ValueError(f"tr_ranks must be positive, got {tr_ranks}")
    if ranks[0] != ranks[-1]:
        raise ValueError(f"Tensor Ring requires tr_ranks[0] == tr_ranks[-1], got {tr_ranks}")
    return ranks


def tensor_ring_num_params(cores: Iterable[Array]) -> int:
    return int(sum(np.asarray(core).size for core in cores))


def tensor_ring_ranks(cores: Sequence[Array]) -> List[int]:
    if not cores:
        return []
    return [int(cores[0].shape[0])] + [int(core.shape[2]) for core in cores]


def tensor_ring_svd_no_flip(
    tensor: Array,
    tr_ranks: Sequence[int],
    start_mode: int = 0,
    svd_method: str = "truncated_svd",
) -> Tuple[TRCores, List[int]]:
    rank = validate_tr_rank(tuple(int(v) for v in tensor.shape), rank=list(int(v) for v in tr_ranks))
    n_dim = len(tensor.shape)
    unfolding = np.asarray(tensor)

    if start_mode:
        order = tuple(range(start_mode, n_dim)) + tuple(range(start_mode))
        unfolding = np.transpose(unfolding, order)
        rank = rank[start_mode:] + rank[:start_mode]

    tensor_size = unfolding.shape
    factors: TRCores = [None] * n_dim  # type: ignore[assignment]

    first = np.reshape(unfolding, (tensor_size[0], -1))
    n_row, n_column = first.shape
    if rank[0] * rank[1] > min(n_row, n_column):
        raise ValueError(
            f"rank[{start_mode}] * rank[{(start_mode + 1) % n_dim}] = {rank[0] * rank[1]} is larger than "
            f"first matricization dimension {n_row}x{n_column}."
        )

    U, S, V = svd_interface(first, n_eigenvecs=rank[0] * rank[1], method=svd_method, flip_sign=False)
    factor = np.reshape(U, (tensor_size[0], rank[0], rank[1]))
    factors[0] = np.transpose(factor, (1, 0, 2))

    unfolding = np.reshape(S, (-1, 1)) * V
    unfolding = np.reshape(unfolding, (rank[0], rank[1], -1))
    unfolding = np.transpose(unfolding, (1, 2, 0))

    for k in range(1, n_dim - 1):
        n_row = int(rank[k] * tensor_size[k])
        unfolding = np.reshape(unfolding, (n_row, -1))
        n_row, n_column = unfolding.shape
        current_rank = min(n_row, n_column, rank[k + 1])
        U, S, V = svd_interface(unfolding, n_eigenvecs=current_rank, method=svd_method, flip_sign=False)
        rank[k + 1] = current_rank
        factors[k] = np.reshape(U, (rank[k], tensor_size[k], rank[k + 1]))
        unfolding = np.reshape(S, (-1, 1)) * V

    prev_rank = unfolding.shape[0]
    factors[-1] = np.reshape(unfolding, (prev_rank, -1, rank[0]))

    if start_mode:
        factors = factors[-start_mode:] + factors[:-start_mode]

    tr_tensor = TRTensor(factors)
    return [np.asarray(core) for core in tr_tensor.factors], list(tr_tensor.rank)


class TensorRingSVDCompression(BaseCompressMethod):
    def __init__(self, **method_cfg: Any) -> None:
        super().__init__(**method_cfg)
        self.param_records: list[dict[str, Any]] = []
        self.storage_stats: dict[str, Any] = {}

    def fit(self, data: Tensor, logcallback) -> None:
        dense = np.asarray(data.dense)
        mode_order = normalize_mode_order(self.cfg["mode_order"], dense.ndim)
        permuted = np.transpose(dense, mode_order)
        tr_ranks = normalize_tr_ranks(self.cfg["tr_ranks"], permuted.ndim)
        start_mode = int(self.cfg.get("start_mode", 0))

        self.mode_order = mode_order
        self.inverse_order = inverse_mode_order(mode_order)
        self.original_shape = tuple(int(v) for v in dense.shape)
        self.permuted_shape = tuple(int(v) for v in permuted.shape)
        self.tr_ranks = tr_ranks
        self.start_mode = start_mode

        self.cores, self.ranks = tensor_ring_svd_no_flip(
            permuted,
            tr_ranks=tr_ranks,
            start_mode=start_mode,
            svd_method=str(self.cfg.get("svd_method", "truncated_svd")),
        )
        self.cores_float = [np.asarray(core) for core in self.cores]
        self._build_param_storage()
        self.fitted = True

        if logcallback is not None:
            logcallback.addlog(
                {
                    "method": "tensor_ring_svd",
                    "mode_order": list(self.mode_order),
                    "start_mode": start_mode,
                    "tr_ranks": list(self.ranks),
                    "params": tensor_ring_num_params(self.cores),
                    "note": self.cfg.get("note"),
                    "param_quant_enabled": bool(self.storage_stats.get("param_quant_enabled", False)),
                }
            )

    def get_cores(self):
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing cores.")
        return [np.array(core, copy=True) for core in self.cores]

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{mode}" for mode in range(len(self.original_shape)))
        nodes: list[TensorNetworkNode] = []
        num_cores = len(self.cores)

        for pos, core in enumerate(self.cores):
            out_idx = output_indices[self.mode_order[pos]]
            left_bond = f"tr_bond_{(pos - 1) % num_cores}"
            right_bond = f"tr_bond_{pos}"
            nodes.append(
                TensorNetworkNode(
                    name=f"tr_svd_core_{pos}",
                    tensor=np.asarray(core),
                    indices=(left_bond, out_idx, right_bond),
                )
            )

        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    def get_num_params(self) -> int:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_num_params.")
        return tensor_ring_num_params(self.cores)

    def get_storage_stats(self) -> dict[str, Any]:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_storage_stats.")
        return dict(self.storage_stats)

    def get_param_records(self) -> list[dict[str, Any]]:
        if not self.fitted:
            raise ValueError("Model must be fitted before get_param_records.")
        return list(self.param_records)

    @staticmethod
    def _meta_scale_count(meta: dict[str, Any]) -> int:
        count = 0
        for key in ("scale_real", "scale_imag"):
            value = meta.get(key)
            if value is None:
                continue
            count += int(np.asarray(value).size)
        return count

    def _build_param_storage(self) -> None:
        runtime_base = QuantizationRuntimeConfig(**self.quant_cfg) if self.quant_cfg else QuantizationRuntimeConfig()
        runtime_payload = merge_quant_config(runtime_base.to_dict(), self.cfg.get("quant"))
        runtime = QuantizationRuntimeConfig(**runtime_payload)

        param_quant_enabled = bool(runtime.enabled and runtime.param_quant and runtime.mode == "full_process_quant")
        self.param_records = []
        used_cores: list[np.ndarray] = []

        float_bits = 0
        quant_bits = 0
        scale_count = 0
        sat_values: list[float] = []

        granularity = str(runtime.param_granularity or runtime.granularity)
        spec = runtime.build_spec(granularity=granularity)
        for idx, core in enumerate(self.cores_float):
            core_np = np.asarray(core)
            float_bits += int(core_np.size * core_np.dtype.itemsize * 8)

            record: dict[str, Any] = {
                "name": f"core_{idx}",
                "kind": "core",
                "float_tensor": np.array(core_np, copy=True),
            }

            if param_quant_enabled:
                q = quantize_tensor(core_np, spec)
                q_tensor = np.asarray(q.quantized)
                dq_tensor = np.asarray(q.dequantized)
                used_cores.append(np.array(dq_tensor, copy=True))

                bits_per_elem = int(runtime.bitwidth) * (2 if np.iscomplexobj(core_np) else 1)
                quant_bits += int(core_np.size * bits_per_elem)
                scale_count += self._meta_scale_count(q.meta)
                sat = q.meta.get("quant_saturation_ratio")
                if sat is not None:
                    sat_values.append(float(sat))

                record.update(
                    {
                        "quantized_tensor": np.array(q_tensor, copy=True),
                        "dequantized_tensor": np.array(dq_tensor, copy=True),
                        "quant_meta": dict(q.meta),
                    }
                )
            else:
                used_cores.append(np.array(core_np, copy=True))
                record.update(
                    {
                        "quantized_tensor": None,
                        "dequantized_tensor": np.array(core_np, copy=True),
                        "quant_meta": None,
                    }
                )

            self.param_records.append(record)

        self.cores = used_cores
        effective_bits = int(quant_bits + scale_count * 32) if param_quant_enabled else int(float_bits)
        self.storage_stats = {
            "param_quant_enabled": param_quant_enabled,
            "param_quant_granularity": granularity,
            "float_param_count": int(sum(core.size for core in self.cores_float)),
            "float_param_bits": int(float_bits),
            "param_bits": int(quant_bits if param_quant_enabled else float_bits),
            "effective_storage_bits": int(effective_bits),
            "param_quant_saturation_ratio": float(np.mean(sat_values)) if sat_values else 0.0,
        }
