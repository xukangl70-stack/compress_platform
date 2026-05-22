from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import opt_einsum as oe
from tensorly.tenalg.svd import svd_interface

from src.data.base import BaseData
from src.types import Array

try:
    import h5py
except ModuleNotFoundError as exc:  # pragma: no cover - exercised at runtime
    h5py = None
    _H5PY_IMPORT_ERROR = exc
else:
    _H5PY_IMPORT_ERROR = None


SUPPORTED_TENSORS = {"channel", "weights"}


@dataclass(frozen=True)
class SimulinkShape:
    num_users: int
    num_tx: int
    num_rx: int
    num_subc: int
    num_time: int
    subc_per_rbg: int
    num_sum: int
    num_streams: int
    alpha: float

    @property
    def num_rbgs(self) -> int:
        return self.num_subc // self.subc_per_rbg

    @property
    def subc_offset(self) -> int:
        return (self.subc_per_rbg - self.num_sum) // 2

    def validate(self) -> None:
        if self.num_subc % self.subc_per_rbg != 0:
            raise ValueError("num_subc must be divisible by subc_per_rbg.")
        if self.num_sum <= 0 or self.num_sum > self.subc_per_rbg:
            raise ValueError("num_sum must be in (0, subc_per_rbg].")
        if self.subc_offset * 2 + self.num_sum != self.subc_per_rbg:
            raise ValueError("Centered subcarrier selection requires an even margin.")


class SimulinkData(BaseData):
    """Load channel data and build standardized channel/weights tensors."""

    def __init__(self, **data_cfg: Any) -> None:
        self.shape_cfg = self._read_shape_cfg(data_cfg)
        self.shape_cfg.validate()
        super().__init__(**data_cfg)
        if self.tensor_name == "channel":
            self.last_stats["ezf_mac_count"] = estimate_ezf_mac_count(self.shape_cfg)

    def _make_data(self) -> Array:
        tensor_name = str(self.cfg["tensor_name"])
        if tensor_name not in SUPPORTED_TENSORS:
            raise ValueError(f"Unsupported tensor_name: {tensor_name}")

        cache_path = Path(self.cfg["cache_path"])
        if bool(self.cfg["use_cache"]):
            return load_cached_tensor(cache_path, tensor_name)

        channel, weights = self._preprocess_raw_data(Path(self.cfg["path"]), self.shape_cfg)
        save_cache(cache_path, channel=channel, weights=weights)
        return channel if tensor_name == "channel" else weights

    @staticmethod
    def _read_shape_cfg(cfg: dict[str, Any]) -> SimulinkShape:
        return SimulinkShape(
            num_users=int(cfg["num_users"]),
            num_tx=int(cfg["num_tx"]),
            num_rx=int(cfg["num_rx"]),
            num_subc=int(cfg["num_subc"]),
            num_time=int(cfg["num_time"]),
            subc_per_rbg=int(cfg["subc_per_rbg"]),
            num_sum=int(cfg["num_sum"]),
            num_streams=int(cfg["num_streams"]),
            alpha=float(cfg["alpha"]),
        )

    def _preprocess_raw_data(self, path: Path, shape: SimulinkShape) -> tuple[np.ndarray, np.ndarray]:
        if not path.exists():
            raise FileNotFoundError(f"Raw MATLAB data file not found: {path}")
        if h5py is None:
            raise ModuleNotFoundError(
                "SimulinkData requires h5py to read MATLAB v7.3 files."
            ) from _H5PY_IMPORT_ERROR

        channel = np.zeros(
            (shape.num_time, shape.num_rbgs, shape.num_users, shape.num_rx, shape.num_tx),
            dtype=np.complex128,
        )
        weights = np.zeros(
            (shape.num_time, shape.num_rbgs, shape.num_users, shape.num_streams, shape.num_tx),
            dtype=np.complex128,
        )

        with h5py.File(path, "r") as handle:
            user_datasets = load_user_datasets(handle, shape)

            for time_idx in range(shape.num_time):
                for rbg_idx in range(shape.num_rbgs):
                    subc_slice = rbg_subcarrier_slice(rbg_idx, shape)
                    su_precoders = []

                    for user_idx, user_dataset in enumerate(user_datasets):
                        raw_chunk = read_raw_chunk(user_dataset, time_idx, subc_slice)
                        h_bar = raw_chunk.mean(axis=2)
                        channel[time_idx, rbg_idx, user_idx] = h_bar
                        su_precoders.append(compute_su_precoder(raw_chunk, h_bar, shape.num_streams))

                    weights[time_idx, rbg_idx] = compute_mu_precoder(su_precoders, shape)

        return channel, weights


def load_cached_tensor(cache_path: Path, tensor_name: str) -> Array:
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached data file not found: {cache_path}")
    with np.load(cache_path) as cached:
        if tensor_name not in cached:
            raise KeyError(f"Cached data file does not contain tensor: {tensor_name}")
        return np.array(cached[tensor_name], copy=True)


def save_cache(cache_path: Path, *, channel: np.ndarray, weights: np.ndarray) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, channel=channel, weights=weights)


def load_user_datasets(handle: Any, shape: SimulinkShape) -> list[Any]:
    ref_dataset = handle["H_Cell0_DL"]
    if ref_dataset.shape[0] != shape.num_users:
        raise ValueError(f"Expected {shape.num_users} users, found {ref_dataset.shape[0]}.")

    user_datasets = [handle[ref_dataset[user_idx, 0]] for user_idx in range(shape.num_users)]
    expected_shape = (shape.num_time, shape.num_subc, shape.num_tx, shape.num_rx)
    for user_dataset in user_datasets:
        if user_dataset.shape != expected_shape:
            raise ValueError(f"Unexpected raw user tensor shape {user_dataset.shape}, expected {expected_shape}.")
    return user_datasets


def rbg_subcarrier_slice(rbg_idx: int, shape: SimulinkShape) -> slice:
    start = rbg_idx * shape.subc_per_rbg + shape.subc_offset
    return slice(start, start + shape.num_sum)


def to_complex(array: np.ndarray) -> np.ndarray:
    dtype_fields = getattr(array.dtype, "fields", None)
    if dtype_fields and "real" in dtype_fields and "imag" in dtype_fields:
        return array["real"] + 1j * array["imag"]
    return np.asarray(array, dtype=np.complex128)


def read_raw_chunk(user_dataset: Any, time_idx: int, subc_slice: slice) -> np.ndarray:
    raw = to_complex(np.asarray(user_dataset[time_idx, subc_slice, :, :]))
    return np.transpose(raw, (2, 1, 0))


def compute_su_precoder(raw_chunk: np.ndarray, h_bar: np.ndarray, num_streams: int) -> np.ndarray:
    covariance = np.einsum("abc,dbc->ad", raw_chunk, raw_chunk.conj(), optimize=True)
    _, _, vh = np.linalg.svd(covariance, full_matrices=True)
    w_su = h_bar.conj().T @ vh.conj().T
    w_i = w_su[:, :num_streams]
    norms = np.linalg.norm(w_i, axis=0, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return w_i / norms


def compute_mu_precoder(su_precoders: list[np.ndarray], shape: SimulinkShape) -> np.ndarray:
    w_concat = np.concatenate(su_precoders, axis=1)
    h_tilde = w_concat.conj().T
    regularized_gram = h_tilde @ h_tilde.conj().T
    regularized_gram += shape.alpha * np.eye(h_tilde.shape[0], dtype=np.complex128)
    w_mu = (h_tilde.conj().T @ np.linalg.inv(regularized_gram)).T
    return w_mu.reshape(shape.num_users, shape.num_streams, shape.num_tx)


class EZFMacCounter:
    def __init__(self) -> None:
        self.count = 0

    def counted_einsum(self, expr: str, *operands, optimize=True):
        shapes = [np.asarray(operand).shape for operand in operands]
        _, path_info = oe.contract_path(expr, *shapes, shapes=True, optimize=True)
        self.count += (int(path_info.opt_cost) + 1) // 2
        return np.einsum(expr, *operands, optimize=optimize)

    def counted_matmul(self, left, right):
        left_shape = np.asarray(left).shape
        right_shape = np.asarray(right).shape
        if left_shape[1] != right_shape[0]:
            raise ValueError(f"Incompatible matrix multiply shapes: {left_shape} and {right_shape}")
        self.count += int(left_shape[0] * left_shape[1] * right_shape[1])
        return left @ right

    def counted_inverse(self, matrix, *, compute: bool = True):
        matrix = np.asarray(matrix)
        self.count += int(matrix.shape[0] ** 3)
        if not compute:
            return np.empty_like(matrix)
        return np.linalg.inv(matrix)

    def counted_svd_interface(self, matrix, *, n_eigenvecs: int | None = None, **kwargs):
        matrix = np.asarray(matrix)
        rank = int(n_eigenvecs) if n_eigenvecs is not None else min(matrix.shape)
        self.count += int(matrix.shape[0] * matrix.shape[1] * rank)
        return svd_interface(matrix, n_eigenvecs=n_eigenvecs, **kwargs)


def counted_su_precoder(
    raw_chunk: np.ndarray,
    h_bar: np.ndarray,
    num_streams: int,
    counter: EZFMacCounter,
) -> np.ndarray:
    covariance = counter.counted_einsum("abc,dbc->ad", raw_chunk, raw_chunk.conj())
    _, _, vh = counter.counted_svd_interface(
        covariance,
        n_eigenvecs=min(covariance.shape),
        method="truncated_svd",
        flip_sign=False,
    )
    w_su = counter.counted_matmul(h_bar.conj().T, vh.conj().T)
    w_i = w_su[:, :num_streams]
    norms = np.linalg.norm(w_i, axis=0, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return w_i / norms


def counted_mu_precoder(
    su_precoders: list[np.ndarray],
    shape: SimulinkShape,
    counter: EZFMacCounter,
    *,
    compute_inverse: bool = True,
) -> np.ndarray:
    w_concat = np.concatenate(su_precoders, axis=1)
    h_tilde = w_concat.conj().T
    regularized_gram = counter.counted_matmul(h_tilde, h_tilde.conj().T)
    regularized_gram += shape.alpha * np.eye(h_tilde.shape[0], dtype=np.complex128)
    inverse = counter.counted_inverse(regularized_gram, compute=compute_inverse)
    w_mu = counter.counted_matmul(h_tilde.conj().T, inverse).T
    return w_mu.reshape(shape.num_users, shape.num_streams, shape.num_tx)


def estimate_ezf_mac_count(shape: SimulinkShape) -> int:
    counter = EZFMacCounter()
    raw_chunk = np.ones((shape.num_rx, shape.num_tx, shape.num_sum), dtype=np.complex128)
    h_bar = np.ones((shape.num_rx, shape.num_tx), dtype=np.complex128)

    for _ in range(shape.num_time * shape.num_rbgs):
        su_precoders = [
            counted_su_precoder(raw_chunk, h_bar, shape.num_streams, counter)
            for _ in range(shape.num_users)
        ]
        counted_mu_precoder(su_precoders, shape, counter, compute_inverse=False)

    return int(counter.count)
