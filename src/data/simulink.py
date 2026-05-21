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


class SimulinkData(BaseData):
    """Load the raw MATLAB channel dump and preprocess tensors on the fly.

    Standardized output shapes:
    - channel: (time, rbg, user, rx, tx)
    - weights: (time, rbg, user, stream, tx)
    """

    def __init__(self, **data_cfg: Any) -> None:
        super().__init__(**data_cfg)
        self.last_stats.update(self._build_stats())

    def _build_stats(self) -> dict[str, int]:
        if self.tensor_name != "channel":
            return {}
        return {
            "ezf_mac_count": estimate_ezf_mac_count(
                num_time=int(self._require_cfg("num_time")),
                num_rbgs=int(self._require_cfg("num_subc")) // int(self._require_cfg("subc_per_rbg")),
                num_users=int(self._require_cfg("num_users")),
                num_rx=int(self._require_cfg("num_rx")),
                num_tx=int(self._require_cfg("num_tx")),
                num_sum=int(self._require_cfg("num_sum")),
                num_streams=int(self._require_cfg("num_streams")),
            )
        }

    def _make_data(self) -> Array:
        tensor_name = str(self.cfg["tensor_name"])
        if tensor_name not in {"channel", "weights"}:
            raise ValueError(f"Unsupported tensor_name: {tensor_name}")

        use_cache = bool(self._require_cfg("use_cache"))
        cache_path = Path(self._require_cfg("cache_path"))
        if use_cache:
            return self._load_from_cache(cache_path=cache_path, tensor_name=tensor_name)

        path = Path(self.cfg["path"])
        if not path.exists():
            raise FileNotFoundError(f"Raw MATLAB data file not found: {path}")

        if h5py is None:
            raise ModuleNotFoundError(
                "SimulinkData requires h5py to read MATLAB v7.3 files."
            ) from _H5PY_IMPORT_ERROR

        num_users = int(self._require_cfg("num_users"))
        num_rx = int(self._require_cfg("num_rx"))
        num_tx = int(self._require_cfg("num_tx"))
        num_subc = int(self._require_cfg("num_subc"))
        num_time = int(self._require_cfg("num_time"))
        subc_per_rbg = int(self._require_cfg("subc_per_rbg"))
        num_sum = int(self._require_cfg("num_sum"))
        num_streams = int(self._require_cfg("num_streams"))
        alpha = float(self._require_cfg("alpha"))

        if num_subc % subc_per_rbg != 0:
            raise ValueError("num_subc must be divisible by subc_per_rbg.")
        if num_sum <= 0 or num_sum > subc_per_rbg:
            raise ValueError("num_sum must be in (0, subc_per_rbg].")

        num_rbgs = num_subc // subc_per_rbg
        subc_offset = (subc_per_rbg - num_sum) // 2
        if subc_offset * 2 + num_sum != subc_per_rbg:
            raise ValueError("Centered subcarrier selection requires an even margin.")

        channel, weights = self._preprocess_raw_data(
            path=path,
            num_users=num_users,
            num_rx=num_rx,
            num_tx=num_tx,
            num_subc=num_subc,
            num_time=num_time,
            subc_per_rbg=subc_per_rbg,
            num_sum=num_sum,
            num_streams=num_streams,
            alpha=alpha,
            num_rbgs=num_rbgs,
            subc_offset=subc_offset,
        )
        self._save_cache(cache_path=cache_path, channel=channel, weights=weights)

        if tensor_name == "channel":
            return channel
        return weights

    def _require_cfg(self, key: str) -> Any:
        if key not in self.cfg:
            raise KeyError(f"Missing required data config: {key}")
        return self.cfg[key]

    @staticmethod
    def _load_from_cache(cache_path: Path, tensor_name: str) -> Array:
        if not cache_path.exists():
            raise FileNotFoundError(f"Cached data file not found: {cache_path}")
        with np.load(cache_path) as cached:
            if tensor_name not in cached:
                raise KeyError(f"Cached data file does not contain tensor: {tensor_name}")
            return np.array(cached[tensor_name], copy=True)

    @staticmethod
    def _save_cache(cache_path: Path, channel: np.ndarray, weights: np.ndarray) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, channel=channel, weights=weights)

    def _preprocess_raw_data(
        self,
        path: Path,
        num_users: int,
        num_rx: int,
        num_tx: int,
        num_subc: int,
        num_time: int,
        subc_per_rbg: int,
        num_sum: int,
        num_streams: int,
        alpha: float,
        num_rbgs: int,
        subc_offset: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        channel = np.zeros((num_time, num_rbgs, num_users, num_rx, num_tx), dtype=np.complex128)
        weights = np.zeros((num_time, num_rbgs, num_users, num_streams, num_tx), dtype=np.complex128)

        with h5py.File(path, "r") as handle:
            ref_dataset = handle["H_Cell0_DL"]
            if ref_dataset.shape[0] != num_users:
                raise ValueError(f"Expected {num_users} users, found {ref_dataset.shape[0]}.")

            user_datasets = [handle[ref_dataset[user_idx, 0]] for user_idx in range(num_users)]
            for user_dataset in user_datasets:
                expected_shape = (num_time, num_subc, num_tx, num_rx)
                if user_dataset.shape != expected_shape:
                    raise ValueError(
                        f"Unexpected raw user tensor shape {user_dataset.shape}, expected {expected_shape}."
                    )

            for time_idx in range(num_time):
                for rbg_idx in range(num_rbgs):
                    start = rbg_idx * subc_per_rbg + subc_offset
                    stop = start + num_sum
                    subc_slice = slice(start, stop)
                    all_users_wi: list[np.ndarray] = []

                    for user_idx, user_dataset in enumerate(user_datasets):
                        raw_chunk = self._read_raw_chunk(
                            user_dataset=user_dataset,
                            time_idx=time_idx,
                            subc_slice=subc_slice,
                        )
                        h_bar = raw_chunk.mean(axis=2)
                        channel[time_idx, rbg_idx, user_idx] = h_bar
                        all_users_wi.append(
                            self._compute_su_precoder(
                                raw_chunk=raw_chunk,
                                h_bar=h_bar,
                                num_streams=num_streams,
                            )
                        )

                    weights[time_idx, rbg_idx] = self._compute_mu_precoder(
                        all_users_wi=all_users_wi,
                        alpha=alpha,
                        num_users=num_users,
                        num_streams=num_streams,
                        num_tx=num_tx,
                    )

        return channel, weights

    @staticmethod
    def _to_complex(array: np.ndarray) -> np.ndarray:
        dtype_fields = getattr(array.dtype, "fields", None)
        if dtype_fields and "real" in dtype_fields and "imag" in dtype_fields:
            return array["real"] + 1j * array["imag"]
        return np.asarray(array, dtype=np.complex128)

    def _read_raw_chunk(
        self,
        user_dataset: Any,
        time_idx: int,
        subc_slice: slice,
    ) -> np.ndarray:
        chunk = self._to_complex(np.asarray(user_dataset[time_idx, subc_slice, :, :]))
        return np.transpose(chunk, (2, 1, 0))

    @staticmethod
    def _compute_su_precoder(
        raw_chunk: np.ndarray,
        h_bar: np.ndarray,
        num_streams: int,
    ) -> np.ndarray:
        covariance = np.einsum("abc,dbc->ad", raw_chunk, raw_chunk.conj(), optimize=True)
        _, _, vh = np.linalg.svd(covariance, full_matrices=True)
        v_small = vh.conj().T
        w_su = h_bar.conj().T @ v_small
        w_i = w_su[:, :num_streams]
        norms = np.linalg.norm(w_i, axis=0, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return w_i / norms

    @staticmethod
    def _compute_mu_precoder(
        all_users_wi: list[np.ndarray],
        alpha: float,
        num_users: int,
        num_streams: int,
        num_tx: int,
    ) -> np.ndarray:
        w_concat = np.concatenate(all_users_wi, axis=1)
        h_tilde = w_concat.conj().T
        regularized_gram = h_tilde @ h_tilde.conj().T + alpha * np.eye(h_tilde.shape[0], dtype=np.complex128)
        w_mu = (h_tilde.conj().T @ np.linalg.inv(regularized_gram)).T
        return w_mu.reshape(num_users, num_streams, num_tx)


class EZFMacCounter:
    def __init__(self) -> None:
        self.count = 0

    def add_einsum(self, expr: str, shapes) -> None:
        _, path_info = oe.contract_path(expr, *shapes, shapes=True, optimize=True)
        self.count += (int(path_info.opt_cost) + 1) // 2

    def counted_einsum(self, expr: str, *operands, optimize=True):
        shapes = [np.asarray(operand).shape for operand in operands]
        self.add_einsum(expr, shapes)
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

    def counted_svd_interface(
        self,
        matrix,
        *,
        n_eigenvecs: int | None = None,
        method: str = "truncated_svd",
        flip_sign: bool = False,
        **kwargs,
    ):
        matrix = np.asarray(matrix)
        rank = int(n_eigenvecs) if n_eigenvecs is not None else min(matrix.shape)
        self.count += int(matrix.shape[0] * matrix.shape[1] * rank)
        return svd_interface(
            matrix,
            n_eigenvecs=n_eigenvecs,
            method=method,
            flip_sign=flip_sign,
            **kwargs,
        )


def counted_su_precoder(
    raw_chunk: np.ndarray,
    h_bar: np.ndarray,
    num_streams: int,
    counter: EZFMacCounter,
) -> np.ndarray:
    covariance = counter.counted_einsum("abc,dbc->ad", raw_chunk, raw_chunk.conj())
    _, _, vh = counter.counted_svd_interface(covariance, n_eigenvecs=min(covariance.shape), method="truncated_svd")
    v_small = vh.conj().T
    w_su = counter.counted_matmul(h_bar.conj().T, v_small)
    w_i = w_su[:, :num_streams]
    norms = np.linalg.norm(w_i, axis=0, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return w_i / norms


def counted_mu_precoder(
    all_users_wi: list[np.ndarray],
    alpha: float,
    num_users: int,
    num_streams: int,
    num_tx: int,
    counter: EZFMacCounter,
    compute_inverse: bool = True,
) -> np.ndarray:
    w_concat = np.concatenate(all_users_wi, axis=1)
    h_tilde = w_concat.conj().T
    regularized_gram = counter.counted_matmul(h_tilde, h_tilde.conj().T) + alpha * np.eye(
        h_tilde.shape[0],
        dtype=np.complex128,
    )
    inverse = counter.counted_inverse(regularized_gram, compute=compute_inverse)
    w_mu = counter.counted_matmul(h_tilde.conj().T, inverse).T
    return w_mu.reshape(num_users, num_streams, num_tx)


def estimate_ezf_mac_count(
    *,
    num_time: int,
    num_rbgs: int,
    num_users: int,
    num_rx: int,
    num_tx: int,
    num_sum: int,
    num_streams: int,
) -> int:
    counter = EZFMacCounter()
    raw_chunk = np.ones((num_rx, num_tx, num_sum), dtype=np.complex128)
    h_bar = np.ones((num_rx, num_tx), dtype=np.complex128)

    for _ in range(int(num_time) * int(num_rbgs)):
        all_users_wi = [
            counted_su_precoder(raw_chunk, h_bar, num_streams, counter)
            for _ in range(int(num_users))
        ]
        counted_mu_precoder(
            all_users_wi=all_users_wi,
            alpha=0.0,
            num_users=num_users,
            num_streams=num_streams,
            num_tx=num_tx,
            counter=counter,
            compute_inverse=False,
        )

    return int(counter.count)
