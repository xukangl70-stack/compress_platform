from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
from src.data.ops import MacCounter
from src.types import Array, Tensor


import h5py

SUPPORTED_TENSORS = {"channel", "weights"}


@dataclass(frozen=True)
class DataShape:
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


class Data:
    """Load raw channel data and build standardized channel/weights tensors."""

    def __init__(self, **data_cfg: Any) -> None:
        self.cfg = data_cfg
        self.tensor_name = str(self.cfg["tensor_name"])
        self.shape_cfg = self._read_shape_cfg(data_cfg)
        self.shape_cfg.validate()
        self.channel: Array
        self.weights: Array
        self.ezf_mac_count: int
        self._make_data()

    def _make_data(self) -> None:
        if self.tensor_name not in SUPPORTED_TENSORS:
            raise ValueError(f"Unsupported tensor_name: {self.tensor_name}")

        cache_path = Path(self.cfg["cache_path"])
        if bool(self.cfg["use_cache"]):
            cached = load_cached_data(cache_path)
            self.channel = cached.channel
            self.weights = cached.weights
            self.ezf_mac_count = cached.ezf_mac_count
            return

        channel, weights, ezf_mac_count = self._preprocess_raw_data(Path(self.cfg["path"]), self.shape_cfg)
        save_cache(cache_path, channel=channel, weights=weights, ezf_mac_count=ezf_mac_count)
        self.channel = channel
        self.weights = weights
        self.ezf_mac_count = ezf_mac_count

    def get_data(self) -> Tensor:
        dense = self.channel if self.tensor_name == "channel" else self.weights
        print("\n[DEBUG][Data.get_data]")
        print("tensor_name       =", self.tensor_name)
        print("shape             =", dense.shape)
        print("dtype             =", dense.dtype)
        print("is_complex        =", np.iscomplexobj(dense))
        print("real abs mean     =", float(np.mean(np.abs(dense.real))))
        print("imag abs mean     =", float(np.mean(np.abs(dense.imag))))
        print("abs mean          =", float(np.mean(np.abs(dense))))
        print("abs max           =", float(np.max(np.abs(dense))))
        print("finite            =", bool(np.all(np.isfinite(dense))))
        return Tensor(shape=dense.shape, dense=dense)

    def get_name(self) -> str:
        return self.tensor_name

    def get_size(self) -> int:
        return int(self.get_data().dense.size)

    def get_channel(self) -> Tensor:
        return Tensor(shape=self.channel.shape, dense=self.channel)

    def get_weights(self) -> Tensor:
        return Tensor(shape=self.weights.shape, dense=self.weights)

    def get_ezf_mac_count(self) -> int:
        return int(self.ezf_mac_count)

    def get_stats(self) -> dict[str, Any]:
        return {"ezf_mac_count": self.get_ezf_mac_count()}

    @staticmethod
    def _read_shape_cfg(cfg: dict[str, Any]) -> DataShape:
        return DataShape(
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

    def _preprocess_raw_data(self, path: Path, shape: DataShape) -> tuple[np.ndarray, np.ndarray, int]:
        if not path.exists():
            raise FileNotFoundError(f"Raw MATLAB data file not found: {path}")

        try:
            with h5py.File(path, "r") as handle:
                user_datasets = load_user_datasets(handle, shape)

                counter = MacCounter()

                channel = np.zeros(
                    (shape.num_time, shape.num_rbgs, shape.num_users, shape.num_rx, shape.num_tx),
                    dtype=np.complex128,
                )
                weights = np.zeros(
                    (shape.num_time, shape.num_rbgs, shape.num_users, shape.num_streams, shape.num_tx),
                    dtype=np.complex128,
                )

                for time_idx in range(shape.num_time):
                    for rbg_idx in range(shape.num_rbgs):
                        subc_slice = rbg_subcarrier_slice(rbg_idx, shape)
                        su_precoders = []

                        for user_idx, user_dataset in enumerate(user_datasets):
                            raw_chunk = read_raw_chunk(user_dataset, time_idx, subc_slice)
                            h_bar = raw_chunk.mean(axis=2)
                            channel[time_idx, rbg_idx, user_idx] = h_bar
                            su_precoders.append(compute_su_precoder(raw_chunk, h_bar, shape.num_streams, counter))

                        weights[time_idx, rbg_idx] = compute_mu_precoder(su_precoders, shape, counter)

                return channel, weights, int(counter.count)

        except OSError:
            import scipy.io as sio

            mat = sio.loadmat(path)

            if "Target_H_Set" not in mat:
                raise KeyError(f"Target_H_Set not found. Available keys: {list(mat.keys())}")

            H = np.asarray(mat["Target_H_Set"], dtype=np.complex128)

            # MAT 中是: (user, time, rbg, rx, tx)
            # 项目内部要: (time, rbg, user, rx, tx)
            if H.ndim == 5:
                channel = np.transpose(H, (1, 2, 0, 3, 4))
            else:
                raise ValueError(f"Unexpected Target_H_Set shape: {H.shape}")

            if "Target_W_MU_Set" in mat:
                W = np.asarray(mat["Target_W_MU_Set"], dtype=np.complex128)

                # MAT 中是: (time, rbg, user * stream, tx) = (8, 17, 64, 256)
                # 项目内部要: (time, rbg, user, stream, tx)
                weights = W.reshape(
                    shape.num_time,
                    shape.num_rbgs,
                    shape.num_users,
                    shape.num_streams,
                    shape.num_tx,
                )
            else:
                weights = np.zeros(
                    (
                        shape.num_time,
                        shape.num_rbgs,
                        shape.num_users,
                        shape.num_streams,
                        shape.num_tx,
                    ),
                    dtype=np.complex128,
                )

            ezf_mac_count = 0
            return channel, weights, ezf_mac_count


@dataclass(frozen=True)
class CachedData:
    channel: Array
    weights: Array
    ezf_mac_count: int


def load_cached_data(cache_path: Path) -> CachedData:
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached data file not found: {cache_path}")
    with np.load(cache_path) as cached:
        missing_keys = {"channel", "weights", "ezf_mac_count"} - set(cached.files)
        if missing_keys:
            raise KeyError(f"Cached data file is missing keys: {sorted(missing_keys)}. Regenerate the cache.")
        ezf_mac_count = int(cached["ezf_mac_count"])
        return CachedData(
            channel=np.array(cached["channel"], copy=True),
            weights=np.array(cached["weights"], copy=True),
            ezf_mac_count=ezf_mac_count,
        )


def save_cache(cache_path: Path, *, channel: np.ndarray, weights: np.ndarray, ezf_mac_count: int) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        channel=channel,
        weights=weights,
        ezf_mac_count=np.array(int(ezf_mac_count), dtype=np.int64),
    )


def load_user_datasets(handle: Any, shape: DataShape) -> list[Any]:
    ref_dataset = handle["H_Cell0_DL"]
    if ref_dataset.shape[0] != shape.num_users:
        raise ValueError(f"Expected {shape.num_users} users, found {ref_dataset.shape[0]}.")

    user_datasets = [handle[ref_dataset[user_idx, 0]] for user_idx in range(shape.num_users)]
    expected_shape = (shape.num_time, shape.num_subc, shape.num_tx, shape.num_rx)
    for user_dataset in user_datasets:
        if user_dataset.shape != expected_shape:
            raise ValueError(f"Unexpected raw user tensor shape {user_dataset.shape}, expected {expected_shape}.")
    return user_datasets


def rbg_subcarrier_slice(rbg_idx: int, shape: DataShape) -> slice:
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


def compute_su_precoder(
    raw_chunk: np.ndarray,
    h_bar: np.ndarray,
    num_streams: int,
    counter: MacCounter,
) -> np.ndarray:
    covariance = counter.einsum("abc,dbc->ad", raw_chunk, raw_chunk.conj())
    _, _, vh = counter.svd(covariance, full_matrices=True)
    w_su = counter.matmul(h_bar.conj().T, vh.conj().T)
    w_i = w_su[:, :num_streams]
    norms = np.linalg.norm(w_i, axis=0, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return w_i / norms


def compute_mu_precoder(
    su_precoders: list[np.ndarray],
    shape: DataShape,
    counter: MacCounter,
) -> np.ndarray:
    w_concat = np.concatenate(su_precoders, axis=1)
    h_tilde = w_concat.conj().T
    regularized_gram = counter.matmul(h_tilde, h_tilde.conj().T)
    regularized_gram += shape.alpha * np.eye(h_tilde.shape[0], dtype=np.complex128)
    inverse = counter.inverse(regularized_gram)
    w_mu = counter.matmul(h_tilde.conj().T, inverse).T
    return w_mu.reshape(shape.num_users, shape.num_streams, shape.num_tx)
