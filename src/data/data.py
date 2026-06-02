from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from src.data.ops import MACounter
from src.types import Array, Tensor

SUPPORTED_TENSORS = {"channel", "weights"}
CACHE_VERSION = 2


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
        if self.num_streams <= 0 or self.num_streams > self.num_rx:
            raise ValueError("num_streams must be in (0, num_rx].")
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
        self.ezf_mac: int
        self._make_data()

    def _make_data(self) -> None:
        if self.tensor_name not in SUPPORTED_TENSORS:
            raise ValueError(f"Unsupported tensor_name: {self.tensor_name}")

        cache_path = Path(self.cfg["cache_path"])
        if bool(self.cfg["use_cache"]) and cache_path.exists():
            try:
                cached = load_cached_data(cache_path, self.shape_cfg)
            except (KeyError, ValueError):
                cached = None
            if cached is not None:
                self.channel = cached.channel
                self.weights = cached.weights
                self.ezf_mac = cached.ezf_mac
                return

        channel, weights, ezf_mac = self._preprocess_raw_data(Path(self.cfg["path"]), self.shape_cfg)
        save_cache(cache_path, channel=channel, weights=weights, ezf_mac=ezf_mac)
        self.channel = channel
        self.weights = weights
        self.ezf_mac = ezf_mac

    def get_data(self) -> Tensor:
        dense = self.channel if self.tensor_name == "channel" else self.weights
        return Tensor(shape=dense.shape, dense=dense)

    def get_name(self) -> str:
        return self.tensor_name

    def get_size(self) -> int:
        return int(self.get_data().dense.size)

    def get_channel(self) -> Tensor:
        return Tensor(shape=self.channel.shape, dense=self.channel)

    def get_weights(self) -> Tensor:
        return Tensor(shape=self.weights.shape, dense=self.weights)

    def get_ezf_mac(self) -> int:
        return int(self.ezf_mac)

    def get_stats(self) -> dict[str, Any]:
        return {"ezf_mac": self.get_ezf_mac()}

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

        with h5py.File(path, "r") as handle:
            user_datasets = load_user_datasets(handle, shape)
            counter = MACounter()

            channel = np.zeros(channel_shape(shape), dtype=np.complex128)
            weights = np.zeros(weights_shape(shape), dtype=np.complex128)

            for time_idx in range(shape.num_time):
                for rbg_idx in range(shape.num_rbgs):
                    full_slice = rbg_full_subcarrier_slice(rbg_idx, shape)
                    selected_start = shape.subc_offset
                    selected_stop = selected_start + shape.num_sum
                    su_precoders = []

                    for user_idx, user_dataset in enumerate(user_datasets):
                        raw_rbg = read_raw_chunk(user_dataset, time_idx, full_slice)
                        channel[user_idx, time_idx, rbg_idx] = raw_rbg

                        raw_selected = raw_rbg[selected_start:selected_stop]
                        h_bar = raw_selected.mean(axis=0)
                        su_precoders.append(compute_su_precoder(raw_selected, h_bar, shape.num_streams, counter))

                    weights[:, time_idx, rbg_idx] = compute_mu_precoder(su_precoders, shape, counter)

            return channel, weights, int(counter.mac)


@dataclass(frozen=True)
class CachedData:
    channel: Array
    weights: Array
    ezf_mac: int


def channel_shape(shape: DataShape) -> tuple[int, int, int, int, int, int]:
    return (
        shape.num_users,
        shape.num_time,
        shape.num_rbgs,
        shape.subc_per_rbg,
        shape.num_tx,
        shape.num_rx,
    )


def weights_shape(shape: DataShape) -> tuple[int, int, int, int, int]:
    return (
        shape.num_users,
        shape.num_time,
        shape.num_rbgs,
        shape.num_tx,
        shape.num_streams,
    )


def load_cached_data(cache_path: Path, shape: DataShape) -> CachedData:
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached data file not found: {cache_path}")
    with np.load(cache_path) as cached:
        missing_keys = {"cache_version", "channel", "weights", "ezf_mac"} - set(cached.files)
        if missing_keys:
            raise KeyError(f"Cached data file is missing keys: {sorted(missing_keys)}. Regenerate the cache.")

        cache_version = int(cached["cache_version"])
        if cache_version != CACHE_VERSION:
            raise ValueError(f"Cached data version {cache_version} does not match expected {CACHE_VERSION}.")

        channel = np.array(cached["channel"], copy=True)
        weights = np.array(cached["weights"], copy=True)
        if channel.shape != channel_shape(shape):
            raise ValueError(f"Cached channel shape {channel.shape} does not match expected {channel_shape(shape)}.")
        if weights.shape != weights_shape(shape):
            raise ValueError(f"Cached weights shape {weights.shape} does not match expected {weights_shape(shape)}.")

        return CachedData(channel=channel, weights=weights, ezf_mac=int(cached["ezf_mac"]))


def save_cache(cache_path: Path, *, channel: np.ndarray, weights: np.ndarray, ezf_mac: int) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        cache_version=np.array(CACHE_VERSION, dtype=np.int64),
        channel=channel,
        weights=weights,
        ezf_mac=np.array(int(ezf_mac), dtype=np.int64),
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


def rbg_full_subcarrier_slice(rbg_idx: int, shape: DataShape) -> slice:
    start = rbg_idx * shape.subc_per_rbg
    return slice(start, start + shape.subc_per_rbg)


def rbg_subcarrier_slice(rbg_idx: int, shape: DataShape) -> slice:
    start = rbg_idx * shape.subc_per_rbg + shape.subc_offset
    return slice(start, start + shape.num_sum)


def to_complex(array: np.ndarray) -> np.ndarray:
    dtype_fields = getattr(array.dtype, "fields", None)
    if dtype_fields and "real" in dtype_fields and "imag" in dtype_fields:
        return array["real"] + 1j * array["imag"]
    return np.asarray(array, dtype=np.complex128)


def read_raw_chunk(user_dataset: Any, time_idx: int, subc_slice: slice) -> np.ndarray:
    return to_complex(np.asarray(user_dataset[time_idx, subc_slice, :, :]))


def compute_su_precoder(
    raw_chunk: np.ndarray,
    h_bar: np.ndarray,
    num_streams: int,
    counter: MACounter,
) -> np.ndarray:
    covariance = counter.einsum("nta,ntb->ab", raw_chunk.conj(), raw_chunk)
    _, _, vh = counter.svd(covariance, full_matrices=True)
    v = vh.conj().T
    w_su = counter.matmul(h_bar, v)
    w_i = w_su[:, :num_streams]
    norms = np.linalg.norm(w_i, axis=0, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return w_i / norms


def compute_mu_precoder(
    su_precoders: list[np.ndarray],
    shape: DataShape,
    counter: MACounter,
) -> np.ndarray:
    w_concat = np.concatenate(su_precoders, axis=1)
    h_tilde = w_concat.conj().T
    regularized_gram = counter.matmul(h_tilde, h_tilde.conj().T)
    regularized_gram += shape.alpha * np.eye(h_tilde.shape[0], dtype=np.complex128)
    inverse = counter.inverse(regularized_gram)
    w_mu = counter.matmul(h_tilde.conj().T, inverse).T
    return w_mu.reshape(shape.num_users, shape.num_streams, shape.num_tx).transpose(0, 2, 1)
