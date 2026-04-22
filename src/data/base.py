from abc import ABC, abstractmethod
from src.types import Tensor, Array
from typing import Any
import copy

import numpy as np


def _resolve_quant_scale(values: np.ndarray, cfg: dict[str, Any]) -> np.ndarray | float:
    values = np.asarray(values)
    abs_values = np.abs(values)
    qmax = float(max((1 << (int(cfg.get("quant_bitwidth", 6)) - 1)) - 1, 1))
    dynamic = float(np.max(abs_values))
    scale = dynamic / qmax
    return 1.0 if scale <= np.finfo(np.float64).tiny else scale


def _quantize_real(values: np.ndarray, scale: np.ndarray | float, cfg: dict[str, Any]) -> np.ndarray:
    bitwidth = int(cfg.get("quant_bitwidth", 6))
    qmax = int(max((1 << (bitwidth - 1)) - 1, 1))
    qmin = -qmax
    scaled = np.asarray(values, dtype=np.float64) / np.asarray(scale, dtype=np.float64)
    quantized = np.rint(scaled)
    quantized = np.clip(quantized, qmin, qmax)
    return np.asarray(quantized, dtype=np.float64) * np.asarray(scale, dtype=np.float64)


def quantize_dense_array(dense: np.ndarray, quant_cfg: dict[str, Any] | None) -> np.ndarray:
    cfg = dict(quant_cfg or {})
    if not cfg or not bool(cfg.get("quant_enabled", False)):
        return np.array(dense, copy=True)

    values = np.asarray(dense)
    if np.iscomplexobj(values):
        real = np.real(values)
        imag = np.imag(values)
        scale_real = _resolve_quant_scale(real, cfg)
        scale_imag = _resolve_quant_scale(imag, cfg)
        dequant_real = _quantize_real(real, scale_real, cfg)
        dequant_imag = _quantize_real(imag, scale_imag, cfg)
        return np.asarray(dequant_real + 1j * dequant_imag)

    scale = _resolve_quant_scale(values, cfg)
    return np.asarray(_quantize_real(values, scale, cfg))


class BaseData(ABC):

    def __init__(self, **data_cfg: Any):
        self.cfg = data_cfg
        self.tensor_name = self.cfg["tensor_name"]
        self._raw_data = self._make_data()
        self._raw_data_eval = copy.deepcopy(self._raw_data)
        self._data = copy.deepcopy(self._raw_data)
        self._data_eval = copy.deepcopy(self._raw_data_eval)
        self._apply_data_quantization()
    
    @abstractmethod
    def _make_data(self) -> Array:
        raise NotImplementedError
    
    def get_name(self) -> str:
        return self.tensor_name

    def get_size(self) -> int:
        return int(self._data.size)

    def _apply_data_quantization(self) -> None:
        self._data = quantize_dense_array(self._raw_data, self.cfg)
        self._data_eval = quantize_dense_array(self._raw_data_eval, self.cfg)

    def get(self, split: str) -> Tensor:
        if split == 'fit':
            dense = self._data
        elif split == 'eval':
            dense = self._data_eval
        else:
            raise ValueError(f"Unsupported split: {split}")

        return Tensor(shape=dense.shape, dense=dense)
