import numpy as np
from typing import Dict, Any
from src.types import Tensor

def val_CR(num_original: int, num_factors: int):
    """
    Compute the Compression Ratio (CR) between the original and reconstructed tensors.
    """
    if num_factors == 0:
        return float("inf")
    return float(num_original / num_factors)


def _sq_abs(x):
    """Return |x|^2 for both real and complex arrays."""
    return np.abs(x) ** 2
    # 等价写法：
    # return np.real(x * np.conj(x))


def val_RMSE(original: Tensor, reconstructed: Tensor):
    err = np.asarray(original.dense) - np.asarray(reconstructed.dense)
    mse = np.mean(_sq_abs(err))
    return float(np.sqrt(mse))


def val_NMSE(original: Tensor, reconstructed: Tensor):
    err = np.asarray(original.dense) - np.asarray(reconstructed.dense)

    mse = np.mean(_sq_abs(err))
    ref_power = np.mean(_sq_abs(np.asarray(original.dense)))

    if ref_power == 0:
        return float("inf")

    return float(mse / ref_power)


def val_NMSE_dB(original: Tensor, reconstructed: Tensor):
    nmse = val_NMSE(original, reconstructed)
    if nmse == 0:
        return float("-inf")
    return float(10 * np.log10(nmse))


def val_NMSE_dense(original: np.ndarray, reconstructed: np.ndarray) -> float:
    err = np.asarray(original) - np.asarray(reconstructed)
    mse = np.mean(_sq_abs(err))
    ref_power = np.mean(_sq_abs(np.asarray(original)))
    if ref_power == 0:
        return float("inf")
    return float(mse / ref_power)


def val_RMSE_dense(original: np.ndarray, reconstructed: np.ndarray) -> float:
    err = np.asarray(original) - np.asarray(reconstructed)
    mse = np.mean(_sq_abs(err))
    return float(np.sqrt(mse))

def CR(num_original: int, num_factors: int, which: str) -> Dict[str, Any]:
    return {which + "_" + "CR": val_CR(num_original, num_factors)}


def RMSE(original: Tensor, reconstructed: Tensor, which: str) -> Dict[str, Any]:
    return {which + "_" + "RMSE": val_RMSE(original, reconstructed)}


def NMSE(original: Tensor, reconstructed: Tensor, which: str) -> Dict[str, Any]:
    return {which + "_" + "NMSE": val_NMSE(original, reconstructed)}


def NMSE_dB(original: Tensor, reconstructed: Tensor, which: str) -> Dict[str, Any]:
    return {which + "_" + "NMSE_dB": val_NMSE_dB(original, reconstructed)}
