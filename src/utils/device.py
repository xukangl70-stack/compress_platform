"""Device utilities."""
from __future__ import annotations


def get_device(device: str) -> str:
    if device == "auto":
        try:
            import torch
        except Exception:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device