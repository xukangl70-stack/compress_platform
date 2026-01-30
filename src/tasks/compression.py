"""Compression/representation task."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.methods.base import BaseCompressionMethod
from src.metrics.basic import compression_rate, nmse_db
from src.registry import register_task
from src.tasks.base import BaseTask
from src.types import Result, TensorData


@register_task("CompressionTask")
class CompressionTask(BaseTask):
    """Tensor compression/representation."""

    def setup(self, dataset) -> Dict[str, TensorData]:
        pair: Dict[str, TensorData] = {}
        for name in ["channel", "weights"]:
            pair[name] = dataset.get(name)
        return pair

    def run(self, method, pair: Dict[str, TensorData]) -> Result:
        if not isinstance(method, BaseCompressionMethod):
            raise TypeError("CompressionTask requires a BaseCompressionMethod.")
        method.fit(pair)
        metrics = self.evaluate(method, pair)
        return Result(metrics=metrics, history=method.history, artifacts={})

    def evaluate(self, method, pair: Dict[str, TensorData]) -> Dict[str, Any]:
        recon = method.reconstruct()
        compressed_params = method.num_params()
        metrics = {}
        for name in ["channel", "weights"]:
            n_params = pair[name].num_params()
            true, pred = pair[name].dense, recon[name]
            metrics.update({name + "_" + "nmse_db": nmse_db(true, pred)})
            metrics.update({name + "_" + "compression_rate": compression_rate(n_params, compressed_params[name])})
        return metrics
