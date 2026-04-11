from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from sketch_tnc.core.algorithms import materialize_boss
from sketch_tnc.core.blocking import make_blocks
from sketch_tnc.core.network import TensorNetwork as SketchTensorNetwork
from sketch_tnc.core.network import TensorNode as SketchTensorNode
from src.methods.base import BaseMethod
from src.reconstructors.base import BaseReconstructor
from src.types import Tensor


class SketchTNCReconstructor(BaseReconstructor):
    """Approximate materialization via the sketch_tnc BOSS backend."""

    def __init__(self, **cfg: Any) -> None:
        super().__init__(**cfg)
        self.last_result_meta: dict[str, Any] | None = None
        self.last_contract_time_sec: float = 0.0
        self.last_emit_time_sec: float = 0.0

    def reconstruct(self, method: BaseMethod) -> Tensor:
        network = method.get_tensor_network()
        sketch_network = self._convert_network(network)
        block_count = 0 if not bool(self.cfg.get("enabled", True)) else int(self.cfg.get("block_labels", 0))
        chunk_size = int(self.cfg.get("chunk_size", 1))
        blocks = make_blocks(sketch_network, block_label_count=block_count, chunk_size=chunk_size)
        boss_cfg = SimpleNamespace(**self.cfg)
        result = materialize_boss(sketch_network, blocks, boss_cfg)
        self.last_result_meta = dict(result.meta)
        self.last_contract_time_sec = float(result.contract_time_sec)
        self.last_emit_time_sec = float(result.emit_time_sec)
        dense = np.asarray(result.dense)
        return Tensor(shape=dense.shape, dense=dense)

    @staticmethod
    def _convert_network(network) -> SketchTensorNetwork:
        label_map: dict[str, int] = {}
        label_dims: dict[int, int] = {}
        label_to_nodes: dict[int, list[int]] = {}

        def map_label(index: str) -> int:
            if index not in label_map:
                label_map[index] = len(label_map)
            return label_map[index]

        output_labels = [map_label(index) for index in network.output_indices]
        output_label_set = set(output_labels)
        nodes: list[SketchTensorNode] = []

        for node_id, node in enumerate(network.nodes):
            labels = [map_label(index) for index in node.indices]
            tensor = np.asarray(node.tensor)
            if tensor.ndim != len(labels):
                raise ValueError(f"Node {node.name} has mismatched rank and labels.")

            for axis, label in enumerate(labels):
                dim = int(tensor.shape[axis])
                if label in label_dims and label_dims[label] != dim:
                    raise ValueError(f"Index dimension mismatch for label {label}: {label_dims[label]} != {dim}")
                label_dims[label] = dim
                label_to_nodes.setdefault(label, []).append(node_id)

            open_labels = [label for label in labels if label in output_label_set]
            internal_labels = [label for label in labels if label not in output_label_set]
            nodes.append(
                SketchTensorNode(
                    node_id=node_id,
                    tensor=tensor,
                    labels=labels,
                    open_labels=open_labels,
                    internal_labels=internal_labels,
                )
            )

        return SketchTensorNetwork(
            nodes=nodes,
            label_dims=label_dims,
            open_label_order=output_labels,
            label_to_nodes=label_to_nodes,
        )
