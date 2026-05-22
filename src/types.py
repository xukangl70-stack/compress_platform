from string import ascii_letters
from typing import Tuple, Dict, Any, Union, List
from dataclasses import dataclass
from pathlib import Path
from src.utils import _dump_json
import json

import numpy as np
import opt_einsum as oe

Float = np.complex128
Array = np.ndarray

@dataclass
class Tensor:
    shape: Tuple[int, ...]
    dense: Array


@dataclass(frozen=True)
class TensorNetworkNode:
    name: str
    tensor: Array
    indices: Tuple[str, ...]


@dataclass(frozen=True)
class TensorNetwork:
    nodes: Tuple[TensorNetworkNode, ...]
    output_indices: Tuple[str, ...]

    def _index_occurrences(self) -> Dict[str, List[Tuple[int, int]]]:
        occurrences: Dict[str, List[Tuple[int, int]]] = {}
        for node_idx, node in enumerate(self.nodes):
            if len(node.indices) != node.tensor.ndim:
                raise ValueError(f"Node {node.name} has mismatched tensor rank and indices.")
            for axis, index in enumerate(node.indices):
                occurrences.setdefault(index, []).append((node_idx, axis))
        return occurrences

    def _einsum_spec(self):
        occurrences = self._index_occurrences()
        all_indices = list(occurrences)
        if len(all_indices) > len(ascii_letters):
            raise ValueError("TensorNetwork has too many indices for the current einsum backend.")

        index_map = {index: ascii_letters[pos] for pos, index in enumerate(all_indices)}
        for index in self.output_indices:
            if index not in occurrences:
                raise ValueError(f"Output index {index} does not exist in the network.")

        subscripts = []
        operands = []
        for node in self.nodes:
            subscripts.append("".join(index_map[index] for index in node.indices))
            operands.append(np.asarray(node.tensor))

        output_subscript = "".join(index_map[index] for index in self.output_indices)
        expr = ",".join(subscripts) + "->" + output_subscript
        return expr, operands

    def contraction_stats(self) -> dict:
        expr, operands = self._einsum_spec()
        shapes = [operand.shape for operand in operands]
        _, path_info = oe.contract_path(expr, *shapes, shapes=True, optimize=True)
        flop_count = int(path_info.opt_cost)
        return {
            "reconstruction_mac_count": (flop_count + 1) // 2,
        }

    def contract(self) -> Tensor:
        expr, operands = self._einsum_spec()
        dense = np.einsum(expr, *operands, optimize=True)
        return Tensor(shape=dense.shape, dense=np.asarray(dense))
    

@dataclass
class Configs:
    data_cfg: Dict[str, Any]
    method_cfg: Dict[str, Any]


eval_name: str = "eval.json"

@dataclass
class Result:
    eval: Dict[str, Any]

    def save(self, outdir: Union[str, Path], exist_ok: bool = True) -> Path:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=exist_ok)

        _dump_json(outdir / eval_name, self.eval)
        
        return outdir

    @staticmethod
    def load(outdir: Union[str, Path]) -> "Result":
        outdir = Path(outdir)

        eval_dict = json.loads((outdir / eval_name).read_text(encoding="utf-8"))

        return Result(eval=eval_dict)

