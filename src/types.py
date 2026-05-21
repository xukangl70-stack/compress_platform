from typing import Tuple, Dict, Any, Union
from dataclasses import dataclass
from pathlib import Path
from src.utils import _dump_json
import json

import numpy as np

Float = np.complex128
Array = np.ndarray

@dataclass
class Tensor:
    shape: Tuple[int, ...]
    dense: Array
    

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

