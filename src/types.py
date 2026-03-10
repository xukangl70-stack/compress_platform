from typing import Tuple, Dict, Any, Union, Optional, List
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


class LogCallback:
    def __init__(self, log_level: int) -> None:
        self.log_level = log_level
        self.logs = None

    def addlog(self, log: Dict) -> None:
        if self.logs is None:
            self.logs = []
        self.logs.append(log)


eval_name: str = "eval.json"
logs_name: str = "logs.json"

@dataclass
class Result:
    eval: Dict[str, Any]
    logs: Optional[List[Dict]]

    def save(self, outdir: Union[str, Path], exist_ok: bool = True) -> Path:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=exist_ok)

        _dump_json(outdir / eval_name, self.eval)
        _dump_json(outdir / logs_name, self.logs)
        
        return outdir

    @staticmethod
    def load(outdir: Union[str, Path]) -> "Result":
        outdir = Path(outdir)

        eval_dict = json.loads((outdir / eval_name).read_text(encoding="utf-8"))
        logs_dict = json.loads((outdir / logs_name).read_text(encoding="utf-8"))

        return Result(eval=eval_dict, logs=logs_dict)

