"""Experiment runner."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.registry import get_dataset_class, get_method_class, get_task_class
from src.types import Config
from src.utils.device import get_device
from src.utils.io import load_yaml, save_yaml
from src.utils.logging import JsonlWriter, setup_logging
from src.utils.seed import set_seed

# Ensure registration
import src.data.simulink
import src.methods.tucker_compression  # noqa: F401
import src.methods.cp_compression  # noqa: F401
import src.tasks.compression  # noqa: F401


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def _load_component(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(cfg)
    if "config_path" in cfg:
        base = load_yaml(cfg.pop("config_path"))
        return _merge_dict(base, cfg)
    return cfg


def _set_by_path(cfg: Dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    cur = cfg
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def _grid_params(params: Dict[str, Iterable[Any]]) -> List[Dict[str, Any]]:
    keys = list(params.keys())
    values = [list(params[k]) for k in keys]
    combos = []
    for combo in itertools.product(*values):
        combos.append(dict(zip(keys, combo)))
    return combos


def _serialize_state(state: Dict[str, Any], path: Path) -> None:
    arrays: Dict[str, np.ndarray] = {}

    def _walk(obj: Any, prefix: str) -> Any:
        if isinstance(obj, np.ndarray):
            arrays[prefix] = obj
            return f"<ndarray shape={obj.shape} dtype={obj.dtype}>"
        if isinstance(obj, dict):
            return {k: _walk(v, f"{prefix}.{k}") for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(v, f"{prefix}.{i}") for i, v in enumerate(obj)]
        if isinstance(obj, tuple):
            return [_walk(v, f"{prefix}.{i}") for i, v in enumerate(obj)]
        return obj

    serializable = _walk(state, "state")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=True, indent=2)
    if arrays:
        np.savez(path.with_suffix(".npz"), **arrays)


def _run_once(config: Dict[str, Any]) -> Path:
    cfg = Config(**config)
    # device = get_device(cfg.device)
    set_seed(cfg.seed)

    dataset_cfg = _load_component(cfg.dataset)
    task_cfg = _load_component(cfg.task)
    method_cfg = _load_component(cfg.method)

    exp_name = config.get("exp_name", "experiment")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{exp_name}"
    run_dir = ROOT / "outputs" / "runs" / run_id

    logger = setup_logging(run_dir)
    logger.info("Starting run %s", run_id)

    resolved_config = _merge_dict(config, {"dataset": dataset_cfg, "task": task_cfg, "method": method_cfg})
    save_yaml(resolved_config, run_dir / "config_resolved.yaml")
    metrics_writer = JsonlWriter(run_dir / "metrics.jsonl")

    dataset_cls = get_dataset_class(dataset_cfg["name"])
    task_cls = get_task_class(task_cfg["name"])
    method_cls = get_method_class(method_cfg["name"])

    dataset = dataset_cls(**dataset_cfg.get("params", {}))
    task = task_cls(**task_cfg.get("params", {}))
    method = method_cls(**method_cfg.get("params", {}))

    pair = task.setup(dataset)
    result = task.run(method, pair)

    metrics_writer.write({"split": "test", **result.metrics})
    logger.info("Test metrics: %s", result.metrics)

    history_path = run_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(list(result.history), f, ensure_ascii=True, indent=2)

    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    _serialize_state(method.state_dict(), artifacts_dir / "method_state")

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tensor decomposition experiments.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = load_yaml(args.config)

    if "sweep" in config:
        sweep = config["sweep"]
        base_config = load_yaml(sweep["base_config"])
        params = sweep.get("params", {})
        grid = _grid_params(params)
        for i, overrides in enumerate(grid):
            merged = _merge_dict(base_config, {"exp_name": f"{config.get('exp_name','sweep')}_{i}"})
            for path, value in overrides.items():
                _set_by_path(merged, path, value)
            _run_once(merged)
    else:
        _run_once(config)


if __name__ == "__main__":
    main()
