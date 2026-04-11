from __future__ import annotations

from typing import Dict

from experiments.base import BaseExperiment


_EXPERIMENTS: Dict[str, BaseExperiment] = {}


def register_experiment(experiment: BaseExperiment) -> None:
    if experiment.name in _EXPERIMENTS:
        raise ValueError(f"Experiment already registered: {experiment.name}")
    _EXPERIMENTS[experiment.name] = experiment


def get_experiment(name: str) -> BaseExperiment:
    try:
        return _EXPERIMENTS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown experiment: {name}") from exc


def list_experiments() -> list[BaseExperiment]:
    return [_EXPERIMENTS[name] for name in sorted(_EXPERIMENTS)]
