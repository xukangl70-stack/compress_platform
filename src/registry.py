"""Simple class registry for datasets, tasks, and methods."""
from __future__ import annotations

from typing import Any, Callable, Dict, Type

_DATASETS: Dict[str, Type[Any]] = {}
_TASKS: Dict[str, Type[Any]] = {}
_METHODS: Dict[str, Type[Any]] = {}


def register_dataset(name: str) -> Callable[[Type[Any]], Type[Any]]:
    def _wrap(cls: Type[Any]) -> Type[Any]:
        _DATASETS[name] = cls
        return cls

    return _wrap


def register_task(name: str) -> Callable[[Type[Any]], Type[Any]]:
    def _wrap(cls: Type[Any]) -> Type[Any]:
        _TASKS[name] = cls
        return cls

    return _wrap


def register_method(name: str) -> Callable[[Type[Any]], Type[Any]]:
    def _wrap(cls: Type[Any]) -> Type[Any]:
        _METHODS[name] = cls
        return cls

    return _wrap


def get_dataset_class(name: str) -> Type[Any]:
    if name not in _DATASETS:
        raise KeyError(f"Dataset '{name}' is not registered.")
    return _DATASETS[name]


def get_task_class(name: str) -> Type[Any]:
    if name not in _TASKS:
        raise KeyError(f"Task '{name}' is not registered.")
    return _TASKS[name]


def get_method_class(name: str) -> Type[Any]:
    if name not in _METHODS:
        raise KeyError(f"Method '{name}' is not registered.")
    return _METHODS[name]


def list_registry() -> Dict[str, Dict[str, Type[Any]]]:
    return {"datasets": dict(_DATASETS), "tasks": dict(_TASKS), "methods": dict(_METHODS)}