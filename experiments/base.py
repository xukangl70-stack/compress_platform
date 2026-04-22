from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from inspect import getfile
from pathlib import Path
from typing import Any

from src.utils import _dump_json


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *body_lines]) + "\n"


@dataclass(frozen=True)
class ExperimentArtifacts:
    root: Path
    config_path: Path
    results_path: Path
    analysis_path: Path
    table_path: Path


class BaseExperiment(ABC):
    name: str
    description: str

    def experiment_dir(self) -> Path:
        module_path = Path(getfile(self.__class__)).resolve()
        if module_path.parent.name == "scripts":
            return module_path.parent.parent
        return module_path.parent

    def output_root(self, base_dir: str | Path | None = None) -> Path:
        if base_dir is None:
            return self.experiment_dir() / "artifacts" / "run"
        return Path(base_dir) / self.name

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def run_once(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def analyze_results(self, results: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _artifacts(self, base_dir: str | Path | None = None) -> ExperimentArtifacts:
        root = self.output_root(base_dir)
        return ExperimentArtifacts(
            root=root,
            config_path=root / "config.json",
            results_path=root / "results.json",
            analysis_path=root / "analysis.json",
            table_path=root / "table.md",
        )

    def run(self, base_dir: str | Path | None = None) -> ExperimentArtifacts:
        artifacts = self._artifacts(base_dir)
        artifacts.root.mkdir(parents=True, exist_ok=True)

        config = self.get_config()
        results = self.run_once()
        analysis = self.analyze_results(results)

        _dump_json(artifacts.config_path, config)
        _dump_json(artifacts.results_path, results)
        _dump_json(artifacts.analysis_path, analysis)

        table = analysis.get("table")
        if isinstance(table, dict):
            artifacts.table_path.write_text(
                _markdown_table(
                    headers=[str(v) for v in table.get("headers", [])],
                    rows=[[str(cell) for cell in row] for row in table.get("rows", [])],
                ),
                encoding="utf-8",
            )

        return artifacts

    def analyze(self, base_dir: str | Path | None = None) -> ExperimentArtifacts:
        artifacts = self._artifacts(base_dir)
        if not artifacts.results_path.exists():
            raise FileNotFoundError(f"Missing results file: {artifacts.results_path}")

        import json

        results = json.loads(artifacts.results_path.read_text(encoding="utf-8"))
        analysis = self.analyze_results(results)
        _dump_json(artifacts.analysis_path, analysis)

        table = analysis.get("table")
        if isinstance(table, dict):
            artifacts.table_path.write_text(
                _markdown_table(
                    headers=[str(v) for v in table.get("headers", [])],
                    rows=[[str(cell) for cell in row] for row in table.get("rows", [])],
                ),
                encoding="utf-8",
            )

        return artifacts
