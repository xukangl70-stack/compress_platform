"""Aggregate metrics from outputs/runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]


def _read_last_metrics(path: Path) -> Dict[str, Any]:
    last = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            last = json.loads(line)
    return last or {}


def main() -> None:
    runs_dir = ROOT / "outputs" / "runs"
    rows: List[Dict[str, Any]] = []
    for metrics_path in runs_dir.glob("*/metrics.jsonl"):
        run_id = metrics_path.parent.name
        metrics = _read_last_metrics(metrics_path)
        metrics["run_id"] = run_id
        rows.append(metrics)

    if not rows:
        print("No metrics found under outputs/runs")
        return

    keys = sorted({k for row in rows for k in row.keys()})
    out_path = ROOT / "outputs" / "aggregate.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()