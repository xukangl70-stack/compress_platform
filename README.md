# Tensor Compression Experiment Platform

A modular, reproducible experiment platform for tensor compression studies.

## Setup

- Python 3.10+
- `tensorly` for basic tensor decomposition

Install dependencies:

```bash
cd <path_to>/hw_compression
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

Single run:

```bash
python -m experiments.run --config configs/example/run_example.yaml
```

Sweep run:

```bash
python -m experiments.run --config configs/example/sweep_example.yaml
```

Aggregate metrics:

```bash
python -m experiments.aggregate
```

Run tests:

```bash
python -m pytest -q
```

## Project Layout

- `src/`: core library (data, tasks, methods, metrics, utils)
- `configs/`: dataset/method/task configs and sweep configs
- `experiments/`: run and aggregate scripts
- `outputs/`: run artifacts (created at runtime)

## Notes

- Outputs are stored under `outputs/runs/<timestamp>_<exp_name>/` with:
  - `config_resolved.yaml`
  - `metrics.jsonl`
  - `history.json`
  - `artifacts/` (method state)
- Evaluation for sparse splits uses `predict(indices)` to avoid full reconstruction.
