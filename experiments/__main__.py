from __future__ import annotations

import argparse

import experiments  # noqa: F401
from experiments.registry import get_experiment, list_experiments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Experiment module entrypoint")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List registered experiments")

    run_parser = subparsers.add_parser("run", help="Run one experiment")
    run_parser.add_argument("name", help="Experiment name")
    run_parser.add_argument("--output-root", default="experiments/results", help="Results root directory")

    analyze_parser = subparsers.add_parser("analyze", help="Analyze an existing experiment result")
    analyze_parser.add_argument("name", help="Experiment name")
    analyze_parser.add_argument("--output-root", default="experiments/results", help="Results root directory")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "list":
        for experiment in list_experiments():
            print(f"{experiment.name}: {experiment.description}")
        return

    experiment = get_experiment(args.name)
    if args.command == "run":
        artifacts = experiment.run(args.output_root)
        print(f"saved config: {artifacts.config_path}")
        print(f"saved results: {artifacts.results_path}")
        print(f"saved analysis: {artifacts.analysis_path}")
        print(f"saved table: {artifacts.table_path}")
        return

    if args.command == "analyze":
        artifacts = experiment.analyze(args.output_root)
        print(f"saved analysis: {artifacts.analysis_path}")
        print(f"saved table: {artifacts.table_path}")
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
