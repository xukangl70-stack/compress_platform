import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"tensorly\..*")

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from omegaconf import OmegaConf

from experiments.conf import register_configs
from src.tasks import CompressTask, EZFTask
from src.types import Result
from src.utils import _dump_json

register_configs()


def _format_value(value):
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _print_rows(title: str, rows: list[tuple[str, object]]) -> None:
    if not rows:
        return
    width = max(len(name) for name, _ in rows)
    print(title)
    for name, value in rows:
        print(f"  {name:<{width}}  {_format_value(value)}")


def _ordered_existing(eval_dict: dict, keys: list[str]) -> list[tuple[str, object]]:
    return [(key, eval_dict[key]) for key in keys if key in eval_dict]


def _print_result_summary(cfg: DictConfig, eval_dict: dict, out_dir: Path) -> None:
    tensor_name = cfg.data.tensor_name
    compression = eval_dict.get("compression", {})
    ezf = eval_dict.get("ezf", {})
    metric_rows = _ordered_existing(
        compression,
        [
            f"{tensor_name}_CR",
            f"{tensor_name}_RMSE",
            f"{tensor_name}_NMSE",
            f"{tensor_name}_NMSE_dB",
        ],
    )
    compression_rows = _ordered_existing(
        compression,
        [
            "decomposition_mac",
            "reconstruction_mid_mac",
            "reconstruction_mac",
        ],
    )
    ezf_rows = _ordered_existing(
        ezf,
        [
            "ezf_mac",
            "dense_ezf_mac",
            "calculation_expansion_ratio",
        ],
    )

    print(
        "\n"
        f"[result] {cfg.exp} / {cfg.data._name}:{tensor_name}\n"
        f"{'-' * 72}"
    )
    _print_rows(
        "Config",
        [
            ("method", cfg.method._name),
            ("reconstructor", cfg.reconstructor._name),
            ("output", out_dir),
        ],
    )
    _print_rows("Compression Metrics", metric_rows)
    _print_rows("Compression Compute", compression_rows)
    _print_rows("EZF Compute", ezf_rows)
    print(f"{'-' * 72}\n")


@hydra.main(config_path=None, config_name="config", version_base=None)
def main(cfg: DictConfig):
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    dataset = hydra.utils.instantiate(cfg.data)
    method = hydra.utils.instantiate(cfg.method)
    reconstructor = hydra.utils.instantiate(cfg.reconstructor)

    compress_task = CompressTask()
    compress_task.setup(dataset, method, reconstructor)
    compress_result = compress_task.run()

    eval_by_task = {"compression": compress_result.eval}
    if dataset.get_name() == "channel":
        ezf_task = EZFTask()
        ezf_task.setup(dataset, method, reconstructor)
        eval_by_task["ezf"] = ezf_task.run().eval

    result = Result(eval_by_task)
    result.save(out_dir)
    full_cfg = OmegaConf.to_container(cfg, resolve=True)

    _dump_json(out_dir / "config.json", full_cfg)

    _print_result_summary(cfg, result.eval, out_dir)


if __name__ == "__main__":
    main()
