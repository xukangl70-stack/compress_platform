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
from src.utils import _dump_json

register_configs()


def _format_metric(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _print_result_summary(cfg: DictConfig, eval_dict: dict) -> None:
    metric_names = [
        key
        for key in eval_dict
        if "cr" in key.lower()
        or "nmse_db" in key.lower()
        or "mac" in key.lower()
        or "expansion" in key.lower()
    ]

    print(
        "[result] "
        f"exp={cfg.exp} "
        f"data={cfg.data._name}:{cfg.data.tensor_name} "
        f"method={cfg.method._name} "
        f"reconstructor={cfg.reconstructor._name}"
    )
    for key in metric_names:
        print(f"  {key}: {_format_metric(eval_dict[key])}")


@hydra.main(config_path=None, config_name="config", version_base=None)
def main(cfg: DictConfig):
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    dataset = hydra.utils.instantiate(cfg.data)
    method = hydra.utils.instantiate(cfg.method)
    task = hydra.utils.instantiate(cfg.task)
    reconstructor = hydra.utils.instantiate(cfg.reconstructor)

    task.setup(dataset, method, reconstructor)
    result = task.run()
    result.save(out_dir)
    full_cfg = OmegaConf.to_container(cfg, resolve=True)

    _dump_json(out_dir / "config.json", full_cfg)
    _dump_json(out_dir / "results.json", {"eval": result.eval})
    _dump_json(
        out_dir / "analysis.json",
        {
            "summary": {
                "num_metrics": len(result.eval),
            },
            "highlight_metrics": {
                key: value
                for key, value in result.eval.items()
                if "nmse" in key.lower() or "compression" in key.lower() or "cr" in key.lower()
            },
        },
    )

    _print_result_summary(cfg, result.eval)


if __name__ == "__main__":
    main()
