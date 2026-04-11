import hydra
from hydra.core.hydra_config import HydraConfig
from pathlib import Path
from omegaconf import DictConfig
from omegaconf import OmegaConf
from src.utils import _dump_json
from conf import register_configs
register_configs()

@hydra.main(config_name="config", version_base=None)
def main(cfg: DictConfig):    
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    dataset = hydra.utils.instantiate(cfg.data)
    method = hydra.utils.instantiate(cfg.method)
    task = hydra.utils.instantiate(cfg.task)
    reconstructor = hydra.utils.instantiate(cfg.reconstructor)

    quant_cfg = OmegaConf.to_container(cfg.quant, resolve=True) if "quant" in cfg else {}
    task.setup(dataset, method, reconstructor, quant_cfg=quant_cfg)
    result = task.run()
    result.save(out_dir)
    full_cfg = OmegaConf.to_container(cfg, resolve=True)

    _dump_json(out_dir / "config.json", full_cfg)
    _dump_json(out_dir / "results.json", {"eval": result.eval, "logs": result.logs})
    _dump_json(
        out_dir / "analysis.json",
        {
            "summary": {
                "num_metrics": len(result.eval),
                "quant_enabled": bool(quant_cfg.get("enabled", False)),
                "quant_mode": quant_cfg.get("mode", "source_quant"),
            },
            "highlight_metrics": {
                key: value
                for key, value in result.eval.items()
                if "nmse" in key.lower() or "compression" in key.lower() or "cr" in key.lower()
            },
        },
    )
    headers = ["metric", "value"]
    rows = [[key, value] for key, value in result.eval.items()]
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(str(v) for v in row) + " |" for row in rows],
        "",
    ]
    (out_dir / "table.md").write_text("\n".join(table_lines), encoding="utf-8")

    print(result.eval)

if __name__ == "__main__":
    main()
