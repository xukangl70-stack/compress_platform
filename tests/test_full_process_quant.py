import numpy as np
from omegaconf import OmegaConf

from src.data.base import BaseData
from src.methods import TensorRingSVDCompression
from src.quantization import QuantizationRuntimeConfig, merge_quant_config
from src.reconstructors import ExactTNCReconstructor
from src.tasks.compress import CompressTask


class TinyData3D(BaseData):
    def _make_data(self):
        rng = np.random.default_rng(7)
        return rng.standard_normal((3, 4, 5)) + 1j * rng.standard_normal((3, 4, 5))


def _run_tr_task(quant_cfg: dict, method_quant: dict | None = None):
    data = TinyData3D(tensor_name="tiny")
    method = TensorRingSVDCompression(
        mode_order=(0, 1, 2),
        tr_ranks=(1, 2, 2, 1),
        start_mode=0,
        svd_method="truncated_svd",
        quant=method_quant or {},
    )
    reconstructor = ExactTNCReconstructor()
    task = CompressTask(log_level=0)
    task.setup(data, method, reconstructor, quant_cfg=quant_cfg)
    result = task.run()
    return result.eval, method


def test_full_process_param_quant_is_effective():
    """防止 full_process_quant 下参数量化开关失效。"""
    eval_dict, method = _run_tr_task(
        quant_cfg={
            "enabled": True,
            "mode": "full_process_quant",
            "input_quant": True,
            "param_quant": False,
            "process_requant": False,
            "output_quant": True,
            "requant_policy": "none",
            "bitwidth": 6,
            "qmin": -31,
            "qmax": 31,
            "granularity": "per_component",
            "param_granularity": "per_core",
        },
        method_quant={"param_quant": True, "param_granularity": "per_core"},
    )
    assert eval_dict["param_quant"] is True
    assert method.get_storage_stats()["param_quant_enabled"] is True


def test_full_process_requant_count_is_triggered():
    """防止 process_requant 配置打开后没有触发。"""
    eval_dict, _ = _run_tr_task(
        quant_cfg={
            "enabled": True,
            "mode": "full_process_quant",
            "input_quant": True,
            "param_quant": True,
            "process_requant": True,
            "output_quant": True,
            "requant_policy": "per_step",
            "bitwidth": 6,
            "qmin": -31,
            "qmax": 31,
            "granularity": "per_component",
            "param_granularity": "per_core",
        }
    )
    # 3 cores in TR for a 3D tensor -> 2 contraction steps in per_step policy.
    assert int(eval_dict["requantize_count"]) == 2


def test_source_and_full_process_paths_both_run():
    """防止 source/full 两条主链路任一断裂。"""
    source_eval, _ = _run_tr_task(
        quant_cfg={
            "enabled": True,
            "mode": "source_quant",
            "input_quant": True,
            "param_quant": False,
            "process_requant": False,
            "output_quant": True,
            "requant_policy": "none",
            "bitwidth": 6,
            "qmin": -31,
            "qmax": 31,
            "granularity": "per_component",
        }
    )
    full_eval, _ = _run_tr_task(
        quant_cfg={
            "enabled": True,
            "mode": "full_process_quant",
            "input_quant": True,
            "param_quant": True,
            "process_requant": True,
            "output_quant": True,
            "requant_policy": "per_step",
            "bitwidth": 6,
            "qmin": -31,
            "qmax": 31,
            "granularity": "per_component",
            "param_granularity": "per_core",
        }
    )
    assert source_eval["quant_mode"] == "source_quant"
    assert full_eval["quant_mode"] == "full_process_quant"
    assert "nmse_quant_ref" in source_eval and "nmse_quant_ref" in full_eval


def test_float_path_unchanged_when_quant_disabled():
    """防止 quant.enabled=false 影响旧 float 路径。"""
    no_quant_eval, _ = _run_tr_task(quant_cfg={})
    disabled_eval, _ = _run_tr_task(quant_cfg={"enabled": False})
    assert np.isclose(no_quant_eval["tiny_NMSE"], disabled_eval["tiny_NMSE"])
    assert np.isclose(no_quant_eval["tiny_RMSE"], disabled_eval["tiny_RMSE"])
    assert int(disabled_eval["requantize_count"]) == 0


def test_full_process_config_method_override_not_lost():
    """防止 method.quant 在配置合并时被顶层 quant 意外覆盖。"""
    cfg = OmegaConf.load("configs/full_process_quant.yaml")
    top_quant = OmegaConf.to_container(cfg.quant, resolve=True)
    method_quant = OmegaConf.to_container(cfg.method.quant, resolve=True)
    merged = merge_quant_config(top_quant, method_quant)
    runtime = QuantizationRuntimeConfig(**merged)
    assert runtime.param_quant is True
    assert runtime.param_granularity == "per_core"
