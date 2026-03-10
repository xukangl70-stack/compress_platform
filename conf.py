from dataclasses import dataclass, field
from typing import List, Tuple, Any
from omegaconf import MISSING
from hydra.core.config_store import ConfigStore
from hydra.conf import HydraConf, RunDir, SweepDir, JobConf


# --------- group: task ----------
@dataclass
class TaskCfg:
    _target_: str = MISSING
    _name: str = MISSING
    _group: str = "task"

@dataclass
class CompressTaskCfg(TaskCfg):
    _target_: str = "src.tasks.CompressTask"
    _name: str = "compress"
    log_level: int = 0


# --------- group: data ----------
@dataclass
class DataCfg:
    _target_: str = MISSING
    _name: str = MISSING
    _group: str = "data"

@dataclass
class SimulinkDataCfg(DataCfg):
    _target_: str = "src.data.SimulinkData"
    _name: str = "simulink"
    path: str = "data/data.npz"
    weights_var: str = "Target_H_Set"
    channel_var: str = "Target_W_MU_Set"

# --------- group: method ----------
@dataclass
class MethodCfg:
    _target_: str = MISSING
    _name: str = MISSING
    _group: str = "method"

@dataclass
class CPCompressionCfg(MethodCfg):
    _target_: str = "src.methods.CPCompression"
    _name: str = "cp"
    c_rank: int = 2
    w_rank: int = 2
    init_method: str = "random"  # or "svd"
    n_iter_max: int = 100

# --------- top-level config ----------
@dataclass
class Config:
    defaults: List[Any] = field(default_factory=lambda: [
        {"task": "compress"},
        {"data": "simulink"},
        {"method": "cp"},
        "_self_"
    ])

    exp: str = "default_exp"
    subexp: str = "default_subexp"
    task: TaskCfg = MISSING
    data: DataCfg = MISSING
    method: MethodCfg = MISSING
    
    hydra: HydraConf = field(default_factory=lambda: HydraConf(
        run=RunDir(dir="outputs/${exp}/${subexp}/${now:%Y-%m-%d_%H-%M-%S}"),
        sweep=SweepDir(
            dir="multirun/${exp}/${subexp}/${now:%Y-%m-%d_%H-%M-%S}",
            subdir="${hydra.job.num}"
        ),
        output_subdir=".hydra",
        job=JobConf(chdir=False),
    ))


def register_configs():
    cs = ConfigStore.instance()
    cs.store(name="config", node=Config)
    Cfg_list = [CompressTaskCfg,
                SimulinkDataCfg,
                CPCompressionCfg]
    for cfg in Cfg_list:
        cs.store(group=cfg._group, name=cfg._name, node=cfg)
