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
    tensor_name: str = "channel"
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
    rank: int = 2
    init_method: str = "random"  # or "svd"
    n_iter_max: int = 100


@dataclass
class TensorRingCompressionCfg(MethodCfg):
    _target_: str = "src.methods.TensorRingCompression"
    _name: str = "tensor_ring"
    mode_order: Tuple[int, ...] = (0, 1, 2, 3, 4)
    rank_caps: Tuple[int, ...] = (8, 64, 192, 192)
    svd_driver: str = "gesdd"
    note: str = "rank-1 closure Tensor Ring / TT-style solution"


# --------- group: reconstructor ----------
@dataclass
class ReconstructorCfg:
    _target_: str = MISSING
    _name: str = MISSING
    _group: str = "reconstructor"


@dataclass
class ExactReconstructorCfg(ReconstructorCfg):
    _target_: str = "src.reconstructors.ExactTNCReconstructor"
    _name: str = "exact_tnc"


@dataclass
class PNEReconstructorCfg(ReconstructorCfg):
    _target_: str = "src.reconstructors.PNETNCReconstructor"
    _name: str = "pne_tnc"
    partition_key: str = "tr_bond_3"
    projector_rank: int = 128
    svd_driver: str = "gesdd"

# --------- top-level config ----------
@dataclass
class Config:
    defaults: List[Any] = field(default_factory=lambda: [
        {"task": "compress"},
        {"data": "simulink"},
        {"method": "cp"},
        {"reconstructor": "exact_tnc"},
        "_self_"
    ])

    exp: str = "default_exp"
    subexp: str = "default_subexp"
    task: TaskCfg = MISSING
    data: DataCfg = MISSING
    method: MethodCfg = MISSING
    reconstructor: ReconstructorCfg = MISSING
    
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
                CPCompressionCfg,
                TensorRingCompressionCfg,
                ExactReconstructorCfg,
                PNEReconstructorCfg]
    for cfg in Cfg_list:
        cs.store(group=cfg._group, name=cfg._name, node=cfg)
    cs.store(group="reconstructor", name="exact", node=ExactReconstructorCfg)
    cs.store(group="reconstructor", name="pne", node=PNEReconstructorCfg)
