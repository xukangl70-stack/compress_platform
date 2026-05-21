from dataclasses import dataclass, field
from typing import Any, List, Tuple

from hydra.conf import HydraConf, JobConf, RunDir, SweepDir
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class TaskCfg:
    _target_: str = MISSING
    _name: str = MISSING
    _group: str = "task"


@dataclass
class CompressTaskCfg(TaskCfg):
    _target_: str = "src.tasks.CompressTask"
    _name: str = "compress"


@dataclass
class DataCfg:
    _target_: str = MISSING
    _name: str = MISSING
    _group: str = "data"


@dataclass
class SimulinkDataCfg(DataCfg):
    _target_: str = "src.data.SimulinkData"
    _name: str = "simulink"
    path: str = "data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat"
    cache_path: str = "data/preprocessed_tensors.npz"
    use_cache: bool = True
    tensor_name: str = "channel"
    num_users: int = 16
    num_tx: int = 256
    num_rx: int = 4
    num_subc: int = 816
    num_time: int = 8
    subc_per_rbg: int = 48
    num_sum: int = 12
    num_streams: int = 4
    alpha: float = 1e-9


@dataclass
class MethodCfg:
    _target_: str = MISSING
    _name: str = MISSING
    _group: str = "method"


@dataclass
class TensorRingSVDCompressionCfg(MethodCfg):
    _target_: str = "src.methods.TensorRingSVDCompression"
    _name: str = "tensor_ring_svd"
    mode_order: Tuple[int, ...] = (0, 2, 3, 1, 4)
    tr_ranks: Tuple[int, ...] = (1, 2, 4, 4, 8, 1)
    start_mode: int = 0
    svd_method: str = "truncated_svd"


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
class Config:
    defaults: List[Any] = field(default_factory=lambda: [
        {"task": "compress"},
        {"data": "simulink"},
        {"method": "tensor_ring_svd"},
        {"reconstructor": "exact_tnc"},
        "_self_",
    ])

    exp: str = "manual"
    task: TaskCfg = MISSING
    data: DataCfg = MISSING
    method: MethodCfg = MISSING
    reconstructor: ReconstructorCfg = MISSING

    hydra: HydraConf = field(default_factory=lambda: HydraConf(
        run=RunDir(dir="experiments/${exp}/runs/${now:%Y-%m-%d_%H-%M-%S}"),
        sweep=SweepDir(
            dir="experiments/${exp}/multirun/${now:%Y-%m-%d_%H-%M-%S}",
            subdir="${hydra.job.num}",
        ),
        output_subdir=".hydra",
        job=JobConf(chdir=False),
    ))


def register_configs():
    cs = ConfigStore.instance()
    cs.store(name="config", node=Config)
    cfg_list = [
        CompressTaskCfg,
        SimulinkDataCfg,
        TensorRingSVDCompressionCfg,
        ExactReconstructorCfg,
    ]
    for cfg in cfg_list:
        cs.store(group=cfg._group, name=cfg._name, node=cfg)
    cs.store(group="reconstructor", name="exact", node=ExactReconstructorCfg)
