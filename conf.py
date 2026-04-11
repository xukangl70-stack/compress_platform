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
    path: str = "data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat"
    cache_path: str = "data/preprocessed_tensors.npz"
    use_cache: bool = False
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
    weights_var: str = "deprecated"
    channel_var: str = "deprecated"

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
    quant: dict = field(default_factory=dict)


@dataclass
class TensorRingSVDCompressionCfg(MethodCfg):
    _target_: str = "src.methods.TensorRingSVDCompression"
    _name: str = "tensor_ring_svd"
    mode_order: Tuple[int, ...] = (0, 1, 2, 3, 4)
    tr_ranks: Tuple[int, ...] = (2, 4, 4, 4, 4, 2)
    start_mode: int = 0
    svd_method: str = "truncated_svd"
    note: str = "Tensor Ring SVD (TensorLy backend, no flip-sign)"
    quant: dict = field(default_factory=dict)


@dataclass
class TuckerCompressionCfg(MethodCfg):
    _target_: str = "src.methods.TuckerCompression"
    _name: str = "tucker"
    ranks: Tuple[int, ...] = (4, 8, 8, 4, 8)
    init: str = "svd"
    n_iter_max: int = 50
    tol: float = 1e-5
    quant: dict = field(default_factory=dict)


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
    quant: dict = field(default_factory=dict)


@dataclass
class PNEReconstructorCfg(ReconstructorCfg):
    _target_: str = "src.reconstructors.PNETNCReconstructor"
    _name: str = "pne_tnc"
    partition_key: str = "tr_bond_3"
    partition_keys: Tuple[str, ...] = ()
    projector_rank: int = 128
    projector_ranks: Tuple[int, ...] = ()
    expansion: str = "combinatorial"
    include_residue: bool = False
    weight_passing_alpha: float = 0.8
    weight_passing_max_iters: int = 20
    weight_passing_tol: float = 1e-8
    svd_driver: str = "gesdd"
    quant: dict = field(default_factory=dict)


@dataclass
class SimplePNEReconstructorCfg(ReconstructorCfg):
    _target_: str = "src.reconstructors.SimplePNETNCReconstructor"
    _name: str = "simple_pne"
    partition_key: str = "tr_bond_3"
    projector_rank: int = 128
    svd_driver: str = "gesdd"
    quant: dict = field(default_factory=dict)


@dataclass
class SketchTNCReconstructorCfg(ReconstructorCfg):
    _target_: str = "src.reconstructors.SketchTNCReconstructor"
    _name: str = "sketch_tnc"
    enabled: bool = False
    block_labels: int = 0
    chunk_size: int = 1
    optimize: str = "greedy"
    seed: int = 0
    rank_policy: str = "fixed"
    leaf_tol: float = 1e-3
    merge_tol: float = 5e-3
    tol_schedule: str = "flat"
    tol_depth_decay: float = 1.5
    tol_open_power: float = 0.5
    target_rank: int = 4
    max_rank: int = 16
    randomized: bool = False
    oversample: int = 4
    n_power_iter: int = 1
    selective_threshold: int = 0
    compress_min_rank_product: int = 4
    compress_max_exact_size: int = 256
    compress_min_saving_ratio: float = 0.1
    implicit_merge_sketch: bool = False
    adaptive_refine: bool = False
    refine_tol: float = 1e-3
    max_refine_steps: int = 0
    rank_growth_factor: int = 2
    cache_enabled: bool = True
    quant: dict = field(default_factory=dict)


@dataclass
class QuantCfg:
    enabled: bool = False
    mode: str = "source_quant"
    bitwidth: int = 6
    signed: bool = True
    codebook: str = "symmetric"
    qmin: int = -31
    qmax: int = 31
    scale_strategy: str = "max_abs"
    granularity: str = "per_component"
    percentile: float = 0.999
    std_factor: float = 3.0
    mode_axis: int = -1
    input_quant: bool = True
    param_quant: bool = False
    process_requant: bool = False
    output_quant: bool = True
    requant_policy: str = "none"
    log_process: bool = True
    input_granularity: str = "per_component"
    param_granularity: str = "per_core"
    process_granularity: str = "per_component"
    output_granularity: str = "per_component"
    round_mode: str = "round"
    clip_mode: str = "clip"
    dequant_mode: str = "scale"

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
    task: TaskCfg = MISSING
    data: DataCfg = MISSING
    method: MethodCfg = MISSING
    reconstructor: ReconstructorCfg = MISSING
    quant: QuantCfg = field(default_factory=QuantCfg)
    
    hydra: HydraConf = field(default_factory=lambda: HydraConf(
        run=RunDir(dir="outputs/${exp}/${now:%Y-%m-%d_%H-%M-%S}"),
        sweep=SweepDir(
            dir="multirun/${exp}/${now:%Y-%m-%d_%H-%M-%S}",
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
                TensorRingSVDCompressionCfg,
                TuckerCompressionCfg,
                ExactReconstructorCfg,
                PNEReconstructorCfg,
                SimplePNEReconstructorCfg,
                SketchTNCReconstructorCfg]
    for cfg in Cfg_list:
        cs.store(group=cfg._group, name=cfg._name, node=cfg)
    cs.store(group="reconstructor", name="exact", node=ExactReconstructorCfg)
    cs.store(group="reconstructor", name="pne", node=PNEReconstructorCfg)
    cs.store(group="reconstructor", name="simple_pne", node=SimplePNEReconstructorCfg)
    cs.store(group="reconstructor", name="sketch", node=SketchTNCReconstructorCfg)
