from dataclasses import dataclass, field
from typing import Any, List, Tuple

from hydra.conf import HydraConf, JobConf, RunDir, SweepDir
from hydra.core.config_store import ConfigStore


@dataclass
class TaskCfg:
    _target_: str = ""
    _name: str = ""
    _group: str = "task"


@dataclass
class CompressTaskCfg(TaskCfg):
    _target_: str = "src.tasks.CompressTask"
    _name: str = "compress"


@dataclass
class DataCfg:
    _target_: str = ""
    _name: str = ""
    _group: str = "data"


@dataclass
class DataConfig(DataCfg):
    _target_: str = "src.data.Data"
    _name: str = "data"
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
    _target_: str = ""
    _name: str = ""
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
class TensorSketchALSCompressionCfg(MethodCfg):
    _target_: str = "src.methods.TensorSketchALSCompression"
    _name: str = "tensor_sketch_als"
    mode_order: Tuple[int, ...] = (0, 2, 3, 1, 4)
    framework: str = "tr"
    sketch_method: str = "tensorsketch"
    ranks: Any = (4, 64, 224, 224, 2)
    sketch_size: Any = 512
    init: str = "random"
    maxiters: int = 20
    tol: float = 1e-3
    conv_crit: str = "relative_error"
    alpha: float = 0.0
    random_state: int | None = 2026
    rrf_options: Any = field(default_factory=lambda: {
        # Used only when init="rrf". Set basis_ranks explicitly to control the
        # per-mode RRF basis size; otherwise it is inferred from ranks.
        "basis_ranks": None,
        "oversamp": 5,
        "epsilon": 0.3,
        "countsketch": False,
        "basis_sketch_size": None,
        "basis_countsketch_size": None,
        "small_maxiters": 0,
    })


@dataclass
class RGTNCompressionCfg(MethodCfg):
    _target_: str = "src.methods.rgtn.RGTNCompression"
    _name: str = "rgtn"

    device: str = "cpu"
    num_nodes: int = 5
    initial_rank: int = 3

    scales: int = 1
    exp_steps: int = 25
    comp_steps: int = 5
    epochs: int = 400
    timeout_per_proposal: float = 0.0

    lambda_re: float = 120.0
    re_target: float = 0.036
    cr_target: float = 0.2
    eps: float = 1e-8

@dataclass
class EntropyTreeHTCompressionCfg(MethodCfg):
    _target_: str = "src.methods.entropy_tree_ht.EntropyTreeHTCompression"
    _name: str = "entropy_tree_ht"

    eps_leaf: float = 1e-2
    eps_int: float = 1e-3
    tree_option: str = "MMI"
    return_reconstruction: bool = True
    verbose: bool = True




@dataclass
class MatrixSVDCompressionCfg(MethodCfg):
    _target_: str = "src.methods.MatrixSVDCompression"
    _name: str = "matrix_svd"
    unfold_axis: int = 4
    rank: int = 96
    svd_method: str = "truncated_svd"


@dataclass
class TensorTrainSVDCompressionCfg(MethodCfg):
    _target_: str = "src.methods.TensorTrainSVDCompression"
    _name: str = "tensor_train_svd"
    mode_order: Tuple[int, ...] = (0, 2, 3, 1, 4)
    tt_ranks: Tuple[int, ...] = (1, 8, 64, 96, 96, 1)
    svd_method: str = "truncated_svd"


@dataclass
class TuckerHOSVDCompressionCfg(MethodCfg):
    _target_: str = "src.methods.TuckerHOSVDCompression"
    _name: str = "tucker_hosvd"
    ranks: Tuple[int, ...] = (8, 17, 16, 4, 96)
    svd_method: str = "truncated_svd"


@dataclass
class ReconstructorCfg:
    _target_: str = ""
    _name: str = ""
    _group: str = "reconstructor"


@dataclass
class ExactReconstructorCfg(ReconstructorCfg):
    _target_: str = "src.reconstructors.ExactTNCReconstructor"
    _name: str = "exact"


@dataclass
class SketchEdgeReconstructorCfg(ExactReconstructorCfg):
    _target_: str = "src.reconstructors.SketchEdgeReconstructor"
    _name: str = "sketch_edge"
    basis: str = "leverage_sketch"
    sketch_ratio: float = 0.9
    sketch_dim: int | None = None
    energy_keep: float | None = 0.9992


@dataclass
class Config:
    defaults: List[Any] = field(default_factory=lambda: [
        "_self_",
        {"task": "compress"},
        {"data": "data"},
        {"method": "tensor_train_svd"},
        {"reconstructor": "exact"},
    ])

    exp: str = "tensor_train"
    task: TaskCfg = field(default_factory=CompressTaskCfg)
    data: DataCfg = field(default_factory=DataConfig)
    method: Any = field(default_factory=MethodCfg)
    reconstructor: Any = field(default_factory=ExactReconstructorCfg)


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
        DataConfig,
        MatrixSVDCompressionCfg,
        TensorRingSVDCompressionCfg,
        TensorSketchALSCompressionCfg,
        TensorTrainSVDCompressionCfg,
        TuckerHOSVDCompressionCfg,
        RGTNCompressionCfg,
        ExactReconstructorCfg,
        SketchEdgeReconstructorCfg,
        EntropyTreeHTCompressionCfg,
    ]
    for cfg in cfg_list:
        cs.store(group=cfg._group, name=cfg._name, node=cfg)
