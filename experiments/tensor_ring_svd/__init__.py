from experiments.registry import register_experiment
from experiments.tensor_ring_svd.scripts.run import TensorRingSVDExperiment


register_experiment(TensorRingSVDExperiment())
