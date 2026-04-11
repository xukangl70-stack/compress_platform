import numpy as np

from src.data.base import BaseData
from src.methods import TensorRingSVDCompression
from src.quantization import QuantizationSpec, contract_with_requantization, quantize_tensor
from src.reconstructors import ExactTNCReconstructor
from src.tasks.compress import CompressTask
from src.tnc import TensorNetwork, TensorNetworkNode


class TinyComplexData(BaseData):
    def _make_data(self):
        rng = np.random.default_rng(0)
        real = rng.standard_normal((4, 3, 2))
        imag = rng.standard_normal((4, 3, 2))
        return real + 1j * imag


def test_complex_uniform_quantizer_component_mode():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((6, 5)) + 1j * rng.standard_normal((6, 5))
    spec = QuantizationSpec(
        enabled=True,
        bitwidth=6,
        qmin=-31,
        qmax=31,
        scale_strategy="max_abs",
        granularity="per_component",
    )
    result = quantize_tensor(x, spec)

    q = np.asarray(result.quantized)
    assert q.shape == x.shape
    assert np.max(np.real(q)) <= 31 and np.min(np.real(q)) >= -31
    assert np.max(np.imag(q)) <= 31 and np.min(np.imag(q)) >= -31
    assert "scale_real" in result.meta and "scale_imag" in result.meta
    assert result.meta["quant_step_size_real"] > 0


def test_contract_with_requantization_counts_steps():
    a = TensorNetworkNode("a", np.ones((2, 3)), ("i", "j"))
    b = TensorNetworkNode("b", np.ones((3, 4)), ("j", "k"))
    c = TensorNetworkNode("c", np.ones((4, 5)), ("k", "l"))
    network = TensorNetwork(nodes=(a, b, c), output_indices=("i", "l"))
    spec = QuantizationSpec(enabled=True, bitwidth=6, qmin=-31, qmax=31, granularity="per_component")

    _, trace = contract_with_requantization(network, spec=spec, policy="per_step")
    assert trace.requantize_count == 2
    assert len(trace.records) == 2


def test_source_quant_task_emits_quant_metrics():
    data = TinyComplexData(tensor_name="tiny")
    method = TensorRingSVDCompression(
        mode_order=(0, 1, 2),
        tr_ranks=(1, 2, 2, 1),
        start_mode=0,
        svd_method="truncated_svd",
    )
    reconstructor = ExactTNCReconstructor()
    task = CompressTask(log_level=0)
    task.setup(
        data,
        method,
        reconstructor,
        quant_cfg={
            "enabled": True,
            "mode": "source_quant",
            "input_quant": True,
            "param_quant": False,
            "process_requant": False,
            "output_quant": True,
            "bitwidth": 6,
            "qmin": -31,
            "qmax": 31,
            "scale_strategy": "max_abs",
            "granularity": "per_component",
            "requant_policy": "none",
            "input_granularity": "per_component",
            "output_granularity": "per_component",
        },
    )
    result = task.run()
    assert result.eval["quant_enabled"] is True
    assert "nmse_float_ref" in result.eval
    assert "nmse_quant_ref" in result.eval
    assert "effective_storage_bits" in result.eval
