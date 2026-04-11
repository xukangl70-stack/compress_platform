from src.reconstructors.base import BaseReconstructor
from src.quantization import QuantizationRuntimeConfig, maybe_apply_process_requant


class ExactTNCReconstructor(BaseReconstructor):
    def reconstruct(self, method):
        network = self.get_tensor_network(method)
        runtime = QuantizationRuntimeConfig(**self.quant_cfg) if self.quant_cfg else QuantizationRuntimeConfig()
        tensor, trace = maybe_apply_process_requant(network, runtime)
        self.last_quant_process = {
            "requantize_count": int(trace.requantize_count),
            "records": trace.records,
            "policy": runtime.requant_policy,
        }
        return tensor
