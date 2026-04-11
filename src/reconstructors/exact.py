from src.reconstructors.base import BaseReconstructor
from src.quantization import QuantizationRuntimeConfig, contract_with_requantization


class ExactTNCReconstructor(BaseReconstructor):
    def reconstruct(self, method):
        network = self.get_tensor_network(method)
        runtime = QuantizationRuntimeConfig(**self.quant_cfg) if self.quant_cfg else QuantizationRuntimeConfig()
        if not runtime.enabled or not runtime.process_requant or runtime.requant_policy == "none":
            self.last_quant_process = {"requantize_count": 0, "records": []}
            return network.contract()

        spec = runtime.build_spec(granularity=runtime.process_granularity)
        tensor, trace = contract_with_requantization(
            network,
            spec=spec,
            policy=runtime.requant_policy,
        )
        self.last_quant_process = {
            "requantize_count": int(trace.requantize_count),
            "records": trace.records,
            "policy": runtime.requant_policy,
        }
        return tensor
