from src.methods.base import BaseMethod
from src.quantization import QuantizationRuntimeConfig, contract_with_requantization
from src.reconstructors.base import BaseReconstructor


class SimplePNETNCReconstructor(BaseReconstructor):
    def get_tensor_network(self, method: BaseMethod):
        network = method.get_tensor_network()
        partition_key = self.cfg.get("partition_key")
        if partition_key is None:
            cut = self.cfg.get("cut")
            if cut is None:
                raise ValueError("SimplePNETNCReconstructor requires `partition_key` or legacy `cut`.")
            partition_key = f"tr_bond_{int(cut)}"

        projector_rank = int(self.cfg["projector_rank"])
        bond_dim = network.get_partition_dim(partition_key)
        if projector_rank >= bond_dim:
            return network

        return network.project_partition(
            partition_key=partition_key,
            projector_rank=projector_rank,
            svd_driver=self.cfg.get("svd_driver", "gesdd"),
        )

    def reconstruct(self, method: BaseMethod):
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
