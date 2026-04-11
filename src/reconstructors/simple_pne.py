from src.methods.base import BaseMethod
from src.quantization import QuantizationRuntimeConfig, maybe_apply_process_requant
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
        tensor, trace = maybe_apply_process_requant(network, runtime)
        self.last_quant_process = {
            "requantize_count": int(trace.requantize_count),
            "records": trace.records,
            "policy": runtime.requant_policy,
        }
        return tensor
