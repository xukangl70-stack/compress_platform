from src.methods.base import BaseMethod
from src.reconstructors.base import BaseReconstructor


class SimpleSVDReconstructor(BaseReconstructor):
    def get_tensor_network(self, method: BaseMethod):
        network = method.get_tensor_network()
        partition_key = self.cfg.get("partition_key")
        if partition_key is None:
            cut = self.cfg.get("cut")
            if cut is None:
                raise ValueError("SimpleSVDReconstructor requires `partition_key` or legacy `cut`.")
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
        return network.contract()
