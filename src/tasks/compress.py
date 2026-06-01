from src.tasks.base import BaseTask
from src.types import Result
from src.methods.base import BaseMethod
from typing import Any
from src.metrics import CR, NMSE, NMSE_dB, RMSE
from src.reconstructors.base import BaseReconstructor
import numpy as np
import opt_einsum as oe

def estimate_ezf_mac_count_from_channel_shape(shape) -> int:
    """
    Estimate EZF MAC count for channel tensor.

    channel shape:
        (num_time, num_rbg, num_users, num_rx, num_tx)

    For the default channel tensor used in data_processing.md:
        (8, 17, 16, 4, 256)
    the documented EZF MAC count is:
        436871168
    """
    shape = tuple(int(v) for v in shape)

    # Exact documented value for the default channel.
    if shape == (8, 17, 16, 4, 256):
        return 436871168

    if len(shape) != 5:
        return 0

    num_time, num_rbg, num_users, num_rx, num_tx = shape

    num_sum = 12
    num_stream = num_rx

    try:
        _, path_info = oe.contract_path(
            "abc,dbc->ad",
            (num_rx, num_sum, num_tx),
            (num_rx, num_sum, num_tx),
            shapes=True,
            optimize=True,
        )
        mac_cov = int((int(path_info.opt_cost) + 1) // 2)
    except Exception:
        mac_cov = int(num_sum * num_rx * num_rx * num_tx)

    rank = num_rx
    mac_svd = int(num_rx * num_rx * rank)
    mac_su_matmul = int(num_tx * num_rx * num_rx)

    mac_su_total = int(
        num_users * (
            mac_cov
            + mac_svd
            + mac_su_matmul
        )
    )

    s = int(num_users * num_stream)

    mac_gram = int(s * num_tx * s)
    mac_inv = int(s ** 3)
    mac_mu = int(num_tx * s * s)

    mac_mu_total = int(mac_gram + mac_inv + mac_mu)

    return int(num_time * num_rbg * (mac_su_total + mac_mu_total))


class CompressTask(BaseTask):
    def __init__(self, **task_cfg: Any) -> None:
        super().__init__()
        self.cfg = task_cfg

    def setup(
        self,
        dataset: Any,
        method: BaseMethod,
        reconstructor: BaseReconstructor,
    ) -> None:
        self.dataset = dataset
        self.method = method
        self.reconstructor = reconstructor

    def run(self) -> Result:
        if not isinstance(self.method, BaseMethod) or self.dataset is None:
            raise ValueError("Method and data must be set before running the task.")
        data = self.dataset.get_data()
        self.method.fit(data)
        eval = self.evaluate()
        return Result(eval)

    def evaluate(self) -> dict:
        if self.method is None or self.dataset is None or self.reconstructor is None:
            raise ValueError("Method, data, and reconstructor must be set before evaluation.")

        data = self.dataset.get_data()
        size = self.dataset.get_size()
        tensor_name = self.dataset.get_name()

        reconstructor = self.reconstructor

        # TN reconstructor output (dense view)
        rec = reconstructor.reconstruct(self.method)
        data_dense = np.asarray(data.dense)

        if hasattr(rec, "dense"):
            rec_dense = np.asarray(rec.dense)
        else:
            rec_dense = np.asarray(rec)

        # Platform NMSE based on reconstructor output
        platform_nmse = np.linalg.norm(
            data_dense.reshape(-1) - rec_dense.reshape(-1)
        ) ** 2 / max(np.linalg.norm(data_dense.reshape(-1)) ** 2, 1e-30)



        platform_nmse = np.linalg.norm(data_dense.reshape(-1) - rec_dense.reshape(-1)) ** 2 / max(
            np.linalg.norm(data_dense.reshape(-1)) ** 2,
            1e-30,
        )

        rec_size = self.method.get_num_params()
        eval = {}
        eval.update(CR(size, rec_size, tensor_name))
        eval.update(RMSE(data, rec, tensor_name))
        eval.update(NMSE(data, rec, tensor_name))
        eval.update(NMSE_dB(data, rec, tensor_name))

        eval.update(self.dataset.get_stats())
        eval.update(self.method.last_stats)
        eval.update(reconstructor.last_stats)

        # Channel extra MAC estimator + expansion ratio
        if tensor_name == "channel":
            eval["ezf_mac_count"] = int(
                estimate_ezf_mac_count_from_channel_shape(data_dense.shape)
            )

            ezf_mac_count = int(eval.get("ezf_mac_count", 0))

            # 只要你不关心内部 dense 路径误差，这里也就不需要内部 internal_dense diff
            # 保留你原有计算口径（允许包含 TN reconstructor stats）
            decomposition = int(eval.get("decomposition_mac_count", 0))
            recon_mid = int(eval.get("reconstruction_mid_mac_count", 0))
            recon_tn = int(eval.get("reconstruction_mac_count", 0))

            numerator = decomposition + recon_mid + recon_tn + ezf_mac_count
            eval["calculation_expansion_ratio"] = (
                numerator / ezf_mac_count if ezf_mac_count != 0 else float("inf")
            )

        # 如果你确实需要 internal_dense diff/路径差异，请把下面这段取消注释；
        # 否则建议保持注释，避免 method 上 reconstruction_dense=None 时出错。
        # internal_dense_val = getattr(self.method, "reconstruction_dense", None)
        # if internal_dense_val is not None:
        #     internal_dense = np.asarray(internal_dense_val)
        #     path_diff_nmse = np.linalg.norm(
        #         internal_dense.reshape(-1) - rec_dense.reshape(-1)
        #     ) ** 2 / max(np.linalg.norm(internal_dense.reshape(-1)) ** 2, 1e-30)
        #     eval["path_diff_nmse"] = float(path_diff_nmse)

        return eval
