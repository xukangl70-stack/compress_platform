from src.reconstructors.base import BaseReconstructor


class ExactTNCReconstructor(BaseReconstructor):
    def reconstruct(self, method):
        """
        Exact tensor-network reconstructor.

        Normal methods:
            reconstruct by contracting method.get_tensor_network().

        RGTN:
            method.get_tensor_network() gives the normalized-space tensor network.
            The correct data-space reconstruction is method.reconstruct(),
            but contraction_stats() is still valid for reconstruction MAC stats.
        """

        if (
            hasattr(method, "reconstruction_dense")
            and getattr(method, "reconstruction_dense") is not None
            and hasattr(method, "reconstruct")
        ):
            print("[DEBUG ExactTNCReconstructor] dense special-case taken")
            network = self.get_tensor_network(method)

            # Keep reconstruction MAC / contraction stats.
            self.last_stats = network.contraction_stats()



            # Use RGTN's own data-space reconstruction.
            rec = method.reconstruct()

            # rec 可能是 Tensor，也可能是 numpy.ndarray
            if hasattr(rec, "dense"):
                return rec

            import numpy as np
            from src.types import Tensor

            rec_arr = np.asarray(rec)
            return Tensor(shape=rec_arr.shape, dense=rec_arr)
        print("[DEBUG ExactTNCReconstructor] dense special-case not taken (fallback)")
        return super().reconstruct(method)