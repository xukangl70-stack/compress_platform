from src.reconstructors.base import BaseReconstructor


class ExactTNCReconstructor(BaseReconstructor):
        def reconstruct(self, method):
            """
            Exact tensor-network reconstructor.

            Normal methods:
                reconstruct by contracting method.get_tensor_network().

            RGTN:
                method.get_tensor_network() gives the normalized-space tensor network.
                The correct data-space reconstruction is method.reconstruct().
                but contraction_stats() is still valid for reconstruction MAC stats.
            """
            if (
                    hasattr(method, "reconstruction_dense")
                    and getattr(method, "reconstruction_dense") is not None
                    and hasattr(method, "reconstruct")
            ):
                # Stats from TN contract (for MAC counting)
                network = self.get_tensor_network(method)
                self.last_stats = network.contraction_stats()

                # Values from method-specific reconstruction (data-space correct)
                rec = method.reconstruct()

                # rec may be Tensor or numpy/array-like
                if hasattr(rec, "dense"):
                    return rec

                import numpy as np
                from src.types import Tensor
                rec_arr = np.asarray(rec)
                return Tensor(shape=rec_arr.shape, dense=rec_arr)

            # Fallback: use TN contract directly
            return super().reconstruct(method)
