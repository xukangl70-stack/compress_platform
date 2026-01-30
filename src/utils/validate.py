import numpy as np


def validate_tucker_rank(rank, shape) -> list[int]:
    if rank is None:
        raise ValueError("TuckerCompressionMethod requires 'rank' in config.")
    if isinstance(rank, (int, np.integer)):
        raise ValueError("TuckerCompressionMethod requires 'rank' as a sequence per mode.")
    try:
        ranks = [int(r) for r in rank]
    except (TypeError, ValueError) as exc:
        raise ValueError("TuckerCompressionMethod requires 'rank' as a sequence of positive integers.") from exc
    if len(ranks) != len(shape):
        raise ValueError("TuckerCompressionMethod requires 'rank' length to match tensor order.")
    for mode, (r, dim) in enumerate(zip(ranks, shape)):
        if r <= 0:
            raise ValueError("TuckerCompressionMethod requires all rank values to be positive.")
        if r > dim:
            raise ValueError(f"TuckerCompressionMethod rank at mode {mode} exceeds dimension {dim}.")
    return ranks

def validate_cp_rank(rank) -> int:
    if rank is None:
        raise ValueError("CPCompressionMethod requires 'rank' in config.")
    try:
        rank_int = int(rank)
    except (TypeError, ValueError) as exc:
        raise ValueError("CPCompressionMethod requires 'rank' as a positive integer.") from exc
    if rank_int <= 0:
        raise ValueError("CPCompressionMethod requires 'rank' as a positive integer.")
    return rank_int