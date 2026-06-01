from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def normalize_name(name: str) -> str:
    return str(name).lower().replace("_", "").replace("-", "").replace(" ", "")


def rng_from(random_state=None) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def solve_ls(A: np.ndarray, B: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    if alpha and alpha > 0:
        lhs = A.conj().T @ A + alpha * np.eye(A.shape[1], dtype=A.dtype)
        rhs = A.conj().T @ B
        return np.linalg.solve(lhs, rhs)
    return np.linalg.lstsq(A, B, rcond=None)[0]


def classical_mode_unfolding(X: np.ndarray, mode: int) -> np.ndarray:
    axes = [mode] + [i for i in range(X.ndim) if i != mode]
    return np.reshape(np.transpose(X, axes), (X.shape[mode], -1), order="F")


def classical_mode_folding(Xn: np.ndarray, mode: int, shape: Sequence[int]) -> np.ndarray:
    shape = tuple(int(s) for s in shape)
    axes = [mode] + [i for i in range(len(shape)) if i != mode]
    inv_axes = np.argsort(axes)
    folded = np.reshape(Xn, tuple(shape[i] for i in axes), order="F")
    return np.transpose(folded, inv_axes)


def mode_unfolding(X: np.ndarray, mode: int) -> np.ndarray:
    n = X.ndim
    axes = [mode] + list(range(mode + 1, n)) + list(range(mode))
    return np.reshape(np.transpose(X, axes), (X.shape[mode], -1), order="F")


def all_subs(dims: Sequence[int]) -> np.ndarray:
    dims = tuple(int(d) for d in dims)
    if len(dims) == 0:
        return np.zeros((1, 0), dtype=np.int64)
    grids = np.indices(dims, sparse=False)
    return np.stack([g.reshape(-1, order="F") for g in grids], axis=1)


def orth_basis(A: np.ndarray) -> np.ndarray:
    if A.size == 0:
        return np.zeros((A.shape[0], 0), dtype=A.dtype)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    if s.size == 0:
        return U[:, :0]
    tol = max(A.shape) * np.finfo(float).eps * float(np.max(s))
    rank = int(np.sum(s > tol))
    return U[:, :rank]


def leverage_probs(A: np.ndarray, fallback_rows: int | None = None) -> np.ndarray:
    U = orth_basis(A)
    rows = A.shape[0] if fallback_rows is None else fallback_rows
    if U.shape[1] == 0:
        return np.full(rows, 1.0 / rows)
    p = np.sum(np.abs(U) ** 2, axis=1) / U.shape[1]
    s = float(np.sum(p))
    if not np.isfinite(s) or s <= 0:
        return np.full(rows, 1.0 / rows)
    return np.real(p / s)


def normalize_sketch_size(sketch_size, shape: Sequence[int], cols_per_update: Sequence[int] | None = None) -> np.ndarray:
    n = len(shape)
    if sketch_size is None or normalize_name(sketch_size) == "auto":
        dims = []
        for k in range(n):
            full_rows = math.prod(shape[:k] + shape[k + 1 :])
            cols = cols_per_update[k] if cols_per_update is not None else 1
            dims.append(max(1, min(full_rows, max(8, 4 * int(cols)))))
        return np.asarray(dims, dtype=np.int64)
    if np.isscalar(sketch_size):
        return np.full(n, int(sketch_size), dtype=np.int64)
    arr = np.asarray(sketch_size, dtype=np.int64).reshape(-1)
    if arr.size != n:
        raise ValueError(f"sketch_size list must have length {n}, got {arr.size}")
    if np.any(arr < 1):
        raise ValueError("sketch_size must be positive")
    return arr


def countsketch_vector(vec: np.ndarray, hashes: np.ndarray, signs: np.ndarray, m: int) -> np.ndarray:
    out = np.zeros(m, dtype=np.result_type(vec, signs))
    np.add.at(out, hashes, signs * vec)
    return out


def macs_lstsq(rows: int, cols: int, rhs_cols: int) -> int:
    return int(rows * cols * cols + rows * cols * rhs_cols)


def randn_like_complex(prototype: np.ndarray, shape, rng: np.random.Generator) -> np.ndarray:
    if np.iscomplexobj(prototype):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    return rng.standard_normal(shape)


def init_tr_random(shape, ranks, rng=None, complex_valued=False) -> list[np.ndarray]:
    rng = rng_from(rng)
    ranks = np.asarray(ranks, dtype=np.int64)
    n = len(shape)
    if ranks.size != n:
        raise ValueError("TR ranks must have one entry per tensor mode")
    cores = []
    for k in range(n):
        r0 = int(ranks[k - 1])
        r1 = int(ranks[k])
        dims = (r0, int(shape[k]), r1)
        if complex_valued:
            core = (rng.standard_normal(dims) + 1j * rng.standard_normal(dims)) / np.sqrt(2)
        else:
            core = rng.standard_normal(dims)
        cores.append(core)
    return cores


def init_cores(
    shape,
    ranks,
    *,
    framework: str,
    init="random",
    rng=None,
    X: np.ndarray | None = None,
    complex_valued: bool | None = None,
    rrf_options: dict | None = None,
    return_macs: bool = False,
):
    """Initialize TR/FCTN cores.

    ``init="rrf"`` needs a dense tensor ``X`` and is intentionally disabled for
    tensor-network-only inputs.
    """

    rng = rng_from(rng)
    if isinstance(init, (list, tuple)):
        cores = [np.array(c, copy=True) for c in init]
        return (cores, 0) if return_macs else cores

    key = normalize_name(init)
    if complex_valued is None:
        complex_valued = X is not None and np.iscomplexobj(X)
    fw = normalize_name(framework)

    if key in {"random", "randn"}:
        if fw in {"tr", "tensorring", "tensor_ring"}:
            cores = init_tr_random(shape, ranks, rng, complex_valued)
            return (cores, 0) if return_macs else cores
        if fw in {"fctn", "fullyconnectedtensornetwork"}:
            from .sketch_fctn import init_fctn_random

            cores, _ = init_fctn_random(shape, ranks, rng, complex_valued)
            return (cores, 0) if return_macs else cores
        raise ValueError(f"Unknown framework {framework!r}")

    if key == "rrf":
        if X is None:
            raise ValueError('RRF initialization requires dense tensor input "X"')
        opts = normalize_rrf_options(rrf_options)
        if fw in {"tr", "tensorring", "tensor_ring"}:
            cores, macs = init_tr_rrf(X, ranks, rng=rng, return_macs=True, **opts)
            return (cores, macs) if return_macs else cores
        if fw in {"fctn", "fullyconnectedtensornetwork"}:
            cores, macs = init_fctn_rrf(X, ranks, rng=rng, return_macs=True, **opts)
            return (cores, macs) if return_macs else cores
        raise ValueError(f"Unknown framework {framework!r}")

    raise ValueError('init must be "random", "randn", "rrf", or a list of cores')


def normalize_rrf_options(rrf_options: dict | None) -> dict:
    if rrf_options is None:
        return {}
    opts = dict(rrf_options)
    aliases = {
        "sketch_size": "basis_sketch_size",
        "countsketch_size": "basis_countsketch_size",
    }
    for old, new in aliases.items():
        if old not in opts:
            continue
        if new in opts:
            raise ValueError(f'Use only "{new}" for RRF options; do not also pass "{old}".')
        opts[new] = opts.pop(old)
    return opts


def countsketch_columns(X: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    rows, cols = X.shape
    hashes = rng.integers(0, m, size=cols)
    signs = rng.choice(np.array([-1.0, 1.0]), size=cols)
    Y = np.zeros((rows, m), dtype=X.dtype)
    for j in range(cols):
        Y[:, hashes[j]] += signs[j] * X[:, j]
    return Y


def _rrf_basis_macs(
    X: np.ndarray,
    mode: int,
    target_rank: int,
    *,
    oversamp: int = 5,
    epsilon: float = 0.3,
    countsketch: bool = False,
    sketch_size: int | None = None,
    countsketch_size: int | None = None,
) -> int:
    rows = int(X.shape[mode])
    cols = int(np.prod([X.shape[j] for j in range(X.ndim) if j != mode]))
    target_rank = min(int(round(target_rank)), rows, cols)
    if target_rank <= 0 or target_rank == rows:
        return 0

    if sketch_size is None and countsketch:
        sketch_width = min(cols, max(target_rank, int(np.floor(target_rank / epsilon))))
    elif sketch_size is None:
        sketch_width = min(cols, max(target_rank, target_rank + int(oversamp)))
    else:
        sketch_width = min(cols, max(target_rank, int(round(sketch_size))))

    if countsketch:
        if countsketch_size is None:
            cs_width = min(cols, sketch_width + target_rank * target_rank)
        else:
            cs_width = min(cols, max(sketch_width, int(round(countsketch_size))))
        return int(rows * cols + rows * cs_width * sketch_width + rows * sketch_width * target_rank)

    return int(rows * cols * sketch_width + rows * sketch_width * target_rank)


def _rrf_bases_macs(
    X: np.ndarray,
    basis_ranks: Sequence[int],
    *,
    oversamp: int = 5,
    epsilon: float = 0.3,
    countsketch: bool = False,
    basis_sketch_size: int | None = None,
    basis_countsketch_size: int | None = None,
) -> int:
    macs = 0
    for mode, rank in enumerate(basis_ranks):
        macs += _rrf_basis_macs(
            X,
            mode,
            int(rank),
            oversamp=oversamp,
            epsilon=epsilon,
            countsketch=countsketch,
            sketch_size=basis_sketch_size,
            countsketch_size=basis_countsketch_size,
        )
    return int(macs)


def _tucker_projection_macs(X: np.ndarray, basis_ranks: Sequence[int]) -> int:
    macs = 0
    current_shape = list(X.shape)
    for mode, factor_rank in enumerate(basis_ranks):
        macs += int(np.prod(current_shape) * int(factor_rank))
        current_shape[mode] = int(factor_rank)
    return int(macs)


def complete_basis(U: np.ndarray, rows: int, target_rank: int, prototype: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if U.shape[1] < target_rank:
        extra = randn_like_complex(prototype, (rows, target_rank - U.shape[1]), rng)
        U, _ = np.linalg.qr(np.concatenate([U, extra], axis=1), mode="reduced")
    return U[:, :target_rank]


def rrf_mode_basis(
    X: np.ndarray,
    mode: int,
    target_rank: int,
    *,
    rng: np.random.Generator,
    oversamp: int = 5,
    epsilon: float = 0.3,
    countsketch: bool = False,
    sketch_size: int | None = None,
    countsketch_size: int | None = None,
) -> np.ndarray:
    """Randomized range-finder basis for one tensor mode.

    By default this is the standard Gaussian RRF ``QR(X_(n) @ Omega)``.  Set
    ``countsketch=True`` to use the MATLAB-compatible CountSketch precompression
    followed by a Gaussian embedding and SVD.
    """

    Xn = classical_mode_unfolding(X, mode)
    rows, cols = Xn.shape
    target_rank = min(int(round(target_rank)), rows, cols)
    if target_rank <= 0:
        return np.zeros((rows, 0), dtype=Xn.dtype)
    if target_rank == rows:
        return np.eye(rows, dtype=Xn.dtype)

    if sketch_size is None and countsketch:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive for CountSketch RRF")
        sketch_width = min(cols, max(target_rank, int(np.floor(target_rank / epsilon))))
    elif sketch_size is None:
        sketch_width = min(cols, max(target_rank, target_rank + int(oversamp)))
    else:
        sketch_width = min(cols, max(target_rank, int(round(sketch_size))))

    if countsketch:
        if countsketch_size is None:
            cs_width = min(cols, sketch_width + target_rank * target_rank)
        else:
            cs_width = min(cols, max(sketch_width, int(round(countsketch_size))))
        XT = countsketch_columns(Xn, cs_width, rng)
        omega = randn_like_complex(Xn, (cs_width, sketch_width), rng) / np.sqrt(sketch_width)
        U, _, _ = np.linalg.svd(XT @ omega, full_matrices=False)
        return complete_basis(U, rows, target_rank, Xn, rng)

    omega = randn_like_complex(Xn, (cols, sketch_width), rng) / np.sqrt(sketch_width)
    Q, _ = np.linalg.qr(Xn @ omega, mode="reduced")
    return complete_basis(Q, rows, target_rank, Xn, rng)


def mode_multiply(X: np.ndarray, A: np.ndarray, mode: int) -> np.ndarray:
    Xn = classical_mode_unfolding(X, mode)
    Yn = A @ Xn
    shape = list(X.shape)
    shape[mode] = A.shape[0]
    return classical_mode_folding(Yn, mode, shape)


def rrf_bases(
    X: np.ndarray,
    basis_ranks: Sequence[int],
    *,
    rng: np.random.Generator,
    oversamp: int = 5,
    epsilon: float = 0.3,
    countsketch: bool = False,
    basis_sketch_size: int | None = None,
    basis_countsketch_size: int | None = None,
) -> list[np.ndarray]:
    if len(basis_ranks) != X.ndim:
        raise ValueError("basis_ranks must have one entry per tensor mode")
    return [
        rrf_mode_basis(
            X,
            mode,
            int(basis_ranks[mode]),
            rng=rng,
            oversamp=oversamp,
            epsilon=epsilon,
            countsketch=countsketch,
            sketch_size=basis_sketch_size,
            countsketch_size=basis_countsketch_size,
        )
        for mode in range(X.ndim)
    ]


def init_tr_rrf(
    X: np.ndarray,
    ranks,
    rng=None,
    *,
    basis_ranks=None,
    oversamp: int = 5,
    epsilon: float = 0.3,
    countsketch: bool = False,
    basis_sketch_size: int | None = None,
    basis_countsketch_size: int | None = None,
    small_maxiters: int = 0,
    return_macs: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], int]:
    rng = rng_from(rng)
    ranks = np.asarray(ranks, dtype=np.int64)
    shape = np.asarray(X.shape, dtype=np.int64)
    if basis_ranks is None:
        prev = np.concatenate([[ranks[-1]], ranks[:-1]])
        basis_ranks = np.minimum(shape, np.maximum(ranks + oversamp, 2 * prev * ranks))
    else:
        basis_ranks = np.minimum(shape, np.asarray(basis_ranks, dtype=np.int64))
    U = rrf_bases(
        X,
        basis_ranks,
        rng=rng,
        oversamp=oversamp,
        epsilon=epsilon,
        countsketch=countsketch,
        basis_sketch_size=basis_sketch_size,
        basis_countsketch_size=basis_countsketch_size,
    )
    macs = _rrf_bases_macs(
        X,
        basis_ranks,
        oversamp=oversamp,
        epsilon=epsilon,
        countsketch=countsketch,
        basis_sketch_size=basis_sketch_size,
        basis_countsketch_size=basis_countsketch_size,
    )
    small_shape = tuple(int(factor.shape[1]) for factor in U)
    small = init_tr_random(small_shape, ranks, rng, np.iscomplexobj(X))
    if small_maxiters > 0:
        from .sketch_tr import _run_exact

        Y = X
        for mode, factor in enumerate(U):
            Y = mode_multiply(Y, factor.conj().T, mode)
        macs += _tucker_projection_macs(X, basis_ranks)
        small_run = _run_exact(Y, small, small_maxiters, 0, "none", 0.0)
        small = small_run.cores
        macs += int(small_run.macs.get("estimated_total_macs", small_run.macs.get("estimated_lstsq_macs", 0)))
    macs += lift_tr_cores_by_factors_macs(small, U)
    lifted = lift_tr_cores_by_factors(small, U)
    return (lifted, int(macs)) if return_macs else lifted


def lift_tr_cores_by_factors(small_cores, factors):
    cores = []
    for n, G in enumerate(small_cores):
        r0, q, r1 = G.shape
        if factors[n].shape[1] != q:
            raise ValueError(f"Factor {n} has {factors[n].shape[1]} columns but core physical size is {q}")
        Gm = np.reshape(np.transpose(G, (1, 0, 2)), (q, -1), order="F")
        lifted = factors[n] @ Gm
        cores.append(np.transpose(np.reshape(lifted, (factors[n].shape[0], r0, r1), order="F"), (1, 0, 2)))
    return cores


def lift_tr_cores_by_factors_macs(small_cores, factors) -> int:
    macs = 0
    for n, G in enumerate(small_cores):
        r0, q, r1 = G.shape
        macs += int(factors[n].shape[0] * q * r0 * r1)
    return int(macs)


def init_fctn_rrf(
    X: np.ndarray,
    ranks,
    rng=None,
    *,
    basis_ranks=None,
    oversamp: int = 5,
    epsilon: float = 0.3,
    countsketch: bool = False,
    basis_sketch_size: int | None = None,
    basis_countsketch_size: int | None = None,
    small_maxiters: int = 0,
    return_macs: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], int]:
    rng = rng_from(rng)
    from .sketch_fctn import _run_exact, init_fctn_random, rank_matrix

    R = rank_matrix(ranks, X.ndim)
    shape = np.asarray(X.shape, dtype=np.int64)
    if basis_ranks is None:
        basis_ranks = []
        for k in range(X.ndim):
            incident = np.concatenate([R[k, :k], R[k, k + 1 :]])
            basis_ranks.append(min(shape[k], max(int(np.max(incident)) + oversamp, 2 * int(np.prod(incident)))))
        basis_ranks = np.asarray(basis_ranks, dtype=np.int64)
    else:
        basis_ranks = np.minimum(shape, np.asarray(basis_ranks, dtype=np.int64))
    U = rrf_bases(
        X,
        basis_ranks,
        rng=rng,
        oversamp=oversamp,
        epsilon=epsilon,
        countsketch=countsketch,
        basis_sketch_size=basis_sketch_size,
        basis_countsketch_size=basis_countsketch_size,
    )
    macs = _rrf_bases_macs(
        X,
        basis_ranks,
        oversamp=oversamp,
        epsilon=epsilon,
        countsketch=countsketch,
        basis_sketch_size=basis_sketch_size,
        basis_countsketch_size=basis_countsketch_size,
    )
    small_shape = tuple(int(factor.shape[1]) for factor in U)
    small, _ = init_fctn_random(small_shape, R, rng, np.iscomplexobj(X))
    if small_maxiters > 0:
        Y = X
        for mode, factor in enumerate(U):
            Y = mode_multiply(Y, factor.conj().T, mode)
        macs += _tucker_projection_macs(X, basis_ranks)
        small_run = _run_exact(Y, small, R, small_maxiters, 0, "none", 0.0)
        small = small_run.cores
        macs += int(small_run.macs.get("estimated_total_macs", small_run.macs.get("estimated_lstsq_macs", 0)))
    macs += lift_fctn_cores_by_factors_macs(small, U)
    lifted = lift_fctn_cores_by_factors(small, U)
    return (lifted, int(macs)) if return_macs else lifted


def lift_fctn_cores_by_factors(small_cores, factors):
    cores = []
    for k, G in enumerate(small_cores):
        if factors[k].shape[1] != G.shape[k]:
            raise ValueError(f"Factor {k} has {factors[k].shape[1]} columns but core physical size is {G.shape[k]}")
        dims = list(G.shape)
        dims[k] = factors[k].shape[0]
        Gk = factors[k] @ classical_mode_unfolding(G, k)
        cores.append(classical_mode_folding(Gk, k, dims))
    return cores


def lift_fctn_cores_by_factors_macs(small_cores, factors) -> int:
    macs = 0
    for k, G in enumerate(small_cores):
        macs += int(factors[k].shape[0] * G.shape[k] * (G.size // G.shape[k]))
    return int(macs)
