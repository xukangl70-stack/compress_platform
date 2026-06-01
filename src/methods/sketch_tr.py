from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .sketch_utils import (
    classical_mode_folding,
    classical_mode_unfolding,
    init_cores,
    leverage_probs,
    macs_lstsq,
    mode_unfolding,
    normalize_sketch_size,
    rng_from,
    solve_ls,
)


Sampler = Literal["exact", "leverage", "ksrft", "tensorsketch"]


@dataclass
class TRRun:
    cores: list[np.ndarray]
    errors: list[float]
    macs: dict[str, float]


def reconstruct_tr(cores: list[np.ndarray]) -> np.ndarray:
    n = len(cores)
    shape = tuple(core.shape[1] for core in cores)
    if n == 1:
        return np.trace(cores[0], axis1=0, axis2=2)
    G = subchain_matrix(cores, n - 1)
    X = G @ classical_mode_unfolding(cores[-1], 1).T
    return np.reshape(X, shape, order="F")


def subchain_matrix(cores: list[np.ndarray], mode: int) -> np.ndarray:
    idx = list(range(mode + 1, len(cores))) + list(range(mode))
    M = classical_mode_unfolding(cores[idx[0]], 2).T
    for j in idx[1:]:
        M = M @ classical_mode_unfolding(cores[j], 0)
        r = cores[j].shape[2]
        M = np.reshape(M, (-1, r), order="F")
    r0, _, r1 = cores[mode].shape
    M = np.reshape(M, (r1, M.size // (r0 * r1), r0), order="F")
    return mode_unfolding(M, 1)


def tr_decompose(
    X: np.ndarray,
    ranks,
    method: Sampler = "exact",
    *,
    sketch_size=None,
    init="random",
    maxiters: int = 50,
    tol: float = 1e-3,
    conv_crit: str = "relative_error",
    alpha: float = 0.0,
    rrf_options: dict | None = None,
    random_state=None,
) -> TRRun:
    rng = rng_from(random_state)
    X = np.asarray(X)
    cores, init_macs = init_cores(
        X.shape,
        ranks,
        framework="tr",
        init=init,
        rng=rng,
        X=X,
        rrf_options=rrf_options,
        return_macs=True,
    )
    method = _norm_method(method)
    ranks = np.asarray(ranks, dtype=np.int64)
    col_counts = [int(ranks[k - 1] * ranks[k]) for k in range(X.ndim)]
    sketch_dims = normalize_sketch_size(sketch_size, list(X.shape), col_counts)
    if method == "exact":
        return _with_init_macs(_run_exact(X, cores, maxiters, tol, conv_crit, alpha), init_macs)
    if method == "leverage":
        return _with_init_macs(_run_leverage(X, cores, sketch_dims, rng, maxiters, tol, conv_crit, alpha), init_macs)
    if method == "ksrft":
        return _with_init_macs(_run_ksrft(X, cores, sketch_dims, rng, maxiters, tol, conv_crit, alpha), init_macs)
    if method == "tensorsketch":
        return _with_init_macs(_run_tensorsketch(X, cores, sketch_dims, rng, maxiters, tol, conv_crit, alpha), init_macs)
    raise ValueError(f"Unknown TR method {method!r}")


def _norm_method(method) -> Sampler:
    key = str(method).lower().replace("_", "").replace("-", "").replace(" ", "")
    if key in {"exact"}:
        return "exact"
    if key in {"leverage", "leveragesampling", "sampled"}:
        return "leverage"
    if key in {"ksrft"}:
        return "ksrft"
    if key in {"tensorsketch", "ts"}:
        return "tensorsketch"
    raise ValueError(f"Unknown TR method {method!r}")


def _run_exact(X, cores, maxiters, tol, conv_crit, alpha) -> TRRun:
    errors = []
    lstsq_macs = 0
    build_macs = 0
    old = np.inf
    for _ in range(maxiters):
        for n in range(X.ndim):
            G = subchain_matrix(cores, n)
            build_macs += _tr_subchain_build_macs(X.shape, [core.shape[2] for core in cores], n, G.shape[0])
            B = mode_unfolding(X, n).T
            Zt = solve_ls(G, B, alpha)
            lstsq_macs += macs_lstsq(G.shape[0], G.shape[1], B.shape[1])
            cores[n] = classical_mode_folding(Zt.T, 1, cores[n].shape)
        stop, old = _record_error(X, cores, errors, old, tol, conv_crit)
        if stop:
            break
    return TRRun(cores, errors, _macs_dict(lstsq_macs=lstsq_macs, subchain_build_macs=build_macs))


def _run_leverage(X, cores, sketch_dims, rng, maxiters, tol, conv_crit, alpha) -> TRRun:
    errors = []
    lstsq_macs = 0
    build_macs = 0
    leverage_macs = 0
    rhs_macs = 0
    old = np.inf
    probs = [_tr_core_leverage(c) for c in cores]
    for _ in range(maxiters):
        for n in range(X.ndim):
            J = int(sketch_dims[n])
            samples = np.ones((J, X.ndim), dtype=np.int64)
            for m in range(X.ndim):
                if m == n:
                    continue
                samples[:, m] = rng.choice(X.shape[m], size=J, replace=True, p=probs[m])
            weights = np.ones(J, dtype=float)
            for m in range(X.ndim):
                if m != n:
                    weights /= np.sqrt(np.maximum(probs[m][samples[:, m]], np.finfo(float).tiny))
            weights /= np.sqrt(J)
            G = sampled_subchain_matrix(cores, samples, n) * weights[:, None]
            build_macs += _tr_subchain_build_macs(X.shape, [core.shape[2] for core in cores], n, G.shape[0])
            B = sample_mode_rhs(X, samples, n) * weights[:, None]
            rhs_macs += G.shape[0] * X.shape[n]
            Zt = solve_ls(G, B, alpha)
            lstsq_macs += macs_lstsq(G.shape[0], G.shape[1], B.shape[1])
            cores[n] = classical_mode_folding(Zt.T, 1, cores[n].shape)
            leverage_macs += _tr_leverage_score_macs(X.shape, [core.shape[2] for core in cores], n)
            probs[n] = _tr_core_leverage(cores[n])
        stop, old = _record_error(X, cores, errors, old, tol, conv_crit)
        if stop:
            break
    return TRRun(
        cores,
        errors,
        _macs_dict(
            lstsq_macs=lstsq_macs,
            subchain_build_macs=build_macs,
            leverage_score_macs=leverage_macs,
            rhs_macs=rhs_macs,
        ),
    )


def _run_ksrft(X, cores, sketch_dims, rng, maxiters, tol, conv_crit, alpha) -> TRRun:
    errors = []
    lstsq_macs = 0
    build_macs = 0
    rhs_macs = 0
    old = np.inf
    signs = [rng.choice(np.array([-1.0, 1.0]), size=d) for d in X.shape]
    X_hat = apply_ksrft_tensor(X, signs)
    cores = [apply_ksrft_core(c, signs[i]) for i, c in enumerate(cores)]
    fft_macs = _ksrft_fft_macs(X.shape, [core.shape[2] for core in cores])
    for _ in range(maxiters):
        for n in range(X.ndim):
            J = int(sketch_dims[n])
            samples = uniform_samples(X.shape, n, J, rng)
            G = sampled_subchain_matrix(cores, samples, n)
            build_macs += _tr_subchain_build_macs(X.shape, [core.shape[2] for core in cores], n, G.shape[0])
            B = sample_mode_rhs(X_hat, samples, n)
            rhs_macs += G.shape[0] * X.shape[n]
            Zt = solve_ls(G, B, alpha)
            lstsq_macs += macs_lstsq(G.shape[0], G.shape[1], B.shape[1])
            cores[n] = classical_mode_folding(Zt.T, 1, cores[n].shape)
        stop, old = _record_error(X_hat, cores, errors, old, tol, conv_crit)
        if stop:
            break
    cores = [invert_ksrft_core(c, signs[i]) for i, c in enumerate(cores)]
    return TRRun(
        cores,
        errors,
        _macs_dict(lstsq_macs=lstsq_macs, subchain_build_macs=build_macs, fft_macs=fft_macs, rhs_macs=rhs_macs),
    )


def _run_tensorsketch(X, cores, sketch_dims, rng, maxiters, tol, conv_crit, alpha) -> TRRun:
    errors = []
    lstsq_macs = 0
    build_macs = 0
    rhs_macs = 0
    old = np.inf
    state = _ts_state(X.shape, sketch_dims, rng)
    X_sketches = [tensor_sketch_rhs(X, n, state[n][0], state[n][1], int(sketch_dims[n])) for n in range(X.ndim)]
    core_ffts = _ts_core_ffts(cores, state, sketch_dims)
    fft_macs = _ts_fft_macs(X.shape, [core.shape[2] for core in cores], sketch_dims)
    rhs_macs = sum(int(np.prod(X.shape)) + int(sketch_dims[n]) * X.shape[n] for n in range(X.ndim))
    for _ in range(maxiters):
        for n in range(X.ndim):
            G = tensor_sketch_subchain(core_ffts, n)
            build_macs += _tr_subchain_build_macs(X.shape, [core.shape[2] for core in cores], n, G.shape[0])
            B = X_sketches[n]
            Zt = solve_ls(G, B, alpha)
            lstsq_macs += macs_lstsq(G.shape[0], G.shape[1], B.shape[1])
            cores[n] = classical_mode_folding(Zt.T, 1, cores[n].shape)
            _update_ts_core_ffts(core_ffts, cores, state, sketch_dims, n)
        stop, old = _record_error(X, cores, errors, old, tol, conv_crit)
        if stop:
            break
    return TRRun(
        cores,
        errors,
        _macs_dict(lstsq_macs=lstsq_macs, subchain_build_macs=build_macs, fft_macs=fft_macs, rhs_macs=rhs_macs),
    )


def _macs_dict(
    *,
    lstsq_macs=0,
    subchain_build_macs=0,
    leverage_score_macs=0,
    fft_macs=0,
    rhs_macs=0,
):
    total = int(lstsq_macs + subchain_build_macs + leverage_score_macs + fft_macs + rhs_macs)
    return {
        "estimated_lstsq_macs": float(lstsq_macs),
        "estimated_subchain_build_macs": float(subchain_build_macs),
        "estimated_leverage_score_macs": float(leverage_score_macs),
        "estimated_fft_macs": float(fft_macs),
        "estimated_rhs_macs": float(rhs_macs),
        "estimated_total_macs": float(total),
    }


def _with_init_macs(run: TRRun, init_macs: int) -> TRRun:
    init_macs = int(init_macs)
    run.macs["estimated_init_macs"] = float(init_macs)
    run.macs["estimated_total_macs"] = float(int(run.macs.get("estimated_total_macs", 0)) + init_macs)
    return run


def _tr_core_leverage(core) -> np.ndarray:
    return leverage_probs(classical_mode_unfolding(core, 1))


def sampled_subchain_matrix(cores, samples, n):
    idx = list(range(n + 1, len(cores))) + list(range(n))
    J = samples.shape[0]
    G3 = np.transpose(cores[idx[0]][:, samples[:, idx[0]], :], (0, 2, 1))
    for k in idx[1:]:
        C = np.transpose(cores[k][:, samples[:, k], :], (0, 2, 1))
        G3 = np.einsum("abj,bcj->acj", G3, C)
    G = np.transpose(G3, (2, 1, 0))
    return np.reshape(G, (J, -1), order="F")


def sample_mode_rhs(X, samples, n):
    row_modes = list(range(n + 1, X.ndim)) + list(range(n))
    base = [samples[:, m] for m in row_modes]
    cols = np.arange(X.shape[n])
    out = np.empty((samples.shape[0], X.shape[n]), dtype=X.dtype)
    for c in cols:
        idx = [None] * X.ndim
        idx[n] = np.full(samples.shape[0], c)
        for m in range(X.ndim):
            if m != n:
                idx[m] = samples[:, m]
        out[:, c] = X[tuple(idx)]
    return out


def uniform_samples(shape, n, J, rng):
    samples = np.ones((J, len(shape)), dtype=np.int64)
    for m, dim in enumerate(shape):
        if m != n:
            samples[:, m] = rng.integers(0, dim, size=J)
    return samples


def apply_ksrft_tensor(X, signs):
    Y = np.asarray(X)
    for mode, sign in enumerate(signs):
        shape = [1] * Y.ndim
        shape[mode] = len(sign)
        Y = Y * sign.reshape(shape)
        Y = np.fft.fft(Y, axis=mode) / np.sqrt(len(sign))
    return Y


def apply_ksrft_core(core, sign):
    G = core * sign.reshape(1, -1, 1)
    return np.fft.fft(G, axis=1) / np.sqrt(len(sign))


def invert_ksrft_core(core, sign):
    G = np.fft.ifft(core, axis=1) * np.sqrt(len(sign))
    return G * sign.reshape(1, -1, 1)


def _ts_state(shape, sketch_dims, rng):
    state = []
    for n, J in enumerate(sketch_dims):
        hashes = []
        signs = []
        for dim in shape:
            hashes.append(rng.integers(0, int(J), size=dim))
            signs.append(rng.choice(np.array([-1.0, 1.0]), size=dim))
        state.append((hashes, signs))
    return state


def _countsketch_core(core, hashes, signs, m):
    out = np.zeros((core.shape[0], m, core.shape[2]), dtype=np.result_type(core, complex if np.iscomplexobj(core) else float))
    for i, h in enumerate(hashes):
        out[:, h, :] += signs[i] * core[:, i, :]
    return out


def _ts_core_ffts(cores, state, sketch_dims):
    nmode = len(cores)
    out = [[None for _ in range(nmode)] for _ in range(nmode)]
    for target in range(nmode):
        hashes, signs = state[target]
        m = int(sketch_dims[target])
        for j in range(nmode):
            out[target][j] = np.fft.fft(_countsketch_core(cores[j], hashes[j], signs[j], m), axis=1)
    return out


def _update_ts_core_ffts(core_ffts, cores, state, sketch_dims, updated):
    for target in range(len(cores)):
        hashes, signs = state[target]
        m = int(sketch_dims[target])
        core_ffts[target][updated] = np.fft.fft(
            _countsketch_core(cores[updated], hashes[updated], signs[updated], m), axis=1
        )


def tensor_sketch_subchain(core_ffts, n):
    idx = list(range(n + 1, len(core_ffts))) + list(range(n))
    m = core_ffts[n][idx[0]].shape[1]
    G3 = np.transpose(core_ffts[n][idx[0]], (0, 2, 1))
    for k in idx[1:]:
        C = np.transpose(core_ffts[n][k], (0, 2, 1))
        G3 = np.einsum("abj,bcj->acj", G3, C)
    G3 = np.fft.ifft(G3, axis=2)
    G = np.transpose(G3, (2, 1, 0))
    return np.reshape(G, (m, -1), order="F")


def tensor_sketch_rhs(X, n, hashes, signs, m):
    out = np.zeros((m, X.shape[n]), dtype=X.dtype)
    for idx in np.ndindex(X.shape):
        bucket = 0
        sgn = 1.0
        for j, val in enumerate(idx):
            if j == n:
                continue
            bucket = (bucket + hashes[j][val]) % m
            sgn *= signs[j][val]
        out[bucket, idx[n]] += sgn * X[idx]
    return out


def _record_error(X, cores, errors, old, tol, conv_crit):
    if tol <= 0 or str(conv_crit).lower().replace(" ", "_") not in {"relative_error", "relativeerror"}:
        return False, old
    Y = reconstruct_tr(cores)
    er = float(np.linalg.norm((X - Y).reshape(-1)) / np.linalg.norm(X.reshape(-1)))
    errors.append(er)
    return abs(er - old) < tol, er


def estimate_tr_macs(shape, ranks, method="exact", sketch_size=None, maxiters=1) -> dict[str, float]:
    ranks = np.asarray(ranks, dtype=np.int64)
    cols = [int(ranks[k - 1] * ranks[k]) for k in range(len(shape))]
    sketch = normalize_sketch_size(sketch_size, list(shape), cols)
    method = _norm_method(method)
    exact_ls = 0
    method_ls = 0
    exact_build = 0
    method_build = 0
    leverage_score = 0
    fft_macs = 0
    rhs_macs = 0
    for k in range(len(shape)):
        rows = int(np.prod([shape[j] for j in range(len(shape)) if j != k]))
        sk_rows = int(sketch[k])
        exact_ls += macs_lstsq(rows, cols[k], shape[k])
        exact_build += _tr_subchain_build_macs(shape, ranks, k, rows)

        rows_for_method = rows if method == "exact" else sk_rows
        method_ls += macs_lstsq(rows_for_method, cols[k], shape[k])
        method_build += _tr_subchain_build_macs(shape, ranks, k, rows_for_method)

        if method == "leverage":
            leverage_score += _tr_leverage_score_macs(shape, ranks, k)
            rhs_macs += rows_for_method * shape[k]
        elif method == "ksrft":
            rhs_macs += rows_for_method * shape[k]
        elif method == "tensorsketch":
            rhs_macs += int(np.prod(shape)) + rows_for_method * shape[k]

    if method == "ksrft":
        fft_macs = _ksrft_fft_macs(shape, ranks)
    elif method == "tensorsketch":
        fft_macs = _ts_fft_macs(shape, ranks, sketch)

    exact_total = exact_ls + exact_build
    method_total = method_ls + method_build + leverage_score + fft_macs + rhs_macs
    return {
        "exact_lstsq_macs_per_sweep": float(exact_ls),
        "method_lstsq_macs_per_sweep": float(method_ls),
        "subchain_build_macs_per_sweep": float(method_build),
        "leverage_score_macs_per_sweep": float(leverage_score),
        "fft_macs_per_sweep": float(fft_macs),
        "rhs_macs_per_sweep": float(rhs_macs),
        "method_total_macs_per_sweep": float(method_total),
        "exact_total_macs_per_sweep": float(exact_total),
        "speedup_vs_exact": float(exact_total / method_total) if method_total else np.inf,
        "total_for_maxiters": float(method_total * maxiters),
    }


def _tr_subchain_build_macs(shape, ranks, k, rows):
    idx = list(range(k + 1, len(shape))) + list(range(k))
    if not idx:
        return 0
    macs = 0
    left_rank = int(ranks[idx[0] - 1])
    right_rank = int(ranks[idx[0]])
    for mode in idx[1:]:
        next_rank = int(ranks[mode])
        macs += rows * left_rank * right_rank * next_rank
        right_rank = next_rank
    return int(macs)


def _tr_leverage_score_macs(shape, ranks, updated):
    macs = 0
    for k, dim in enumerate(shape):
        if k == updated:
            continue
        cols = int(ranks[k - 1] * ranks[k])
        macs += dim * cols * cols
    return int(macs)


def _fft1d_macs(length, count):
    if length <= 1:
        return 0
    return int(5 * count * length * np.log2(length))


def _ksrft_fft_macs(shape, ranks):
    total = 0
    dense_size = int(np.prod(shape))
    for mode, dim in enumerate(shape):
        total += _fft1d_macs(dim, dense_size // dim)
        total += _fft1d_macs(dim, int(ranks[mode - 1] * ranks[mode]))
    return int(total)


def _ts_fft_macs(shape, ranks, sketch):
    total = 0
    for target, m in enumerate(sketch):
        for mode, dim in enumerate(shape):
            total += dim * int(ranks[mode - 1] * ranks[mode])
            total += _fft1d_macs(int(m), int(ranks[mode - 1] * ranks[mode]))
        total += _fft1d_macs(int(m), int(np.prod(shape[target])))
    return int(total)
