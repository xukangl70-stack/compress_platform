from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import opt_einsum as oe

from .sketch_utils import (
    all_subs,
    classical_mode_folding,
    classical_mode_unfolding,
    countsketch_vector,
    init_cores,
    leverage_probs,
    macs_lstsq,
    normalize_sketch_size,
    rng_from,
    solve_ls,
)


FCTNMethod = Literal["exact", "leverage", "ksrft", "tensorsketch"]


@dataclass
class FCTNRun:
    cores: list[np.ndarray]
    errors: list[float]
    macs: dict[str, float]


def rank_matrix(ranks, n: int) -> np.ndarray:
    if np.isscalar(ranks):
        R = np.ones((n, n), dtype=np.int64)
        for i in range(n):
            for j in range(i + 1, n):
                R[i, j] = R[j, i] = int(ranks)
        return R
    arr = np.asarray(ranks, dtype=np.int64)
    if arr.shape == (n, n):
        R = arr.copy()
        R[np.diag_indices(n)] = 1
        return np.maximum(R, R.T)
    vals = arr.reshape(-1)
    if vals.size != n * (n - 1) // 2:
        raise ValueError("FCTN ranks must be scalar, NxN matrix, or upper-triangular vector")
    R = np.ones((n, n), dtype=np.int64)
    t = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            R[i, j] = R[j, i] = int(vals[t])
            t += 1
    return R


def fctn_edges(R: np.ndarray):
    edges = []
    dims = []
    for i in range(R.shape[0] - 1):
        for j in range(i + 1, R.shape[0]):
            edges.append((i, j))
            dims.append(int(R[i, j]))
    return edges, np.asarray(dims, dtype=np.int64)


def edge_index(edges, a: int, b: int) -> int:
    lo, hi = sorted((a, b))
    for i, edge in enumerate(edges):
        if edge == (lo, hi):
            return i
    raise ValueError(f"No edge between modes {a} and {b}")


def core_size(shape, R, k: int) -> tuple[int, ...]:
    return tuple(int(shape[k]) if d == k else int(R[k, d]) for d in range(len(shape)))


def init_fctn_random(shape, ranks, rng=None, complex_valued=False):
    rng = rng_from(rng)
    R = rank_matrix(ranks, len(shape))
    cores = []
    for k in range(len(shape)):
        dims = core_size(shape, R, k)
        if complex_valued:
            core = (rng.standard_normal(dims) + 1j * rng.standard_normal(dims)) / np.sqrt(2)
        else:
            core = rng.standard_normal(dims)
        cores.append(core)
    return cores, R


def reconstruct_fctn(cores, R) -> np.ndarray:
    n = len(cores)
    shape = tuple(core.shape[k] for k, core in enumerate(cores))
    rows = all_subs(shape[1:])
    M = design_matrix(cores, R, 0, rows)
    X1T = M @ classical_mode_unfolding(cores[0], 0).T
    return np.reshape(X1T, shape, order="F")


def fctn_decompose(
    X,
    ranks,
    method: FCTNMethod = "exact",
    *,
    sketch_size=None,
    init="random",
    maxiters: int = 50,
    tol: float = 1e-3,
    conv_crit: str = "relative_error",
    alpha: float = 0.0,
    rrf_options: dict | None = None,
    random_state=None,
) -> FCTNRun:
    rng = rng_from(random_state)
    X = np.asarray(X)
    R = rank_matrix(ranks, X.ndim)
    cores, init_macs = init_cores(
        X.shape,
        R,
        framework="fctn",
        init=init,
        rng=rng,
        X=X,
        rrf_options=rrf_options,
        return_macs=True,
    )
    method = _norm_method(method)
    cols = [int(np.prod([cores[k].shape[j] for j in range(X.ndim) if j != k])) for k in range(X.ndim)]
    sketch_dims = normalize_sketch_size(sketch_size, list(X.shape), cols)
    if method == "exact":
        return _with_init_macs(_run_exact(X, cores, R, maxiters, tol, conv_crit, alpha), init_macs)
    if method == "leverage":
        return _with_init_macs(_run_leverage(X, cores, R, sketch_dims, rng, maxiters, tol, conv_crit, alpha), init_macs)
    if method == "ksrft":
        return _with_init_macs(_run_ksrft(X, cores, R, sketch_dims, rng, maxiters, tol, conv_crit, alpha), init_macs)
    if method == "tensorsketch":
        return _with_init_macs(_run_tensorsketch(X, cores, R, sketch_dims, rng, maxiters, tol, conv_crit, alpha), init_macs)
    raise ValueError(f"Unknown FCTN method {method!r}")


def _norm_method(method) -> FCTNMethod:
    key = str(method).lower().replace("_", "").replace("-", "").replace(" ", "")
    if key == "exact":
        return "exact"
    if key in {"leverage", "leveragesampling", "sampled"}:
        return "leverage"
    if key == "ksrft":
        return "ksrft"
    if key in {"tensorsketch", "ts"}:
        return "tensorsketch"
    raise ValueError(f"Unknown FCTN method {method!r}")


def design_matrix(cores, R, k: int, row_subs: np.ndarray) -> np.ndarray:
    n = len(cores)
    R = rank_matrix(R, n)
    shape = tuple(core.shape[j] for j, core in enumerate(cores))
    row_modes = [j for j in range(n) if j != k]
    row_dims = tuple(shape[j] for j in row_modes)
    edges, _ = fctn_edges(R)

    full_rows = int(np.prod(row_dims)) if row_dims else 1
    if row_subs.shape[0] == full_rows and np.array_equal(row_subs, all_subs(row_dims)):
        return _full_design_matrix(cores, edges, k, row_modes, row_dims)
    return _sampled_design_matrix(cores, edges, k, row_modes, row_subs)


def _full_design_matrix(cores, edges, k, row_modes, row_dims):
    row_subs = all_subs(row_dims)
    return _sampled_design_matrix(cores, edges, k, row_modes, row_subs)



def _sampled_design_matrix(cores, edges, k, row_modes, row_subs):
    n = len(cores)
    edge_labels = {edge: f"e{edge[0]}_{edge[1]}" for edge in edges}
    batch_label = "sample"
    operands = []
    input_labels = []

    for t, j in enumerate(row_modes):
        sampled_core = np.take(cores[j], row_subs[:, t], axis=j)
        labels = []
        for d in range(n):
            if d == j:
                labels.append(batch_label)
            else:
                labels.append(edge_labels[tuple(sorted((j, d)))])
        operands.append(sampled_core)
        input_labels.append(labels)

    output_labels = [batch_label] + [edge_labels[tuple(sorted((k, j)))] for j in row_modes]
    design_tensor = oe.contract(*sum(zip(operands, input_labels), ()), output_labels, optimize="auto")
    return np.reshape(np.asarray(design_tensor), (row_subs.shape[0], -1), order="F")



def _edge_values(edges, incident, nonincident, k, row_modes, col_sub, non_sub):
    vals = np.zeros(len(edges), dtype=np.int64)
    vals[incident] = _incident_values(edges, incident, k, row_modes, col_sub)
    if len(nonincident):
        vals[nonincident] = non_sub
    return vals


def _incident_values(edges, incident, k, row_modes, col_sub):
    vals = []
    for eidx in incident:
        a, b = edges[eidx]
        other = b if a == k else a
        pos = row_modes.index(other)
        vals.append(int(col_sub[pos]))
    return vals


def _run_exact(X, cores, R, maxiters, tol, conv_crit, alpha):
    errors, lstsq_macs, build_macs, old = [], 0, 0, np.inf
    for _ in range(maxiters):
        for k in range(X.ndim):
            rows = all_subs([X.shape[j] for j in range(X.ndim) if j != k])
            M = design_matrix(cores, R, k, rows)
            build_macs += _fctn_design_build_macs(X.shape, rank_matrix(R, X.ndim), k, M.shape[0])
            B = classical_mode_unfolding(X, k).T
            Zt = solve_ls(M, B, alpha)
            lstsq_macs += macs_lstsq(M.shape[0], M.shape[1], B.shape[1])
            cores[k] = classical_mode_folding(Zt.T, k, cores[k].shape)
        stop, old = _record_error(X, cores, R, errors, old, tol, conv_crit)
        if stop:
            break
    return FCTNRun(cores, errors, _macs_dict(lstsq_macs=lstsq_macs, design_build_macs=build_macs))


def _run_leverage(X, cores, R, sketch_dims, rng, maxiters, tol, conv_crit, alpha):
    errors, lstsq_macs, build_macs, leverage_macs, rhs_macs, old = [], 0, 0, 0, 0, np.inf
    for _ in range(maxiters):
        for k in range(X.ndim):
            probs = _fctn_probs(cores, k, uniform=False)
            rows = _sample_rows(X.shape, k, int(sketch_dims[k]), rng, probs)
            M = design_matrix(cores, R, k, rows)
            build_macs += _fctn_design_build_macs(X.shape, rank_matrix(R, X.ndim), k, M.shape[0])
            B = _sample_rhs(X, k, rows)
            rhs_macs += M.shape[0] * X.shape[k]
            Zt = solve_ls(M, B, alpha)
            lstsq_macs += macs_lstsq(M.shape[0], M.shape[1], B.shape[1])
            cores[k] = classical_mode_folding(Zt.T, k, cores[k].shape)
            leverage_macs += _fctn_leverage_score_macs(X.shape, rank_matrix(R, X.ndim), k)
        stop, old = _record_error(X, cores, R, errors, old, tol, conv_crit)
        if stop:
            break
    return FCTNRun(
        cores,
        errors,
        _macs_dict(
            lstsq_macs=lstsq_macs,
            design_build_macs=build_macs,
            leverage_score_macs=leverage_macs,
            rhs_macs=rhs_macs,
        ),
    )


def _run_ksrft(X, cores, R, sketch_dims, rng, maxiters, tol, conv_crit, alpha):
    errors, lstsq_macs, build_macs, rhs_macs, old = [], 0, 0, 0, np.inf
    signs = [rng.choice(np.array([-1.0, 1.0]), size=d) for d in X.shape]
    X_hat = _apply_ksrft_tensor(X, signs)
    cores = [_apply_ksrft_core(c, k, signs[k]) for k, c in enumerate(cores)]
    Rn = rank_matrix(R, X.ndim)
    fft_macs = _fctn_ksrft_fft_macs(X.shape, Rn)
    for _ in range(maxiters):
        for k in range(X.ndim):
            rows = _sample_rows(X.shape, k, int(sketch_dims[k]), rng, probs=None)
            M = design_matrix(cores, R, k, rows)
            build_macs += _fctn_design_build_macs(X.shape, Rn, k, M.shape[0])
            B = _sample_rhs(X_hat, k, rows)
            rhs_macs += M.shape[0] * X.shape[k]
            Zt = solve_ls(M, B, alpha)
            lstsq_macs += macs_lstsq(M.shape[0], M.shape[1], B.shape[1])
            cores[k] = classical_mode_folding(Zt.T, k, cores[k].shape)
        stop, old = _record_error(X_hat, cores, R, errors, old, tol, conv_crit)
        if stop:
            break
    cores = [_invert_ksrft_core(c, k, signs[k]) for k, c in enumerate(cores)]
    return FCTNRun(cores, errors, _macs_dict(lstsq_macs=lstsq_macs, design_build_macs=build_macs, fft_macs=fft_macs, rhs_macs=rhs_macs))


def _run_tensorsketch(X, cores, R, sketch_dims, rng, maxiters, tol, conv_crit, alpha):
    errors, lstsq_macs, build_macs, old = [], 0, 0, np.inf
    state = _ts_state(X.shape, sketch_dims, rng)
    X_sketches = [_ts_rhs(X, k, state[k][0], state[k][1], int(sketch_dims[k])) for k in range(X.ndim)]
    Rn = rank_matrix(R, X.ndim)
    fft_macs = _fctn_tensorsketch_fft_macs(X.shape, Rn, sketch_dims)
    rhs_macs = sum(int(np.prod(X.shape)) + int(sketch_dims[k]) * X.shape[k] for k in range(X.ndim))
    for _ in range(maxiters):
        for k in range(X.ndim):
            M = _ts_design_matrix(cores, R, k, state[k], int(sketch_dims[k]))
            build_macs += _fctn_design_build_macs(X.shape, Rn, k, M.shape[0])
            B = X_sketches[k]
            Zt = solve_ls(M, B, alpha)
            lstsq_macs += macs_lstsq(M.shape[0], M.shape[1], B.shape[1])
            cores[k] = classical_mode_folding(Zt.T, k, cores[k].shape)
        stop, old = _record_error(X, cores, R, errors, old, tol, conv_crit)
        if stop:
            break
    return FCTNRun(cores, errors, _macs_dict(lstsq_macs=lstsq_macs, design_build_macs=build_macs, fft_macs=fft_macs, rhs_macs=rhs_macs))


def _macs_dict(
    *,
    lstsq_macs=0,
    design_build_macs=0,
    leverage_score_macs=0,
    fft_macs=0,
    rhs_macs=0,
):
    total = int(lstsq_macs + design_build_macs + leverage_score_macs + fft_macs + rhs_macs)
    return {
        "estimated_lstsq_macs": float(lstsq_macs),
        "estimated_design_build_macs": float(design_build_macs),
        "estimated_leverage_score_macs": float(leverage_score_macs),
        "estimated_fft_macs": float(fft_macs),
        "estimated_rhs_macs": float(rhs_macs),
        "estimated_total_macs": float(total),
    }


def _with_init_macs(run: FCTNRun, init_macs: int) -> FCTNRun:
    init_macs = int(init_macs)
    run.macs["estimated_init_macs"] = float(init_macs)
    run.macs["estimated_total_macs"] = float(int(run.macs.get("estimated_total_macs", 0)) + init_macs)
    return run


def _fctn_probs(cores, k, uniform=False):
    probs = [None] * len(cores)
    for j, core in enumerate(cores):
        if j == k:
            continue
        if uniform:
            probs[j] = np.full(core.shape[j], 1.0 / core.shape[j])
        else:
            probs[j] = leverage_probs(classical_mode_unfolding(core, j))
    return probs


def _sample_rows(shape, k, m, rng, probs=None):
    row_modes = [j for j in range(len(shape)) if j != k]
    rows = np.zeros((m, len(row_modes)), dtype=np.int64)
    for t, j in enumerate(row_modes):
        if probs is None or probs[j] is None:
            rows[:, t] = rng.integers(0, shape[j], size=m)
        else:
            rows[:, t] = rng.choice(shape[j], size=m, replace=True, p=probs[j])
    return rows


def _sample_rhs(X, k, rows):
    row_modes = [j for j in range(X.ndim) if j != k]
    out = np.empty((rows.shape[0], X.shape[k]), dtype=X.dtype)
    for r in range(rows.shape[0]):
        idx = [slice(None)] * X.ndim
        for t, j in enumerate(row_modes):
            idx[j] = rows[r, t]
        out[r, :] = np.asarray(X[tuple(idx)]).reshape(-1, order="F")
    return out


def _apply_ksrft_tensor(X, signs):
    Y = np.asarray(X)
    for k, sign in enumerate(signs):
        shape = [1] * Y.ndim
        shape[k] = len(sign)
        Y = Y * sign.reshape(shape)
        Y = np.fft.fft(Y, axis=k) / np.sqrt(len(sign))
    return Y


def _apply_ksrft_core(core, k, sign):
    shape = [1] * core.ndim
    shape[k] = len(sign)
    G = core * sign.reshape(shape)
    return np.fft.fft(G, axis=k) / np.sqrt(len(sign))


def _invert_ksrft_core(core, k, sign):
    shape = [1] * core.ndim
    shape[k] = len(sign)
    G = np.fft.ifft(core, axis=k) * np.sqrt(len(sign))
    return G * sign.reshape(shape)


def _ts_state(shape, sketch_dims, rng):
    state = []
    for k, m in enumerate(sketch_dims):
        hashes = [None] * len(shape)
        signs = [None] * len(shape)
        for j, dim in enumerate(shape):
            if j != k:
                hashes[j] = rng.integers(0, int(m), size=dim)
                signs[j] = rng.choice(np.array([-1.0, 1.0]), size=dim)
        state.append((hashes, signs))
    return state


def _ts_rhs(X, k, hashes, signs, m):
    out = np.zeros((m, X.shape[k]), dtype=X.dtype)
    for idx in np.ndindex(X.shape):
        bucket = 0
        sgn = 1.0
        for j, val in enumerate(idx):
            if j == k:
                continue
            bucket = (bucket + hashes[j][val]) % m
            sgn *= signs[j][val]
        out[bucket, idx[k]] += sgn * X[idx]
    return out


def _ts_design_matrix(cores, R, k, state_k, m):
    hashes, signs = state_k
    n = len(cores)
    R = rank_matrix(R, n)
    shape = tuple(core.shape[j] for j, core in enumerate(cores))
    row_modes = [j for j in range(n) if j != k]
    row_dims = tuple(shape[j] for j in row_modes)
    col_dims = tuple(cores[k].shape[j] for j in row_modes)
    col_subs = all_subs(col_dims)
    edges, edge_dims = fctn_edges(R)
    incident = [i for i, e in enumerate(edges) if k in e]
    nonincident = [i for i in range(len(edges)) if i not in incident]
    non_subs = all_subs(edge_dims[nonincident])
    M = np.zeros((m, col_subs.shape[0]), dtype=np.result_type(cores[0], np.complex128))

    for c, col_sub in enumerate(col_subs):
        col = np.zeros(m, dtype=M.dtype)
        for non_sub in non_subs:
            edge_vals = _edge_values(edges, incident, nonincident, k, row_modes, col_sub, non_sub)
            fft_prod = None
            for t, j in enumerate(row_modes):
                idx = []
                for d in range(n):
                    if d == j:
                        idx.append(slice(None))
                    else:
                        idx.append(edge_vals[edge_index(edges, j, d)])
                fiber = np.reshape(cores[j][tuple(idx)], (row_dims[t],), order="F")
                sketched = countsketch_vector(fiber, hashes[j], signs[j], m)
                fft_vec = np.fft.fft(sketched)
                fft_prod = fft_vec if fft_prod is None else fft_prod * fft_vec
            col += np.fft.ifft(fft_prod)
        M[:, c] = col
    return M


def _record_error(X, cores, R, errors, old, tol, conv_crit):
    if tol <= 0 or str(conv_crit).lower().replace(" ", "_") not in {"relative_error", "relativeerror"}:
        return False, old
    Y = reconstruct_fctn(cores, R)
    er = float(np.linalg.norm((X - Y).reshape(-1)) / np.linalg.norm(X.reshape(-1)))
    errors.append(er)
    return abs(er - old) < tol, er


def estimate_fctn_macs(shape, ranks, method="exact", sketch_size=None, maxiters=1):
    R = rank_matrix(ranks, len(shape))
    cols = []
    for k in range(len(shape)):
        cols.append(int(np.prod([R[k, j] for j in range(len(shape)) if j != k])))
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
        exact_build += _fctn_design_build_macs(shape, R, k, rows)

        rows_for_method = rows if method == "exact" else sk_rows
        method_ls += macs_lstsq(rows_for_method, cols[k], shape[k])
        method_build += _fctn_design_build_macs(shape, R, k, rows_for_method)

        if method == "leverage":
            leverage_score += _fctn_leverage_score_macs(shape, R, k)
            rhs_macs += rows_for_method * shape[k]
        elif method == "ksrft":
            rhs_macs += rows_for_method * shape[k]
        elif method == "tensorsketch":
            rhs_macs += int(np.prod(shape)) + rows_for_method * shape[k]

    if method == "ksrft":
        fft_macs = _fctn_ksrft_fft_macs(shape, R)
    elif method == "tensorsketch":
        fft_macs = _fctn_tensorsketch_fft_macs(shape, R, sketch)

    exact_total = exact_ls + exact_build
    method_total = method_ls + method_build + leverage_score + fft_macs + rhs_macs
    return {
        "exact_lstsq_macs_per_sweep": float(exact_ls),
        "method_lstsq_macs_per_sweep": float(method_ls),
        "design_build_macs_per_sweep": float(method_build),
        "leverage_score_macs_per_sweep": float(leverage_score),
        "fft_macs_per_sweep": float(fft_macs),
        "rhs_macs_per_sweep": float(rhs_macs),
        "method_total_macs_per_sweep": float(method_total),
        "exact_total_macs_per_sweep": float(exact_total),
        "speedup_vs_exact": float(exact_total / method_total) if method_total else np.inf,
        "total_for_maxiters": float(method_total * maxiters),
    }


def _fctn_nonincident_count(R, k: int) -> int:
    n = R.shape[0]
    total = 1
    for i in range(n - 1):
        for j in range(i + 1, n):
            if i != k and j != k:
                total *= int(R[i, j])
    return int(total)


def _fctn_design_build_macs(shape, R, k: int, rows: int) -> int:
    n = len(shape)
    cols = int(np.prod([R[k, j] for j in range(n) if j != k]))
    nonincident = _fctn_nonincident_count(R, k)
    row_modes = max(0, n - 1)
    # design_matrix forms one sampled/full column by multiplying row-mode fibers
    # for every incident-column and nonincident-edge assignment.
    reference = int(cols * nonincident * rows * max(1, row_modes))
    path_macs = _fctn_sampled_design_path_macs(shape, R, k, rows)
    return int(min(reference, path_macs)) if path_macs is not None else reference


def _fctn_sampled_design_path_macs(shape, R, k: int, rows: int) -> int | None:
    try:
        n = len(shape)
        edges, _ = fctn_edges(R)
        edge_labels = {edge: f"e{edge[0]}_{edge[1]}" for edge in edges}
        batch_label = "sample"
        args = []
        for j in range(n):
            if j == k:
                continue
            labels = []
            dims = []
            for d in range(n):
                if d == j:
                    labels.append(batch_label)
                    dims.append(int(rows))
                else:
                    labels.append(edge_labels[tuple(sorted((j, d)))])
                    dims.append(int(R[j, d]))
            args.extend([tuple(dims), labels])
        output = [batch_label] + [edge_labels[tuple(sorted((k, j)))] for j in range(n) if j != k]
        _, path_info = oe.contract_path(*args, output, shapes=True, optimize="auto")
        return int((int(path_info.opt_cost) + 1) // 2)
    except Exception:
        return None


def _fctn_leverage_score_macs(shape, R, updated: int) -> int:
    macs = 0
    n = len(shape)
    for k in range(n):
        if k == updated:
            continue
        rows = int(shape[k])
        cols = int(np.prod([shape[j] if j == k else R[k, j] for j in range(n) if j != k]))
        rank = min(rows, cols)
        macs += rows * cols * rank
    return int(macs)


def _fft1d_macs(length, count):
    if length <= 1:
        return 0
    return int(5 * count * length * np.log2(length))


def _fctn_ksrft_fft_macs(shape, R):
    total = 0
    dense_size = int(np.prod(shape))
    for k, dim in enumerate(shape):
        total += _fft1d_macs(int(dim), dense_size // int(dim))
        core_count = int(np.prod([R[k, j] for j in range(len(shape)) if j != k]))
        total += _fft1d_macs(int(dim), core_count)
    return int(total)


def _fctn_tensorsketch_fft_macs(shape, R, sketch):
    total = 0
    n = len(shape)
    for target, m in enumerate(sketch):
        for k, dim in enumerate(shape):
            if k == target:
                continue
            core_count = int(np.prod([R[k, j] for j in range(n) if j != k]))
            total += int(dim) * core_count
            total += _fft1d_macs(int(m), core_count)
        total += _fft1d_macs(int(m), int(shape[target]))
    return int(total)
