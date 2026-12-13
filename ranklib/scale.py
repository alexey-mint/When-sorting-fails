# -*- coding: utf-8 -*-
"""Simulation at large N (rule d = ln N + 3 at
N = 10^4). ZERO LLM calls.

A full verdict matrix at N = 10^4 has 5*10^7 pairs, so verdicts are generated
on demand: the verdict of a pair is a deterministic function of the
realization seed and the pair, computed from two uniforms produced by a
counter-based hash (splitmix64), so a pair requested by quicksort and the
same pair drawn as a random pair receive the same verdict, as in a cache.
The judge model is that of ranklib.simulation (latent strengths N(0, 1),
decisive verdict P(i beats j) = sigmoid(beta (s_i - s_j)), threshold tie
model P(tie) = exp(-|s_i - s_j| / delta) with delta calibrated to the target
tie rate over all pairs, exactly for N(N-1)/2 <= 2*10^6, otherwise over
2*10^6 random pairs).
"""
import math
import time

import numpy as np

from .simulation import (_sigmoid, bt_theta_pairs, calibrate_delta,
                         error_rate, graph_connected)

_M64 = (1 << 64) - 1
_U53 = 1.0 / (1 << 53)
_EXACT_PAIRS = 2_000_000


def _splitmix_py(x):
    x = (x + 0x9E3779B97F4A7C15) & _M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def _splitmix_np(x):
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        z = x
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


class LazyJudge:
    """Synthetic judge with verdicts generated on demand (see module doc)."""

    def __init__(self, n, beta, tau, seed_seq):
        self.n, self.beta, self.tau = n, float(beta), float(tau)
        rng = np.random.default_rng(seed_seq)
        self.s = rng.standard_normal(n)
        self.key = int(rng.integers(1, 1 << 62))
        m_all = n * (n - 1) // 2
        if tau <= 0:
            self.delta = 0.0
        elif m_all <= _EXACT_PAIRS:
            iu, ju = np.triu_indices(n, 1)
            self.delta = calibrate_delta(np.abs(self.s[iu] - self.s[ju]), tau)
        else:
            a, b = self.random_pairs(_EXACT_PAIRS,
                                     np.random.default_rng([*seed_seq, 5]))
            self.delta = calibrate_delta(np.abs(self.s[a] - self.s[b]), tau)
        self._sl = self.s.tolist()
        self._cache = {}

    # -- uniforms ------------------------------------------------------------
    def _u_py(self, lo, hi, stream):
        h = _splitmix_py(_splitmix_py(self.key ^ (lo * self.n + hi))
                         + stream)
        return (h >> 11) * _U53

    def _u_np(self, lo, hi, stream):
        x = np.uint64(self.key) ^ (lo.astype(np.uint64) * np.uint64(self.n)
                                   + hi.astype(np.uint64))
        with np.errstate(over="ignore"):
            h = _splitmix_np(_splitmix_np(x) + np.uint64(stream))
        return (h >> np.uint64(11)).astype(np.float64) * _U53

    # -- verdicts --------------------------------------------------------------
    def win(self, i, j):
        """+1 if i beats j, -1 if j beats i, 0 for a tie (cached)."""
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * self.n + hi
        v = self._cache.get(key)
        if v is None:
            d = self._sl[lo] - self._sl[hi]
            if self.delta > 0 and self._u_py(lo, hi, 0) < math.exp(
                    -abs(d) / self.delta):
                v = 0
            else:
                v = 1 if self._u_py(lo, hi, 1) < 1.0 / (
                    1.0 + math.exp(-self.beta * d)) else -1
            self._cache[key] = v
        return v if i == lo else -v

    def verdicts(self, lo, hi):
        """Vectorized verdicts for canonical pairs (lo < hi): +1 = lo wins."""
        d = self.s[lo] - self.s[hi]
        if self.delta > 0:
            tie = self._u_np(lo, hi, 0) < np.exp(-np.abs(d) / self.delta)
        else:
            tie = np.zeros(len(d), bool)
        lo_wins = self._u_np(lo, hi, 1) < _sigmoid(self.beta * d)
        return np.where(tie, 0, np.where(lo_wins, 1, -1)).astype(np.int8)

    def random_pairs(self, m, rng):
        """m distinct canonical pairs, uniformly at random, in draw order."""
        n = self.n
        m = min(m, n * (n - 1) // 2)
        codes = np.empty(0, np.int64)
        while len(codes) < m:
            need = int((m - len(codes)) * 1.05) + 16
            a = rng.integers(0, n, need)
            b = rng.integers(0, n, need)
            ok = a != b
            lo, hi = np.minimum(a, b)[ok], np.maximum(a, b)[ok]
            codes = np.concatenate([codes, lo * n + hi])
            _u, first = np.unique(codes, return_index=True)
            codes = codes[np.sort(first)]
        codes = codes[:m]
        return codes // n, codes % n


def _rank_corr(x, y):
    """Spearman between two score vectors (no ties in continuous scores;
    ties in y broken by index, as in _ranks_from_scores)."""
    rx = np.empty(len(x))
    rx[np.argsort(-x, kind="stable")] = np.arange(len(x))
    ry = np.empty(len(y))
    ry[np.argsort(-y, kind="stable")] = np.arange(len(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def _order_rank_corr(order, s):
    rx = np.empty(len(order))
    rx[np.asarray(order)] = np.arange(len(order))
    ry = np.empty(len(s))
    ry[np.argsort(-s, kind="stable")] = np.arange(len(s))
    return float(np.corrcoef(rx, ry)[0, 1])


SCALE_D_GRID = (2, 4, 6, 8, 10, 12, 16, 20, 30, 40)


def scale_realization(n, beta, tau, cond_id, rep, master_seed,
                      d_grid=SCALE_D_GRID, ks=(10, 50), alpha=1.0,
                      sorts=True):
    """One realization at size n -> rows: BT on random pairs at d per object
    (d_grid plus ln N + 3; nested prefixes of one random draw), with
    connectivity, rho to the truth and precision@k; quicksort (random input
    order, pivot seed rep) with BT on as many random pairs; quickselect for
    each k with BT on as many random pairs."""
    from .topk import precision_at_k, run_topk
    from .sorts import run_sort

    seed = [master_seed, cond_id, rep]
    J = LazyJudge(n, beta, tau, seed)
    s = J.s
    true_order = np.argsort(-s, kind="stable")
    tops = {k: [int(x) for x in true_order[:k]] for k in ks}
    d_conn = math.log(n) + 3.0
    ds = sorted(set([float(d) for d in d_grid] + [d_conn]))
    m_max = int(round(n * max(ds) / 2.0))
    prng = np.random.default_rng([*seed, 1])
    A, B = J.random_pairs(m_max, prng)
    OUT = J.verdicts(A, B)
    base = {"n": n, "beta": beta, "error_rate": error_rate(beta),
            "tau": tau, "rep": rep, "delta": J.delta}
    rows = []

    def bt_eval(m):
        a, b, o = A[:m], B[:m], OUT[:m]
        t0 = time.perf_counter()
        th = bt_theta_pairs(n, a, b, o, alpha=alpha)
        dt = time.perf_counter() - t0
        order = np.argsort(-th, kind="stable")
        rec = {"budget": int(m), "d_per_object": 2.0 * m / n,
               "connected": graph_connected(n, a, b),
               "tie_rate_sample": float(np.mean(o == 0)),
               "rho_truth": _rank_corr(th, s), "bt_seconds": dt}
        for k in ks:
            rec[f"prec{k}"] = precision_at_k([int(x) for x in order[:k]],
                                             tops[k])
        return rec

    for d in ds:
        m = int(round(n * d / 2.0))
        rows.append({**base, "method": "bt_random", "d_target": d,
                     "is_conn_rule": d == d_conn, **bt_eval(m)})
    if sorts:
        inp = [int(x) for x in np.random.default_rng([*seed, 2]).permutation(n)]
        o, calls, keys = run_sort("quicksort", J.win, inp, seed=rep,
                                  record_pairs=True)
        mq = len(keys)
        rec = {"budget": mq, "d_per_object": 2.0 * mq / n,
               "rho_truth": _order_rank_corr(o, s), "calls": calls}
        for k in ks:
            rec[f"prec{k}"] = precision_at_k(o, tops[k])
        rows.append({**base, "method": "quicksort_order", **rec})
        rows.append({**base, "method": "bt_random_qs_budget",
                     **bt_eval(min(mq, m_max))})
        for k in ks:
            o, calls, pairs = run_topk("quickselect", J.win, inp, k, seed=rep)
            mk = len(pairs)
            rows.append({**base, "method": f"quickselect_k{k}",
                         "budget": mk, "d_per_object": 2.0 * mk / n,
                         "calls": calls,
                         f"prec{k}": precision_at_k(o, tops[k])})
            r = bt_eval(min(mk, m_max))
            rows.append({**base, "method": f"bt_random_qsel_k{k}_budget",
                         **{kk: v for kk, v in r.items()
                            if not kk.startswith("prec") or kk == f"prec{k}"}})
    return rows


def _scale_job(args):
    return scale_realization(*args)


def run_scale_sim(ns, taus, betas, reps=30, master_seed=20261210,
                  d_grid=SCALE_D_GRID, ks=(10, 50), workers=1, progress=True):
    """Grid over n x tau x beta; cond_id enumerates
    itertools.product(ns, taus, betas). Realizations are independent, so the
    result does not depend on the number of workers."""
    import itertools
    import pandas as pd

    conds = list(itertools.product(ns, taus, betas))
    jobs = [(n, beta, tau, cid, rep, master_seed, tuple(d_grid), tuple(ks))
            for cid, (n, tau, beta) in enumerate(conds) for rep in range(reps)]
    # largest n first, so the slow jobs do not trail at the end
    jobs.sort(key=lambda j: -j[0])
    rows = []
    t0 = time.time()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_scale_job, jobs, chunksize=1), 1):
                rows.extend(r)
                if progress and i % 100 == 0:
                    el = time.time() - t0
                    print(f"  {i}/{len(jobs)} realizations ({el:.0f}s)",
                          flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            rows.extend(_scale_job(job))
            if progress and i % 20 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} realizations ({el:.0f}s)",
                      flush=True)
    return pd.DataFrame(rows)
