# -*- coding: utf-8 -*-
"""Controlled simulation (experiment E4, Section 3.7 of the article). ZERO LLM calls.

A synthetic judge with fully controlled properties ranks N objects whose
hidden strengths are drawn from N(0, 1); the true ranking is the strength
order. Judge parameters:

  competence beta : P(the STRONGER object wins | decisive verdict)
                    = sigmoid(beta * |s_i - s_j|); beta from ~random (0.5)
                    to near-perfect (4+).
  tie model       : "const"     — every pair ties with probability tau;
                    "threshold" — P(tie | pair) = exp(-|s_i - s_j| / delta),
                    with delta calibrated (scale-free bisection) so the MEAN
                    tie probability over this realization's pairs equals tau.

Input order of the data file is varied separately: "random" permutation,
"pos" — positively correlated with the true order (target Spearman
`order_rho`, noisy-key construction), "neg" — the exact mirror of "pos"
(rho = -order_rho).

Per realization ONE full verdict matrix is generated and consumed by all
nine algorithms — the same protocol as on the real matrices, where every
algorithm replays one verdict matrix. Aggregators run on the dense matrix with
vectorized math equal to the ported sparse implementations (equivalence is
asserted by the authors' tests); sorts run through ranklib.sorts on the ids
in input order.
"""
import itertools
import time

import numpy as np
import pandas as pd

from .aggregators import rank_centrality_dense, _ranks_from_scores
from .metrics import (nontransitivity_exact_dense, ranks_from_order, spearman,
                      topbot_overlap)
from .sorts import SORTS, run_sort

ALGORITHMS = ("copeland", "winrate", "bt", "rank_centrality",
              "heapsort", "quicksort", "bubble", "merge", "insertion")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------- competence in interpretable units -------------------------
# beta alone is NOT identifiable: the error probability depends on the product
# beta * |s_i - s_j|, so doubling the spread of true quality in the pool is
# equivalent to doubling beta. The scale-free quantity is the ERROR RATE — the
# share of decisive verdicts in which the judge prefers the objectively weaker
# object. That is what practitioners can measure, so thresholds are reported
# in those units. With s ~ N(0,1) the pair difference is N(0,2), hence
#     error_rate(beta) = E[ sigmoid(-beta * |d|) ],  |d| ~ half-normal(sqrt 2).
# Quadrature + bisection are done by hand: the project deliberately carries no
# scipy dependency (see metrics.spearman).

_ERR_NODES = 20001          # trapezoid nodes on [0, 12] standard deviations
_ERR_UPPER = 12.0


def error_rate(beta):
    """Share of DECISIVE verdicts the judge gets wrong, for competence `beta`,
    on a pool with unit-variance true qualities (ties excluded). beta <= 0
    gives 0.5 (coin flip)."""
    if beta <= 0:
        return 0.5
    u = np.linspace(0.0, _ERR_UPPER, _ERR_NODES)          # |d| / sqrt(2)
    pdf = 2.0 * np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)
    z = np.clip(beta * np.sqrt(2.0) * u, -700.0, 700.0)
    y = pdf / (1.0 + np.exp(z))
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(u)))


def beta_for_error(err, lo=1e-9, hi=1e4, tol=1e-12):
    """Inverse of error_rate: competence beta giving the requested error rate
    (monotone decreasing, so plain bisection). `err` must lie in (0, 0.5)."""
    if not 0.0 < err < 0.5:
        raise ValueError(f"error rate must be in (0, 0.5), got {err!r}")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if error_rate(mid) > err:                          # too many errors
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def _perm_spearman(pos_a, pos_b):
    """Spearman rho of two permutation-position arrays (no ties -> exact
    closed formula)."""
    n = len(pos_a)
    d = pos_a.astype(float) - pos_b.astype(float)
    return 1.0 - 6.0 * float(d @ d) / (n * (n * n - 1))


def calibrate_delta(absd, tau, iters=100):
    """delta such that mean(exp(-absd/delta)) == tau (monotone in delta;
    geometric bisection, scale-free)."""
    if tau <= 0.0:
        return 0.0
    lo, hi = 1e-9, 1e9
    for _ in range(iters):
        mid = (lo * hi) ** 0.5
        if float(np.exp(-absd / mid).mean()) < tau:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


def gen_verdicts(s, beta, tie_model, tau, rng):
    """Full antisymmetric verdict matrix V (int8): +1 = row beats column,
    -1 = loses, 0 = tie. Returns (V, empirical_tie_rate)."""
    n = len(s)
    iu, ju = np.triu_indices(n, 1)
    d = s[iu] - s[ju]
    absd = np.abs(d)
    if tie_model == "const":
        p_tie = np.full(absd.shape, float(tau))
    elif tie_model == "threshold":
        delta = calibrate_delta(absd, tau)
        p_tie = np.exp(-absd / delta) if delta > 0 else np.zeros_like(absd)
    else:
        raise ValueError(f"unknown tie model {tie_model!r}")
    tie = rng.random(len(d)) < p_tie
    i_wins = rng.random(len(d)) < _sigmoid(beta * d)
    v = np.where(tie, 0, np.where(i_wins, 1, -1)).astype(np.int8)
    V = np.zeros((n, n), np.int8)
    V[iu, ju] = v
    V[ju, iu] = -v
    return V, float(tie.mean())


def gen_input_order(s, kind, order_rho, rng, tol=0.005):
    """Input-file order of ids. "random": permutation. "pos": sort by
    (s + lam*noise) with lam bisected to hit Spearman(order, true) ==
    order_rho. "neg": the mirror of "pos" (exactly -order_rho).
    Returns (ids_in_input_order, empirical_rho_vs_truth)."""
    n = len(s)
    true_pos = np.empty(n, int)
    true_pos[np.argsort(-s, kind="stable")] = np.arange(n)
    if kind == "random":
        ids = rng.permutation(n)
        pos = np.empty(n, int)
        pos[ids] = np.arange(n)
        return list(ids), _perm_spearman(pos, true_pos)
    if kind not in ("pos", "neg"):
        raise ValueError(f"unknown input-order kind {kind!r}")
    eps = rng.standard_normal(n)

    def order_pos(lam):
        ids = np.argsort(-(s + lam * eps), kind="stable")
        pos = np.empty(n, int)
        pos[ids] = np.arange(n)
        return ids, pos

    lo, hi = 0.0, 1e3          # rho decreases monotonically in lam
    for _ in range(60):
        mid = (lo + hi) / 2
        _ids, pos = order_pos(mid)
        r = _perm_spearman(pos, true_pos)
        if abs(r - order_rho) < tol:
            break
        if r > order_rho:
            lo = mid
        else:
            hi = mid
    ids, pos = order_pos((lo + hi) / 2 if abs(r - order_rho) >= tol else mid)
    rho = _perm_spearman(pos, true_pos)
    ids = list(ids)
    if kind == "neg":
        ids = ids[::-1]
        rho = -rho
    return ids, rho


# ----------------------- dense aggregators (vectorized) ----------------------

def copeland_scores_dense(V):
    return ((V > 0).sum(1) - (V < 0).sum(1)).astype(float)


def winrate_scores_dense(V):
    wins = (V > 0).sum(1).astype(float)
    dec = wins + (V < 0).sum(1)
    out = np.full(len(V), 0.5)
    nz = dec > 0
    out[nz] = wins[nz] / dec[nz]
    return out


def bt_theta_dense(V, alpha=1.0, max_iter=1000, tol=1e-9):
    """Vectorized regularized MM (same math as aggregators.bradley_terry_
    strengths on a COMPLETE one-game-per-pair matrix): tie = half a win,
    2*alpha anchor games at strength 1, geometric-mean normalization."""
    n = len(V)
    wins = (V > 0).sum(1) + 0.5 * ((V == 0).sum(1) - 1)   # diagonal excluded
    pi = np.ones(n)
    logpi = np.zeros(n)
    for _ in range(max_iter):
        S = 1.0 / (pi[:, None] + pi[None, :])
        denom = 2.0 * alpha / (pi + 1.0) + S.sum(1) - 1.0 / (2.0 * pi)
        new = (wins + alpha) / denom
        lognew = np.log(new)
        lognew -= lognew.mean()                            # geometric mean 1
        delta = float(np.abs(lognew - logpi).max())
        logpi = lognew
        pi = np.exp(logpi)
        if delta < tol:
            break
    return logpi


def rc_scores_dense(V, damping=0.99):
    """Rank Centrality on a complete verdict matrix. The stationary vector is
    obtained by a direct linear solve of the same teleported chain the ported
    power iteration converges to (equivalence asserted by the authors' tests)."""
    n = len(V)
    wins = (V > 0).astype(float)
    games = np.ones((n, n)) - np.eye(n)
    frac = np.zeros((n, n))
    mask = games > 0
    frac[mask] = wins.T[mask] / games[mask]
    np.fill_diagonal(frac, 0.0)
    dmax = frac.sum(axis=1).max()
    if not dmax > 0:
        dmax = 1.0
    P = frac / dmax
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(P, 1.0 - P.sum(axis=1))
    P = damping * P + (1.0 - damping) / n
    A = P.T - np.eye(n)
    A[-1, :] = 1.0                                        # sum(pi) = 1
    b = np.zeros(n)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    return np.abs(pi)


DENSE_AGGREGATORS = {
    "copeland": copeland_scores_dense,
    "winrate": winrate_scores_dense,
    "bt": bt_theta_dense,
    "rank_centrality": rc_scores_dense,
}


# ------------------------------- the runner -----------------------------------

def run_realization(n, beta, tie_model, tau, order_kind, order_rho,
                    cond_id, rep, master_seed, alpha=1.0, topk=50):
    """One realization -> one row per algorithm (list of dicts)."""
    rng = np.random.default_rng([master_seed, cond_id, rep])
    s = rng.standard_normal(n)
    true_ids = list(np.argsort(-s, kind="stable"))
    true_ranks = ranks_from_order(true_ids)
    V, tie_emp = gen_verdicts(s, beta, tie_model, tau, rng)
    input_ids, order_rho_emp = gen_input_order(s, order_kind, order_rho, rng)
    input_ranks = {rid: pos + 1 for pos, rid in enumerate(input_ids)}
    nt_rate, _, _ = nontransitivity_exact_dense((V > 0).astype(float))

    VL = V.tolist()                                       # fast scalar lookup
    win = lambda i, j: VL[i][j]                           # noqa: E731
    n_pairs = n * (n - 1) // 2

    base = {"n": n, "beta": beta, "tie_model": tie_model, "tau": tau,
            "order_kind": order_kind, "order_rho_target": order_rho,
            "order_rho_emp": order_rho_emp, "rep": rep,
            "tie_rate_emp": tie_emp, "nontransitivity": nt_rate}
    rows = []
    for algo in ALGORITHMS:
        if algo in DENSE_AGGREGATORS:
            scores_vec = DENSE_AGGREGATORS[algo](V) if algo != "bt" \
                else bt_theta_dense(V, alpha=alpha)
            scores = {i: float(scores_vec[i]) for i in range(n)}
            ranks, ordered = _ranks_from_scores(scores, list(range(n)))
            cost, kind = n_pairs, "agg"
        else:
            ordered, cost = run_sort(algo, win, input_ids, seed=rep)
            ranks = ranks_from_order(ordered)
            kind = "sort"
        t, b = topbot_overlap(ordered, true_ids, k=topk)
        rows.append({**base, "algorithm": algo, "kind": kind,
                     "rho_truth": spearman(ranks, true_ranks),
                     "rho_input": spearman(ranks, input_ranks),
                     "top": t, "bot": b, "comparisons": cost})
    return rows


def run_simulation(taus=tuple(round(0.1 * k, 1) for k in range(9)),
                   betas=(0.5, 1.5, 4.0),
                   tie_models=("const", "threshold"),
                   order_kinds=("random", "pos", "neg"),
                   reps=30, n=400, order_rho=0.5, alpha=1.0,
                   master_seed=20260705, progress=True):
    """Full grid -> long DataFrame (one row per realization x algorithm)."""
    conds = list(itertools.product(tie_models, taus, betas, order_kinds))
    rows = []
    t0 = time.time()
    total = len(conds) * reps
    done = 0
    for cond_id, (tie_model, tau, beta, order_kind) in enumerate(conds):
        for rep in range(reps):
            rows.extend(run_realization(
                n, beta, tie_model, tau, order_kind, order_rho,
                cond_id, rep, master_seed, alpha=alpha))
            done += 1
            if progress and done % 100 == 0:
                el = time.time() - t0
                print(f"  {done}/{total} realizations "
                      f"({el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left)",
                      flush=True)
    df = pd.DataFrame(rows)
    if progress:
        print(f"  done: {total} realizations, {len(df)} rows, "
              f"{time.time() - t0:.0f}s")
    return df


# ----------------- equal-budget comparison against the truth -----------------
# The real-data equal-budget comparison (Table 6) is
# scored against the judge's own reference, which favors aggregators. Here the
# same three ways of spending a quicksort budget are scored against the TRUE
# order, plus random pairs at the connectivity floor d = ln N + 3 and a
# budget curve in comparisons per object. Sparse pair sets must NOT go through
# the dense aggregators (they read a zero cell as a played tie); they use
# bt_theta_pairs, which equals aggregators.bradley_terry_strengths on
# Matrix.subset (asserted by the authors' tests).

def bt_theta_pairs(n, a, b, out, alpha=1.0, max_iter=1000, tol=1e-9):
    """Vectorized regularized MM on an arbitrary list of compared pairs:
    one game per listed pair (a[k], b[k]); out[k] = +1 if a wins, -1 if b
    wins, 0 for a tie (half a win each); 2*alpha anchor games at strength 1;
    geometric-mean normalization. Same update, scaling and stopping rule as
    aggregators.bradley_terry_strengths. Objects without comparisons keep
    only the anchor games. Returns log-strengths (numpy, length n)."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    out = np.asarray(out)
    half = 0.5 * (out == 0)
    wins = (np.bincount(a, weights=(out > 0) + half, minlength=n)
            + np.bincount(b, weights=(out < 0) + half, minlength=n))
    pi = np.ones(n)
    logpi = np.zeros(n)
    for _ in range(max_iter):
        inv = 1.0 / (pi[a] + pi[b])
        denom = (2.0 * alpha / (pi + 1.0)
                 + np.bincount(a, weights=inv, minlength=n)
                 + np.bincount(b, weights=inv, minlength=n))
        lognew = np.log((wins + alpha) / denom)
        lognew -= lognew.mean()
        delta = float(np.abs(lognew - logpi).max())
        logpi = lognew
        pi = np.exp(logpi)
        if delta < tol:
            break
    return logpi


def graph_connected(n, a, b):
    """True if the comparison graph on n nodes with edges (a[k], b[k]) is
    connected (union-find with path halving)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = n
    for x, y in zip(np.asarray(a).tolist(), np.asarray(b).tolist()):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
            comps -= 1
    return comps == 1


BUDGET_D_CURVE = (2, 4, 6, 8, 10, 12, 16, 20, 30, 40)
# fine curve: reaches below d = 2, where quicksort lands at high tie
# rates, so the equivalent budget of a sort can be read off by interpolation
BUDGET_D_CURVE_FINE = (0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 40)


def run_budget_realization(n, beta, tie_model, tau, cond_id, rep, master_seed,
                           alpha=1.0, d_curve=BUDGET_D_CURVE, topk=50,
                           baselines=False, variants=False, n_pilot=600):
    """One realization with a random input order -> one row per method:

      quicksort_order      the order quicksort produces (pivot seed = rep);
      bt_quicksort_pairs   BT on the unique pairs quicksort requested;
      bt_random_qs_budget  BT on as many uniformly random pairs;
      bt_random_conn       BT on random pairs at d = ln N + 3 per object;
      bt_random_d<d>       BT on random pairs at d per object (budget curve);
      bt_full              BT on the full matrix (ceiling).

    With baselines=True further rows follow, all from
    their own RNG streams, so the rows above are unchanged:

      <sort>_order / <sort>_coin   quicksort, merge, heapsort with the rule
                                   "do not swap" and with the coin-flip rule
                                   (one random decisive verdict per tied pair);
      quicksort_coin_bt_pairs      BT on the pairs of the coin-flip quicksort;
      davidson_random_qs_budget,   Davidson tie model on the same random pairs
      davidson_random_conn         as the BT rows of equal budget;
      repeated_qs_bt_conn / _2conn BT on pairs of repeated randomized quicksort
                                   (random input order per run) at the
                                   connectivity budget and twice it;
      bt_random_2conn              BT on random pairs at twice that budget.

    With variants=True: heapsort_order (ours;
    skipped if baselines already emitted it), heapsort_min_order (min-heap,
    no final reversal) and prp_heapsort_order (the full heapsort of the PRP
    implementation in llm-rankers, k = n); budget = unique pairs requested.

    Every row carries pilot_tie_hat: the tie rate on n_pilot uniformly random
    pairs from an own RNG stream (protocol check, Section 4.5 of the article).

    Verdicts and input order come from the same RNG stream as
    run_realization; random pairs use a separate stream, so adding budget
    levels does not change the matrix."""
    rng = np.random.default_rng([master_seed, cond_id, rep])
    s = rng.standard_normal(n)
    true_ids = list(np.argsort(-s, kind="stable"))
    true_ranks = ranks_from_order(true_ids)
    V, tie_emp = gen_verdicts(s, beta, tie_model, tau, rng)
    input_ids, _rho = gen_input_order(s, "random", 0.0, rng)
    prng = np.random.default_rng([master_seed, cond_id, rep, 1])
    iu, ju = np.triu_indices(n, 1)
    n_pairs = len(iu)
    VL = V.tolist()
    win = lambda i, j: VL[i][j]                           # noqa: E731
    ids = list(range(n))

    kp = np.random.default_rng([master_seed, cond_id, rep, 4]).choice(
        n_pairs, size=min(n_pilot, n_pairs), replace=False)
    pilot_tie_hat = float(np.mean(V[iu[kp], ju[kp]] == 0))
    base = {"n": n, "beta": beta, "error_rate": error_rate(beta),
            "tie_model": tie_model, "tau": tau, "rep": rep,
            "tie_rate_emp": tie_emp, "pilot_tie_hat": pilot_tie_hat}
    rows = []

    def emit(method, ordered, budget, d, connected=None, extra=None):
        ranks = ranks_from_order(ordered)
        t, bt_ = topbot_overlap(ordered, true_ids, k=topk)
        rows.append({**base, "method": method, "budget": int(budget),
                     "d_per_object": d, "connected": connected,
                     "rho_truth": spearman(ranks, true_ranks),
                     "top": t, "bot": bt_, **(extra or {})})

    def bt_order(a, b):
        theta = bt_theta_pairs(n, a, b, V[a, b], alpha=alpha)
        _r, ordered = _ranks_from_scores(
            {i: float(theta[i]) for i in ids}, ids)
        return ordered

    def random_pairs(budget):
        k = prng.choice(n_pairs, size=min(budget, n_pairs), replace=False)
        return iu[k], ju[k]

    # quicksort and its own pairs
    q_ordered, q_calls, q_keys = run_sort("quicksort", win, input_ids,
                                          seed=rep, record_pairs=True)
    qa = np.array([int(k.split("_")[0]) for k in q_keys])
    qb = np.array([int(k.split("_")[1]) for k in q_keys])
    bq = len(q_keys)
    traj = float(np.mean(V[qa, qb] == 0)) if bq else float("nan")
    q_extra = {"calls": q_calls, "trajectory_tie_rate": traj}
    emit("quicksort_order", q_ordered, bq, 2.0 * bq / n, None, q_extra)
    emit("bt_quicksort_pairs", bt_order(qa, qb), bq, 2.0 * bq / n,
         graph_connected(n, qa, qb), q_extra)
    ra, rb = random_pairs(bq)
    pairs_qs = (ra, rb)
    emit("bt_random_qs_budget", bt_order(ra, rb), bq, 2.0 * bq / n,
         graph_connected(n, ra, rb))
    d_conn = float(np.log(n) + 3.0)
    b_conn = int(round(n * d_conn / 2.0))
    ra, rb = random_pairs(b_conn)
    pairs_conn = (ra, rb)
    emit("bt_random_conn", bt_order(ra, rb), b_conn, d_conn,
         graph_connected(n, ra, rb))
    for d in d_curve:
        bd = int(round(n * d / 2.0))
        ra, rb = random_pairs(bd)
        emit(f"bt_random_d{d:g}", bt_order(ra, rb), bd, float(d),
             graph_connected(n, ra, rb))
    theta = bt_theta_dense(V, alpha=alpha)
    _r, full_ordered = _ranks_from_scores(
        {i: float(theta[i]) for i in ids}, ids)
    emit("bt_full", full_ordered, n_pairs, n - 1.0, True)
    if variants:
        from .baselines import heapsort_min, prp_heapsort_topk

        def counted(fn, *args):
            seen = set()

            def w(i, j):
                seen.add((i, j) if i < j else (j, i))
                return VL[i][j]
            return fn(w, *args), len(seen)

        if not baselines:
            o, c = counted(lambda w, x: run_sort("heapsort", w, x,
                                                 seed=rep)[0], input_ids)
            emit("heapsort_order", o, c, 2.0 * c / n)
        o, c = counted(heapsort_min, input_ids)
        emit("heapsort_min_order", o, c, 2.0 * c / n)
        o, c = counted(prp_heapsort_topk, input_ids, n)
        emit("prp_heapsort_order", o, c, 2.0 * c / n)
    if not baselines:
        return rows

    # ---- baselines; own RNG streams --------------------
    from .baselines import (coin_flip_matrix, davidson_theta_pairs,
                            repeated_quicksort_pairs)
    W = coin_flip_matrix(V, [master_seed, cond_id, rep, 2])
    WL = W.tolist()
    win_coin = lambda i, j: WL[i][j]                      # noqa: E731
    for algo in ("quicksort", "merge", "heapsort"):
        if algo != "quicksort":
            o, c = run_sort(algo, win, input_ids, seed=rep)
            emit(f"{algo}_order", o, c, 2.0 * c / n)
        o, c, ks = run_sort(algo, win_coin, input_ids, seed=rep,
                            record_pairs=True)
        emit(f"{algo}_coin", o, len(ks), 2.0 * len(ks) / n)
        if algo == "quicksort":
            ca = np.array([int(k.split("_")[0]) for k in ks])
            cb = np.array([int(k.split("_")[1]) for k in ks])
            emit("quicksort_coin_bt_pairs", bt_order(ca, cb), len(ks),
                 2.0 * len(ks) / n, graph_connected(n, ca, cb))

    def dav_order(a, b):
        theta, _nu = davidson_theta_pairs(n, a, b, V[a, b], alpha=alpha)
        _r, ordered = _ranks_from_scores(
            {i: float(theta[i]) for i in ids}, ids)
        return ordered

    for tag, (a_, b_), bud, d_ in (("qs_budget", pairs_qs, bq, 2.0 * bq / n),
                                   ("conn", pairs_conn, b_conn, d_conn)):
        emit(f"davidson_random_{tag}", dav_order(a_, b_), bud, d_,
             graph_connected(n, a_, b_))
    order_seed = int(np.random.default_rng(
        [master_seed, cond_id, rep, 3]).integers(1 << 30))
    for tag, mult in (("conn", 1), ("2conn", 2)):
        bud = mult * b_conn
        keys, n_runs = repeated_quicksort_pairs(win, ids, bud, seed0=rep,
                                                order_seed0=order_seed)
        ka = np.array([int(k.split("_")[0]) for k in keys])
        kb = np.array([int(k.split("_")[1]) for k in keys])
        emit(f"repeated_qs_bt_{tag}", bt_order(ka, kb), len(keys),
             2.0 * len(keys) / n, graph_connected(n, ka, kb),
             {"qs_runs": n_runs})
    ra, rb = random_pairs(2 * b_conn)
    emit("bt_random_2conn", bt_order(ra, rb), 2 * b_conn, 2 * d_conn,
         graph_connected(n, ra, rb))
    return rows


def run_budget_simulation(taus, betas, tie_models=("threshold", "const"),
                          reps=30, n=400, alpha=1.0, master_seed=20261206,
                          d_curve=BUDGET_D_CURVE, progress=True,
                          baselines=False, variants=False, n_pilot=600):
    """Grid of run_budget_realization -> long DataFrame."""
    conds = list(itertools.product(tie_models, taus, betas))
    rows = []
    t0 = time.time()
    total = len(conds) * reps
    done = 0
    for cond_id, (tie_model, tau, beta) in enumerate(conds):
        for rep in range(reps):
            rows.extend(run_budget_realization(
                n, beta, tie_model, tau, cond_id, rep, master_seed,
                alpha=alpha, d_curve=d_curve, baselines=baselines,
                variants=variants, n_pilot=n_pilot))
            done += 1
            if progress and done % 100 == 0:
                el = time.time() - t0
                print(f"  {done}/{total} realizations ({el:.0f}s elapsed, "
                      f"~{el / done * (total - done):.0f}s left)", flush=True)
    return pd.DataFrame(rows)


def suitability_table(df, rho_thresholds=(0.90, 0.95)):
    """Per (algorithm, tie_model, beta) the maximal tau at which the
    WORST-case-over-input-order mean rho_truth still clears each threshold.
    -1 means the algorithm fails already at tau=0."""
    g = (df.groupby(["algorithm", "tie_model", "beta", "tau", "order_kind"])
           ["rho_truth"].mean().reset_index())
    worst = (g.groupby(["algorithm", "tie_model", "beta", "tau"])["rho_truth"]
              .min().reset_index())
    out = []
    for (algo, tm, beta), grp in worst.groupby(["algorithm", "tie_model", "beta"]):
        grp = grp.sort_values("tau")
        row = {"algorithm": algo, "tie_model": tm, "beta": beta}
        for thr in rho_thresholds:
            ok = grp[grp.rho_truth >= thr]["tau"]
            # highest tau such that ALL taus up to it clear the threshold
            tau_max = -1.0
            for tau_ in grp.tau:
                if grp[grp.tau == tau_]["rho_truth"].iloc[0] >= thr:
                    tau_max = tau_
                else:
                    break
            row[f"tau_max_rho{thr:g}"] = tau_max
        out.append(row)
    return pd.DataFrame(out)
