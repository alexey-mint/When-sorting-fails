# -*- coding: utf-8 -*-
"""Dedicated top-k selection driven by a judge comparator. ZERO LLM calls.

Same conventions as ranklib.sorts: a winner lookup win(i, j) -> +1 / -1 / 0
(0 = tie), ids IN INPUT ORDER, tie rule "do not swap". Every function returns
a full ordering whose first k elements are the selected top k (strongest
first where the method orders them); precision@k uses only that set.

  quickselect_topk   our three-way quicksort (same pivot RNG, same partition,
                     same final reversal) that recurses only into the segment
                     containing the top-k boundary;
  heapsort_topk      our heapsort stopped after k extractions (its first k
                     outputs coincide with those of the full heapsort);
  tournament_topk    knockout tournament tree over the input order (adjacent
                     pairs, a bye for an odd element, the left element advances
                     on a tie); after each extraction the winner's leaf is
                     emptied and its path replayed (tournament sort);
  prp_heapsort_topk  the PRP heapsort of llm-rankers (ranklib.baselines).
"""
import random

from .baselines import prp_heapsort_topk                       # noqa: F401


def quickselect_topk(win, ids, k, seed=0):
    """Ascending three-way partition exactly as sorts.quicksort (pivot from
    random.Random(seed + 1), 'equal' part = pivot followed by the tied
    elements in segment order, never re-processed), but a segment is
    processed only if the boundary between the bottom n-k and the top k
    positions lies strictly inside it. Returns the array reversed, so its
    first k elements are the selected top k."""
    a = list(ids)
    n = len(a)
    b = n - k                                   # top k = positions b..n-1
    qrng = random.Random(seed + 1)

    def select(lo, hi):
        while hi - lo > 1 and lo < b < hi:
            pivot_pos = qrng.randrange(lo, hi)
            pivot = a[pivot_pos]
            less, eq, more = [], [pivot], []
            for k_ in range(lo, hi):
                if k_ == pivot_pos:
                    continue
                cid = a[k_]
                v = win(cid, pivot)
                if v > 0:
                    more.append(cid)
                elif v < 0:
                    less.append(cid)
                else:
                    eq.append(cid)
            a[lo:hi] = less + eq + more
            l_end, e_end = lo + len(less), lo + len(less) + len(eq)
            if b < l_end:
                hi = l_end                       # boundary inside 'less'
            elif b >= e_end:
                lo = e_end                       # boundary inside 'more'
            else:
                return                           # boundary in 'equal': stop

    if 0 < k < n:
        select(0, n)
    return a[::-1]


def heapsort_topk(win, ids, k):
    """sorts.heapsort with the extraction phase stopped after k steps."""
    a = list(ids)
    n = len(a)

    def siftdown(root, end):
        while True:
            l = 2 * root + 1
            r = 2 * root + 2
            if l >= end:
                return
            if r < end:
                bigger = l if win(a[l], a[r]) >= 0 else r
            else:
                bigger = l
            if win(a[bigger], a[root]) > 0:
                a[root], a[bigger] = a[bigger], a[root]
                root = bigger
            else:
                return

    for i in range(n // 2 - 1, -1, -1):
        siftdown(i, n)
    done = 0
    for end in range(n - 1, 0, -1):
        if done == k:
            break
        a[0], a[end] = a[end], a[0]
        done += 1
        if done == k:
            break
        siftdown(0, end)
    return a[::-1]


def tournament_topk(win, ids, k):
    """Knockout tournament over the input order. Leaves hold the objects in
    input order; an internal node holds the winner of its two children (the
    left one on a tie; an empty child loses). The root is the maximum; it is
    output, its leaf emptied and the path to the root replayed, k times."""
    a = list(ids)
    n = len(a)
    size = 1
    while size < n:
        size *= 2
    tree = [None] * (2 * size)
    for p, x in enumerate(a):
        tree[size + p] = x
    leaf_of = {x: size + p for p, x in enumerate(a)}

    def play(x, y):
        if x is None:
            return y
        if y is None:
            return x
        return x if win(x, y) >= 0 else y

    for node in range(size - 1, 0, -1):
        tree[node] = play(tree[2 * node], tree[2 * node + 1])
    top = []
    for _ in range(min(k, n)):
        w = tree[1]
        top.append(w)
        node = leaf_of[w]
        tree[node] = None
        node //= 2
        while node >= 1:
            tree[node] = play(tree[2 * node], tree[2 * node + 1])
            node //= 2
    chosen = set(top)
    return top + [x for x in a if x not in chosen]


TOPK_METHODS = {
    "quickselect": lambda win, ids, k, seed=0: quickselect_topk(win, ids, k,
                                                                seed=seed),
    "heapsort_topk": lambda win, ids, k, seed=0: heapsort_topk(win, ids, k),
    "prp_heapsort_topk": lambda win, ids, k, seed=0: prp_heapsort_topk(
        win, ids, k),
    "tournament": lambda win, ids, k, seed=0: tournament_topk(win, ids, k),
}


def run_topk(name, win, ids, k, seed=0):
    """Run a top-k method recording the unique canonical pairs it requests.
    Returns (ordered, n_calls, pairs) with pairs a list of (lo, hi)."""
    cnt = {"n": 0}
    seen = {}

    def counting(i, j):
        cnt["n"] += 1
        seen[(i, j) if i < j else (j, i)] = None
        return win(i, j)

    ordered = TOPK_METHODS[name](counting, list(ids), k, seed=seed)
    return ordered, cnt["n"], list(seen)


def precision_at_k(ordered, true_top):
    """|first k of ordered ∩ true top k| / k, k = len(true_top)."""
    k = len(true_top)
    return len(set(ordered[:k]) & set(true_top)) / k


# ------------------------------ experiments ----------------------------------

TOPK_NAMES = ("quickselect", "heapsort_topk", "prp_heapsort_topk",
              "tournament")


def topk_real(matrix, ks=(10, 50), n_perm=100, perm_seed0=1000,
              rand_seed0=100, alpha=1.0):
    """Top-k on one stored matrix against its full-matrix Copeland reference.
    Run p: input permutation random.Random(perm_seed0 + p) (the permutations
    of nb03), quickselect pivot seed p; for every top-k method and k the
    unique pairs it requested define the budget m, and BT is fitted on the
    first m keys of the random key order random.Random(rand_seed0 + p)
    (nested across methods). Also per run: the full quicksort (pivot seed p)
    and merge sort orders, BT on ln N + 3 and twice that many random pairs.
    BT on a sample of pairs uses Matrix.subset + bt_ranking. One row per
    (run, k, method)."""
    import math
    import random as _random
    from .aggregators import bt_ranking, copeland_ranking
    from .sorts import run_sort

    win = matrix.winner_fn()
    ids = matrix.row_ids
    n = len(ids)
    _s, _r, gold = copeland_ranking(matrix, ids)
    all_keys = list(matrix._data.keys())
    b_conn = int(round(n * (math.log(n) + 3.0) / 2.0))
    rows = []
    for p in range(n_perm):
        order = list(ids)
        _random.Random(perm_seed0 + p).shuffle(order)
        kord = _random.Random(rand_seed0 + p).sample(all_keys, len(all_keys))
        bt_cache = {}

        def bt_top(m):
            if m not in bt_cache:
                _s2, _r2, o = bt_ranking(matrix.subset(kord[:m]), ids,
                                         alpha=alpha)
                bt_cache[m] = o
            return bt_cache[m]

        q_o, _qc, q_keys = run_sort("quicksort", win, order, seed=p,
                                    record_pairs=True)
        m_o, _mc, m_keys = run_sort("merge", win, order, record_pairs=True)
        for k in ks:
            top = gold[:k]
            base = {"matrix": matrix.label, "run": p, "k": k}
            for name in TOPK_NAMES:
                o, calls, pairs = run_topk(name, win, order, k, seed=p)
                m = len(pairs)
                rows.append({**base, "method": name, "budget": m,
                             "calls": calls,
                             "precision": precision_at_k(o, top),
                             "precision_bt_equal": precision_at_k(bt_top(m),
                                                                  top)})
            for name, o, keys in (("quicksort_full", q_o, q_keys),
                                  ("merge_full", m_o, m_keys)):
                rows.append({**base, "method": name, "budget": len(keys),
                             "calls": None,
                             "precision": precision_at_k(o, top),
                             "precision_bt_equal": precision_at_k(
                                 bt_top(len(keys)), top)})
            for name, m in (("bt_random_conn", b_conn),
                            ("bt_random_2conn", 2 * b_conn)):
                rows.append({**base, "method": name, "budget": m,
                             "calls": None,
                             "precision": precision_at_k(bt_top(m), top),
                             "precision_bt_equal": None})
    return rows


def topk_sim_realization(n, beta, tau, cond_id, rep, master_seed,
                         ks=(10, 50), tie_model="threshold", alpha=1.0):
    """One simulated realization (verdicts and random input order generated
    as in simulation.run_budget_realization). Truth = top k by latent
    strength. Rows as in topk_real; random pairs are prefixes of one random
    order of all pairs from an own RNG stream."""
    import numpy as np
    from .aggregators import _ranks_from_scores
    from .simulation import (bt_theta_dense, bt_theta_pairs, error_rate,
                             gen_input_order, gen_verdicts, graph_connected)
    from .sorts import run_sort

    rng = np.random.default_rng([master_seed, cond_id, rep])
    s = rng.standard_normal(n)
    true_ids = [int(x) for x in np.argsort(-s, kind="stable")]
    V, tie_emp = gen_verdicts(s, beta, tie_model, tau, rng)
    input_ids, _rho = gen_input_order(s, "random", 0.0, rng)
    input_ids = [int(x) for x in input_ids]
    iu, ju = np.triu_indices(n, 1)
    korder = np.random.default_rng([master_seed, cond_id, rep, 1]).permutation(
        len(iu))
    VL = V.tolist()
    win = lambda i, j: VL[i][j]                             # noqa: E731
    ids = list(range(n))
    b_conn = int(round(n * (np.log(n) + 3.0) / 2.0))
    bt_cache = {}

    def bt_top(m):
        if m not in bt_cache:
            kk = korder[:m]
            a, b = iu[kk], ju[kk]
            th = bt_theta_pairs(n, a, b, V[a, b], alpha=alpha)
            _r, o = _ranks_from_scores({i: float(th[i]) for i in ids}, ids)
            bt_cache[m] = (o, graph_connected(n, a, b))
        return bt_cache[m]

    base = {"n": n, "beta": beta, "error_rate": error_rate(beta),
            "tie_model": tie_model, "tau": tau, "rep": rep,
            "tie_rate_emp": tie_emp}
    q_o, _qc, q_keys = run_sort("quicksort", win, input_ids, seed=rep,
                                record_pairs=True)
    m_o, _mc, m_keys = run_sort("merge", win, input_ids, record_pairs=True)
    th_full = bt_theta_dense(V, alpha=alpha)
    _r, full_o = _ranks_from_scores({i: float(th_full[i]) for i in ids}, ids)
    rows = []
    for k in ks:
        top = true_ids[:k]
        bk = {**base, "k": k}
        for name in TOPK_NAMES:
            o, calls, pairs = run_topk(name, win, input_ids, k, seed=rep)
            m = len(pairs)
            bo, conn = bt_top(m)
            rows.append({**bk, "method": name, "budget": m, "calls": calls,
                         "d_per_object": 2.0 * m / n,
                         "precision": precision_at_k(o, top),
                         "precision_bt_equal": precision_at_k(bo, top),
                         "bt_equal_connected": conn})
        for name, o, keys in (("quicksort_full", q_o, q_keys),
                              ("merge_full", m_o, m_keys)):
            bo, conn = bt_top(len(keys))
            rows.append({**bk, "method": name, "budget": len(keys),
                         "calls": None, "d_per_object": 2.0 * len(keys) / n,
                         "precision": precision_at_k(o, top),
                         "precision_bt_equal": precision_at_k(bo, top),
                         "bt_equal_connected": conn})
        for name, m in (("bt_random_conn", b_conn),
                        ("bt_random_2conn", 2 * b_conn)):
            bo, conn = bt_top(m)
            rows.append({**bk, "method": name, "budget": m, "calls": None,
                         "d_per_object": 2.0 * m / n,
                         "precision": precision_at_k(bo, top),
                         "precision_bt_equal": None,
                         "bt_equal_connected": conn})
        rows.append({**bk, "method": "bt_full", "budget": len(iu),
                     "calls": None, "d_per_object": n - 1.0,
                     "precision": precision_at_k(full_o, top),
                     "precision_bt_equal": None, "bt_equal_connected": True})
    return rows


def _topk_sim_job(args):
    return topk_sim_realization(*args)


def run_topk_sim(taus, betas, reps=30, n=400, ks=(10, 50),
                 master_seed=20261209, workers=1, progress=True):
    """Grid of topk_sim_realization (threshold tie model) -> long DataFrame.
    cond_id enumerates itertools.product(taus, betas); realizations are
    independent and seeded by (master_seed, cond_id, rep), so the result does
    not depend on the number of worker processes."""
    import itertools
    import time
    import pandas as pd

    conds = list(itertools.product(taus, betas))
    jobs = [(n, beta, tau, cid, rep, master_seed, tuple(ks))
            for cid, (tau, beta) in enumerate(conds) for rep in range(reps)]
    rows = []
    t0 = time.time()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_topk_sim_job, jobs, chunksize=4), 1):
                rows.extend(r)
                if progress and i % 200 == 0:
                    el = time.time() - t0
                    print(f"  {i}/{len(jobs)} realizations ({el:.0f}s, "
                          f"~{el / i * (len(jobs) - i):.0f}s left)", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            rows.extend(_topk_sim_job(job))
            if progress and i % 100 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} realizations ({el:.0f}s, "
                      f"~{el / i * (len(jobs) - i):.0f}s left)", flush=True)
    return pd.DataFrame(rows)
