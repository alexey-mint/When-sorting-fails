# -*- coding: utf-8 -*-
"""Mechanism of heapsort under ties (Table S10). ZERO LLM calls.

Heapsort has two phases: the build phase (heapify) and the extraction phase
(the root is swapped with the last leaf, then sifted down). Under the rule
"do not swap" a tie stops a sift-down. The phase ablation answers which
phase produces the negative correlation with the truth: ties are resolved by
an oracle (the true order in the simulation, the Copeland reference on the
real matrices) in the build phase only, in the extraction phase only, in
both, or in neither.

`heapsort_phases` with the same comparator in both phases is exactly
`ranklib.sorts.heapsort` (asserted by the authors' tests)."""
import itertools
import random

import numpy as np
import pandas as pd

from .metrics import ranks_from_order, spearman
from .simulation import beta_for_error, error_rate, gen_input_order, gen_verdicts

ABLATIONS = ("none", "build", "extract", "both")


def heapsort_phases(win_build, win_extract, ids, record=None, heap_out=None):
    """Our heapsort (max-heap, ascending, final reversal) with separate
    comparators for the build and the extraction phase. If `record` is a
    list, one tuple (stuck, element_now_at_root) is appended per extraction:
    stuck = the swapped-in element stayed at the root (the sift-down made no
    exchange), so it is the next element to be extracted. If `heap_out` is
    a list, it receives the array after the build phase."""
    a = list(ids)
    n = len(a)

    def siftdown(root, end, win):
        moved = False
        while True:
            l, r = 2 * root + 1, 2 * root + 2
            if l >= end:
                return moved
            bigger = l if (r >= end or win(a[l], a[r]) >= 0) else r
            if win(a[bigger], a[root]) > 0:
                a[root], a[bigger] = a[bigger], a[root]
                root = bigger
                moved = True
            else:
                return moved

    for i in range(n // 2 - 1, -1, -1):
        siftdown(i, n, win_build)
    if heap_out is not None:
        heap_out.extend(a)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        moved = siftdown(0, end, win_extract)
        if record is not None and end > 1:
            record.append((not moved, a[0]))
    return a[::-1]


def prp_heapsort_stuck_share(win, ids):
    """Share of extractions in which the swapped-in element stays at the root
    under the sift-down of the PRP implementation in llm-rankers (parent
    compared with the left child, then the current maximum with the right
    child, exchange only on a strict win)."""
    a = list(ids)
    n = len(a)

    def heapify(end, root):
        moved = False
        while True:
            largest = root
            l, r = 2 * root + 1, 2 * root + 2
            if l < end and win(a[l], a[largest]) > 0:
                largest = l
            if r < end and win(a[r], a[largest]) > 0:
                largest = r
            if largest == root:
                return moved
            a[root], a[largest] = a[largest], a[root]
            root = largest
            moved = True

    for i in range(n // 2 - 1, -1, -1):
        heapify(n, i)
    stuck = []
    for end in range(n - 1, 1, -1):
        a[0], a[end] = a[end], a[0]
        stuck.append(not heapify(end, 0))
    return float(np.mean(stuck))


def _ablation_rows(win, oracle, ids, true_ranks):
    """rho for the four ablations + stuck statistics of the plain run."""
    comps = {"none": (win, win), "build": (oracle, win),
             "extract": (win, oracle), "both": (oracle, oracle)}
    out = {}
    for k in ABLATIONS:
        rec = [] if k == "none" else None
        heap = [] if k in ("none", "build") else None
        wb, we = comps[k]
        o = heapsort_phases(wb, we, ids, rec, heap)
        out[f"rho_{k}"] = spearman(ranks_from_order(o), true_ranks)
        if heap is not None:
            # array after the build phase: position 0 (root) = "strongest"
            out[f"rho_heap_{k}"] = spearman(ranks_from_order(heap), true_ranks)
        if rec is not None:
            n = len(ids)
            st = np.array([s for s, _ in rec])
            pct = np.array([true_ranks[e] / n for _, e in rec])  # 1/n = best
            out["stuck_share"] = float(st.mean())
            out["root_pct_stuck"] = float(pct[st].mean()) if st.any() else np.nan
            out["root_pct_moved"] = float(pct[~st].mean()) if (~st).any() else np.nan
    out["prp_stuck_share"] = prp_heapsort_stuck_share(win, ids)
    return out


def run_heap_mechanism_sim(taus, betas, tie_models=("threshold", "const"),
                           reps=30, n=400, master_seed=20261208,
                           progress=True):
    """Phase ablation in the simulation (oracle = true order), random input
    order. One row per realization."""
    rows = []
    conds = list(itertools.product(tie_models, taus, betas))
    for cond_id, (tm, tau, beta) in enumerate(conds):
        for rep in range(reps):
            rng = np.random.default_rng([master_seed, cond_id, rep])
            s = rng.standard_normal(n)
            true_ids = list(np.argsort(-s, kind="stable"))
            tr = ranks_from_order(true_ids)
            V, tie_emp = gen_verdicts(s, beta, tm, tau, rng)
            inp, _ = gen_input_order(s, "random", 0.0, rng)
            VL = V.tolist()

            def win(i, j):
                return VL[i][j]

            def oracle(i, j):
                v = VL[i][j]
                return v if v != 0 else (1 if s[i] > s[j] else -1)

            rows.append({"tie_model": tm, "tau": tau, "beta": beta,
                         "error_rate": error_rate(beta), "rep": rep,
                         "tie_rate_emp": tie_emp,
                         **_ablation_rows(win, oracle, inp, tr)})
        if progress:
            print(f"  {tm} tau={tau} beta={beta:.2f} done", flush=True)
    return pd.DataFrame(rows)


def run_heap_mechanism_real(mats, n_perm=100, perm_seed0=1000):
    """Phase ablation on the real matrices (oracle = Copeland reference of
    the full matrix) over the permutations of experiment E2."""
    from .aggregators import copeland_ranking
    from .matrix import matrix_stats
    rows = []
    for label, m in mats.items():
        ids = m.row_ids
        n = m.n_items
        win = m.winner_fn()
        _s, gold_r, _o = copeland_ranking(m, ids)
        tie = matrix_stats(m)["tie_rate"]

        def oracle(i, j, win=win, gold_r=gold_r):
            v = win(i, j)
            return v if v != 0 else (1 if gold_r[i] < gold_r[j] else -1)

        for p in range(n_perm):
            perm = list(range(n))
            random.Random(perm_seed0 + p).shuffle(perm)
            rows.append({"matrix": label, "tie_rate": tie, "perm_id": p,
                         **_ablation_rows(win, oracle, perm, gold_r)})
    return pd.DataFrame(rows)


__all__ = ["heapsort_phases", "prp_heapsort_stuck_share",
           "run_heap_mechanism_sim", "run_heap_mechanism_real", "ABLATIONS",
           "beta_for_error"]
