# -*- coding: utf-8 -*-
"""The methods bench: all nine ranking algorithms against the Copeland
ranking of the same matrix. ZERO LLM calls.

Row order: aggregators (Copeland, win rate, BT, Rank Centrality), then
heapsort, quicksort per seed, bubble, merge, insertion.
"""
import pandas as pd

from .aggregators import (bt_ranking, copeland_ranking, rank_centrality,
                          winrate_ranking)
from .metrics import ranks_from_order, spearman, topbot_overlap
from .sorts import run_sort

AGGREGATORS = ("copeland", "winrate", "bt", "rank_centrality")
DETERMINISTIC_SORTS = ("heapsort", "bubble", "merge", "insertion")


def methods_table(matrix, qsort_seeds=(0, 1, 2), topk=50, alpha=1.0):
    """Returns (df, gold_ranks, gold_ordered). df: one row per method run —
    rho vs the matrix's own Copeland gold, top/bottom-K overlap, comparisons
    used (aggregators read every cached pair once)."""
    ids = matrix.row_ids
    n_pairs = len(matrix._data)
    cop_s, cop_r, cop_o = copeland_ranking(matrix, ids)

    rows = []

    def add(method, seed, ranks, ordered, cost, kind):
        t, b = topbot_overlap(ordered, cop_o, k=topk)
        rows.append({"matrix": matrix.label, "method": method, "seed": seed,
                     "kind": kind, "rho_vs_gold": spearman(ranks, cop_r),
                     "top": t, "bot": b, "comparisons": cost})

    add("copeland", None, cop_r, cop_o, n_pairs, "agg")
    _s, r_, o_ = winrate_ranking(matrix, ids)
    add("winrate", None, r_, o_, n_pairs, "agg")
    _s, r_, o_ = bt_ranking(matrix, ids, alpha=alpha)
    add("bt", None, r_, o_, n_pairs, "agg")
    _s, r_, o_ = rank_centrality(matrix, ids)
    add("rank_centrality", None, r_, o_, n_pairs, "agg")

    win = matrix.winner_fn()
    ordered, n = run_sort("heapsort", win, ids)
    add("heapsort", None, ranks_from_order(ordered), ordered, n, "sort")
    for sd in qsort_seeds:
        ordered, n = run_sort("quicksort", win, ids, seed=sd)
        add("quicksort", sd, ranks_from_order(ordered), ordered, n, "sort")
    for name in ("bubble", "merge", "insertion"):
        ordered, n = run_sort(name, win, ids)
        add(name, None, ranks_from_order(ordered), ordered, n, "sort")

    return pd.DataFrame(rows), cop_r, cop_o
