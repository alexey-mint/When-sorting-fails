# -*- coding: utf-8 -*-
"""Budget experiments: accuracy vs number of comparisons. ZERO LLM calls.

budget_curve:
`random.Random(seed).sample(list(matrix._data.keys()), int(rate * n))` over
the file-ordered key list, then Bradley-Terry on the subset. Trajectory
replay: the pairs requested by quicksort -> BT.
"""
import random

import pandas as pd

from .aggregators import bt_ranking
from .metrics import ranks_from_order, spearman, topbot_overlap
from .sorts import run_sort

BUDGET_RATES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)


def budget_curve(matrix, gold_ranks, gold_ordered, rates=BUDGET_RATES,
                 seeds=(0, 1, 2), topk=50, alpha=1.0):
    """Random-pair subsets -> BT -> agreement with the matrix's own gold.
    Returns a long DataFrame: one row per (rate, seed)."""
    all_keys = list(matrix._data.keys())
    row_ids = matrix.row_ids
    rows = []
    for rate in rates:
        for sd in seeds:
            keys = random.Random(sd).sample(all_keys, int(rate * len(all_keys)))
            sub = matrix.subset(keys)
            _s, r_, o_ = bt_ranking(sub, row_ids, alpha=alpha)
            t, b = topbot_overlap(o_, gold_ordered, k=topk)
            rows.append({"matrix": matrix.label, "rate": rate, "seed": sd,
                         "n_pairs": len(keys), "rho": spearman(r_, gold_ranks),
                         "top": t, "bot": b})
    return pd.DataFrame(rows)


def summarize_budget_curve(df):
    """Aggregate per rate: mean/min/max rho, mean top/bottom overlap."""
    g = df.groupby(["matrix", "rate"])
    out = g.agg(n_pairs=("n_pairs", "first"),
                rho_mean=("rho", "mean"), rho_min=("rho", "min"),
                rho_max=("rho", "max"), top_mean=("top", "mean"),
                bot_mean=("bot", "mean")).reset_index()
    return out


def quicksort_trajectory_bt(matrix, gold_ranks, gold_ordered, seeds=(0, 1, 2),
                            topk=50, alpha=1.0, random_control=True):
    """Replay quicksort on the full matrix recording the pairs it asked
    about; compare three rankings of the SAME budget: (a) the sort's own
    order, (b) BT on the sort's pairs, (c) BT on an equal-size random pair
    sample (seeds 100+sd; mean behavior reported per row). One row per seed."""
    win = matrix.winner_fn()
    ids = matrix.row_ids
    all_keys = list(matrix._data.keys())
    rows = []
    for sd in seeds:
        ordered, n_cmp, keys = run_sort("quicksort", win, ids, seed=sd,
                                        record_pairs=True)
        sort_ranks = ranks_from_order(ordered)
        _s, r_bt, o_bt = bt_ranking(matrix.subset(keys), ids, alpha=alpha)
        t_s, b_s = topbot_overlap(ordered, gold_ordered, k=topk)
        t_b, b_b = topbot_overlap(o_bt, gold_ordered, k=topk)
        row = {"matrix": matrix.label, "seed": sd, "n_pairs": len(keys),
               "n_comparisons": n_cmp,
               "rho_sort": spearman(sort_ranks, gold_ranks),
               "rho_bt_on_pairs": spearman(r_bt, gold_ranks),
               "top_sort": t_s, "bot_sort": b_s,
               "top_bt": t_b, "bot_bt": b_b}
        if random_control:
            rk = random.Random(100 + sd).sample(all_keys, len(keys))
            _s2, r_rnd, o_rnd = bt_ranking(matrix.subset(rk), ids, alpha=alpha)
            row["rho_bt_random_equal"] = spearman(r_rnd, gold_ranks)
        rows.append(row)
    return pd.DataFrame(rows)


def quicksort_equal_budget(matrix, gold_ranks, gold_ordered, n_runs=30,
                           input_order="perm", perm_seed0=1000,
                           rand_seed0=100, topk=50, alpha=1.0):
    """Table 6 with confidence intervals: n_runs
    quicksort runs; each run r uses pivot seed r and, for input_order="perm",
    the input permutation random.Random(perm_seed0 + r) (the permutations of
    nb03), for "file" the file order. Per run: the sort's order, BT on the
    sort's unique pairs, BT on an equal number of random pairs
    (random.Random(rand_seed0 + r)). One row per run."""
    win = matrix.winner_fn()
    ids = matrix.row_ids
    all_keys = list(matrix._data.keys())
    rows = []
    for r in range(n_runs):
        order = list(ids)
        if input_order == "perm":
            random.Random(perm_seed0 + r).shuffle(order)
        elif input_order != "file":
            raise ValueError(f"unknown input_order {input_order!r}")
        ordered, n_cmp, keys = run_sort("quicksort", win, order, seed=r,
                                        record_pairs=True)
        _s, r_bt, o_bt = bt_ranking(matrix.subset(keys), ids, alpha=alpha)
        rk = random.Random(rand_seed0 + r).sample(all_keys, len(keys))
        _s2, r_rnd, o_rnd = bt_ranking(matrix.subset(rk), ids, alpha=alpha)
        row = {"matrix": matrix.label, "input_order": input_order, "run": r,
               "pivot_seed": r,
               "perm_seed": perm_seed0 + r if input_order == "perm" else None,
               "n_pairs": len(keys), "n_comparisons": n_cmp}
        for tag, rr, oo in (("sort", ranks_from_order(ordered), ordered),
                            ("bt_on_pairs", r_bt, o_bt),
                            ("bt_random_equal", r_rnd, o_rnd)):
            t, b = topbot_overlap(oo, gold_ordered, k=topk)
            row[f"rho_{tag}"] = spearman(rr, gold_ranks)
            row[f"top_{tag}"] = t
            row[f"bot_{tag}"] = b
        rows.append(row)
    return pd.DataFrame(rows)
