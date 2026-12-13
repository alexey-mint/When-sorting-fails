# -*- coding: utf-8 -*-
"""Experiment runners. ZERO LLM calls.

Each runner takes a PARAMS dict, computes, saves artifacts via ranklib.runlog
(CSV tables, figures, report.txt, one record in runs_log.jsonl) and returns
the key DataFrames.

Mapping to the article (S = supplement):
  run_matrix_stats             nb01  Table 1
  run_algorithms_bench         nb02  one run per matrix on the file order
  run_input_order              nb03  Tables 2, 4, S2; Figs. 3, S1
  run_budget_curves            nb04  Table 5; Fig. S5
  run_simulation_experiment    nb05  Tables 3, S3, S4; Figs. 1, S4
  run_batch_test_analysis      nb06  Table 9
  run_threshold_analysis       nb07  Fig. 2; Figs. S2, S3; Tables S5-S7
  run_equal_budget_real        nb14  Table 6
  run_baselines_real           nb15  Tables S15, S16
  run_implementation_variants  nb16  Tables S8, S17 (heapsort variants)
  run_equal_budget_experiment  nb15, nb18  Tables 7, S9, S11-S14
  run_heap_mechanism           nb19  Table S10
  run_topk_experiment          nb22  Tables 8, S17, S18
  run_scale_experiment         nb23  Table S19
"""
import json
import math
import os
import random

import numpy as np
import pandas as pd

from .aggregators import (bt_ranking, bt_strengths_se, copeland_ranking,
                          rank_centrality, winrate_ranking)
from .bench import methods_table
from .budget import (BUDGET_RATES, budget_curve, quicksort_trajectory_bt,
                     summarize_budget_curve)
from .matrix import Matrix, matrix_stats, position_bias_rate
from .metrics import (input_order_ranks, nontransitivity_exact,
                      nontransitivity_sampled, ranks_from_order, spearman,
                      topbot_overlap)
from .runlog import ROOT, Run
from .sorts import run_sort
from . import figures, published, validate
from .simulation import run_simulation, suitability_table

DEFAULT_DATA = os.path.join(ROOT, "data")
SORT_NAMES = ("heapsort", "quicksort", "bubble", "merge", "insertion")
AGG_FNS = {"copeland": copeland_ranking, "winrate": winrate_ranking,
           "bt": bt_ranking, "rank_centrality": rank_centrality}


def _plt():
    return figures.get_pyplot()


def load_manifest(data_dir=DEFAULT_DATA):
    with open(os.path.join(data_dir, "MANIFEST.json"), encoding="utf-8") as f:
        return json.load(f)


def _selected_matrices(man, labels):
    """[(label, basename)] in MANIFEST order. labels=None -> the published
    matrices ("matrices") only; matrices added later ("matrices_extra") are
    included only when requested by label, so that default runs keep the
    original set."""
    out = list(man["matrices"].items())
    if labels is not None:
        out += list(man.get("matrices_extra", {}).items())
        out = [(lb, b) for lb, b in out if lb in labels]
    return out


def load_matrices(data_dir=DEFAULT_DATA, labels=None):
    """{label: Matrix} for the requested labels (None = the published
    matrices; extra matrices only by label)."""
    man = load_manifest(data_dir)
    return {label: Matrix.from_jsonl(os.path.join(data_dir, base), label=label)
            for label, base in _selected_matrices(man, labels)}


def matrix_paths(data_dir, labels=None):
    man = load_manifest(data_dir)
    return [os.path.join(data_dir, base)
            for _label, base in _selected_matrices(man, labels)]


def find_collection_record(data_dir, cache_basename):
    """Last completed collection record whose cache_path matches the cache file
    (exact model ids / call counts / durations for Table 1)."""
    recs = []
    for fname in ("collection_log.jsonl",):
        p = os.path.join(data_dir, fname)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cp = rec.get("cache_path") or ""
                if (os.path.basename(cp) == cache_basename
                        and rec.get("status") == "completed"):
                    recs.append(rec)
    return recs[-1] if recs else None


# ================================ nb01 =======================================

def run_matrix_stats(params):
    """Table 1: authoritative per-matrix statistics recomputed from the caches +
    collection metadata from the collection log. Returns (stats_df, table1_df)."""
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    sample = params.get("NONTRANS_SAMPLE", 2000)
    seed = params.get("NONTRANS_SEED", 0)
    mats = load_matrices(data_dir, labels)
    run = Run("nb01_matrix_stats", params,
              inputs=matrix_paths(data_dir, labels))

    rows = []
    for label, m in mats.items():
        run.log(f"-- {label}: {len(m._data)} pairs, {m.n_items} items")
        st = matrix_stats(m)
        ids = m.row_ids
        nt_ex, nt_triples, nt_cycles = nontransitivity_exact(m, ids)
        nt_s, nt_s_tot = nontransitivity_sampled(m, ids, sample=sample,
                                                 seed=seed)
        pb, n_bi = position_bias_rate(m)
        cop_s, _r, _o = copeland_ranking(m, ids)
        se = bt_strengths_se(m, ids)
        sev = sorted(se.values())
        rec = find_collection_record(data_dir, os.path.basename(m.path)) or {}
        st.update({
            "nontrans_exact": nt_ex, "nontrans_triples": nt_triples,
            "nontrans_cycles": nt_cycles,
            "nontrans_sampled": nt_s, "nontrans_sampled_n": nt_s_tot,
            "position_bias": pb if st["mode"] == "bidirectional" else None,
            "copeland_min": min(cop_s.values()),
            "copeland_max": max(cop_s.values()),
            "copeland_zeros": sum(1 for v in cop_s.values() if v == 0),
            "bt_se_median": sev[len(sev) // 2],
            "bt_se_p90": sev[int(len(sev) * 0.9)],
            # collection metadata
            "model": rec.get("model"), "backend": rec.get("backend"),
            "prompt_version": rec.get("prompt_version"),
            "order_mode_collected": rec.get("order_mode"),
            "n_llm_calls_collected": rec.get("n_llm_calls"),
            "eq_rate_collected": rec.get("eq_rate"),
            "disagreement_rate_collected": rec.get("disagreement_rate"),
            "collector_version": rec.get("core_version"),
            "duration_hours_collected": (rec.get("duration_seconds") or 0) / 3600
            or None,
            "started_at_collected": rec.get("started_at"),
        })
        if rec.get("n_llm_calls") and rec["n_llm_calls"] != st["n_calls"]:
            run.log(f"   NB: recomputed n_calls={st['n_calls']} != runs_log "
                    f"n_llm_calls={rec['n_llm_calls']} (retries/unparsed)")
        rows.append(st)

    df = pd.DataFrame(rows)
    run.save_table(df, "matrix_stats.csv")

    # Article table-1 view
    t1 = df[["label", "model", "prompt_version", "mode", "n_calls",
             "tie_rate", "tie_mutual_E", "tie_disagree",
             "nontrans_exact", "nontrans_sampled", "position_bias"]].copy()
    for c in ("tie_rate", "tie_mutual_E", "tie_disagree", "nontrans_exact",
              "nontrans_sampled", "position_bias"):
        t1[c] = (t1[c] * 100).round(2)
    run.save_table(t1, "table1_view.csv")
    run.log("\nTable 1 (percent):")
    run.log(t1.to_string(index=False))
    run.finish({r["label"]: {"tie_rate": round(r["tie_rate"], 4),
                             "nontrans_exact": round(r["nontrans_exact"], 5)}
                for r in rows})
    return df, t1, run


# ================================ nb02 =======================================

def run_algorithms_bench(params):
    """Nine algorithms x all matrices -> long df + pivot.
    VALIDATE=True enforces the published-report gates."""
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    qsort_seeds = tuple(params.get("QSORT_SEEDS", (0, 1, 2)))
    topk = params.get("TOPK", 50)
    validate_flag = params.get("VALIDATE", True)
    mats = load_matrices(data_dir, labels)
    run = Run("nb02_algorithms_bench", params,
              inputs=matrix_paths(data_dir, labels))

    dfs, tie_rates, checks = [], {}, []
    for label, m in mats.items():
        run.log(f"-- bench on {label} ...")
        df, _gr, _go = methods_table(m, qsort_seeds=qsort_seeds, topk=topk)
        dfs.append(df)
        tie_rates[label] = matrix_stats(m)["tie_rate"]
        if validate_flag and label in published.METHODS:
            cs = validate.validate_methods(df, label)
            checks.extend(cs)
            run.log(f"   gates: {sum(ok for _, ok, _ in cs)}/{len(cs)} ok")
    long = pd.concat(dfs, ignore_index=True)
    long["tie_rate"] = long["matrix"].map(tie_rates)
    run.save_table(long, "methods_long.csv")

    # table-3 pivot: quicksort collapsed to min-max across seeds
    def _cell(g):
        lo, hi = g.rho_vs_gold.min(), g.rho_vs_gold.max()
        return f"{lo:+.3f}" if len(g) == 1 else f"{lo:+.3f}..{hi:+.3f}"
    piv = (long.groupby(["method", "matrix"])
               .apply(_cell, include_groups=False).unstack("matrix"))
    order = ["copeland", "bt", "rank_centrality", "winrate",
             "quicksort", "merge", "heapsort", "insertion", "bubble"]
    piv = piv.reindex(order)
    run.save_table(piv.reset_index(), "table3_view.csv")
    run.log("\nTable 3 (ρ to the reference ranking of the same matrix):")
    run.log(piv.to_string())

    # supplementary figure: rho vs tie rate per algorithm
    fig = figures.fig_methods_vs_tie_rate(long)
    run.save_fig(fig, "fig_methods_vs_tie_rate")
    _plt().close(fig)

    if validate_flag and checks:
        validate.assert_all(checks, "nb02 gates")
        run.log(f"\nAll {len(checks)} validation gates passed.")
    run.finish({"n_rows": len(long),
                "gates_passed": len(checks) if validate_flag else None})
    return long, piv, run


# ================================ nb03 =======================================

def run_input_order(params):
    """Correlation of the extracted rank with the input order + control
    by N_PERM random permutations of the input order."""
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    n_perm = params.get("N_PERM", 100)
    perm_seed0 = params.get("PERM_SEED0", 1000)
    qsort_seed = params.get("QSORT_SEED", 0)
    topk = params.get("TOPK", 50)
    mats = load_matrices(data_dir, labels)
    run = Run("nb03_input_order", params,
              inputs=matrix_paths(data_dir, labels))

    rows = []
    for label, m in mats.items():
        st = matrix_stats(m)
        ids = m.row_ids
        n = m.n_items
        win = m.winner_fn()
        _s, gold_r, gold_o = copeland_ranking(m, ids)
        run.log(f"-- {label} (tie rate {st['tie_rate']:.1%}): actual order + "
                f"{n_perm} permutations ...")

        # aggregators: extracted once (input-order invariant)
        agg_ranks = {}
        for name, fn in AGG_FNS.items():
            _sc, r_, o_ = fn(m, ids)
            agg_ranks[name] = (r_, o_)

        def emit(algo, kind, perm_id, order_ids, ranks, ordered, cost):
            t, b = topbot_overlap(ordered, gold_o, k=topk)
            rows.append({
                "matrix": label, "tie_rate": st["tie_rate"], "algorithm": algo,
                "kind": kind, "perm_id": perm_id,
                "rho_gold": spearman(ranks, gold_r),
                "rho_input": spearman(ranks, input_order_ranks(order_ids)),
                "top": t, "bot": b, "comparisons": cost})

        # actual file order (perm_id = -1)
        file_order = list(range(n))
        for name in SORT_NAMES:
            ordered, cost = run_sort(name, win, file_order, seed=qsort_seed)
            emit(name, "sort", -1, file_order, ranks_from_order(ordered),
                 ordered, cost)
        for name, (r_, o_) in agg_ranks.items():
            emit(name, "agg", -1, file_order, r_, o_, len(m._data))

        # permutations
        for p in range(n_perm):
            perm = list(range(n))
            random.Random(perm_seed0 + p).shuffle(perm)
            for name in SORT_NAMES:
                ordered, cost = run_sort(name, win, perm, seed=qsort_seed)
                emit(name, "sort", p, perm, ranks_from_order(ordered),
                     ordered, cost)
            for name, (r_, o_) in agg_ranks.items():
                # ranks fixed; rho_input vs the current permutation = the null
                emit(name, "agg", p, perm, r_, o_, len(m._data))

    long = pd.DataFrame(rows)
    run.save_table(long, "input_order_long.csv")

    perms = long[long.perm_id >= 0]
    summ = (perms.groupby(["matrix", "tie_rate", "algorithm", "kind"])
            .agg(rho_input_mean=("rho_input", "mean"),
                 rho_input_std=("rho_input", "std"),
                 rho_input_q05=("rho_input", lambda x: x.quantile(0.05)),
                 rho_input_q95=("rho_input", lambda x: x.quantile(0.95)),
                 rho_gold_mean=("rho_gold", "mean"),
                 rho_gold_std=("rho_gold", "std"),
                 rho_gold_q05=("rho_gold", lambda x: x.quantile(0.05)),
                 rho_gold_q95=("rho_gold", lambda x: x.quantile(0.95)))
            .reset_index())
    actual = (long[long.perm_id == -1]
              .rename(columns={"rho_input": "rho_input_actual",
                               "rho_gold": "rho_gold_actual"})
              [["matrix", "algorithm", "rho_input_actual", "rho_gold_actual"]])
    summ = summ.merge(actual, on=["matrix", "algorithm"])
    run.save_table(summ, "input_order_summary.csv")
    run.log(summ.round(3).to_string(index=False))

    # figure 3: (A) rho_input vs tie rate; (B) rho_gold spread under perms
    fig = figures.fig3_input_order(summ)
    run.save_fig(fig, "fig3_input_order")
    _plt().close(fig)

    run.finish({"n_rows": len(long), "n_perm": n_perm})
    return long, summ, run


# ================================ nb04 =======================================

def run_budget_curves(params):
    """Random-pair budget curves per matrix + quicksort-trajectory
    BT comparison. VALIDATE=True enforces the published gates."""
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    rates = tuple(params.get("RATES", BUDGET_RATES))
    seeds = tuple(params.get("SEEDS", (0, 1, 2)))
    topk = params.get("TOPK", 50)
    validate_flag = params.get("VALIDATE", True)
    trajectory = params.get("TRAJECTORY", True)
    mats = load_matrices(data_dir, labels)
    run = Run("nb04_budget_curves", params,
              inputs=matrix_paths(data_dir, labels))

    longs, summaries, trajs, checks = [], [], [], []
    tie_rates = {}
    for label, m in mats.items():
        run.log(f"-- budget curve on {label} ...")
        ids = m.row_ids
        _s, gold_r, gold_o = copeland_ranking(m, ids)
        df = budget_curve(m, gold_r, gold_o, rates=rates, seeds=seeds,
                          topk=topk)
        longs.append(df)
        s = summarize_budget_curve(df)
        summaries.append(s)
        tie_rates[label] = matrix_stats(m)["tie_rate"]
        if validate_flag and label in published.BUDGET_CURVES \
                and set(published.BUDGET_CURVES[label]) <= set(rates) \
                and seeds == (0, 1, 2):
            cs = validate.validate_budget(s, label)
            checks.extend(cs)
            run.log(f"   gates: {sum(ok for _, ok, _ in cs)}/{len(cs)} ok")
        if trajectory:
            t = quicksort_trajectory_bt(m, gold_r, gold_o, seeds=seeds,
                                        topk=topk)
            trajs.append(t)
            if validate_flag and label in published.QSORT_TRAJECTORY_BT \
                    and seeds == (0, 1, 2):
                cs = validate.validate_trajectory(t, label)
                checks.extend(cs)
                run.log(f"   trajectory gates: "
                        f"{sum(ok for _, ok, _ in cs)}/{len(cs)} ok")

    long = pd.concat(longs, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary["tie_rate"] = summary["matrix"].map(tie_rates)
    run.save_table(long, "budget_long.csv")
    run.save_table(summary, "budget_summary.csv")
    run.log("\nAccuracy-budget curves (summary):")
    run.log(summary.round(4).to_string(index=False))
    tdf = None
    if trajs:
        tdf = pd.concat(trajs, ignore_index=True)
        run.save_table(tdf, "qsort_trajectory_bt.csv")
        run.log("\nBT on the quicksort pairs vs random pairs:")
        run.log(tdf.round(4).to_string(index=False))

    # figure 1: rho and bottom-50 vs budget share
    fig = figures.fig1_budget(summary, topk=topk)
    run.save_fig(fig, "fig1_budget")
    _plt().close(fig)

    if validate_flag and checks:
        validate.assert_all(checks, "nb04 gates")
        run.log(f"\nAll {len(checks)} validation gates passed.")
    run.finish({"matrices": list(mats), "gates_passed": len(checks) or None})
    return long, summary, tdf, run


# ================================ nb05 =======================================

def field_points_from_results(stats_csv, bench_csv):
    """Field overlay points for the simulation figures: (tie_rate, rho) per
    sort algorithm per matrix, read from nb01/nb02 output tables."""
    st = pd.read_csv(stats_csv)
    be = pd.read_csv(bench_csv)
    be = be[be.kind == "sort"]
    g = (be.groupby(["matrix", "method"])["rho_vs_gold"].mean().reset_index()
           .merge(st[["label", "tie_rate"]], left_on="matrix",
                  right_on="label"))
    return g[["matrix", "method", "tie_rate", "rho_vs_gold"]]


def run_simulation_experiment(params):
    """The controlled simulation over the grid of Section 3.7. Returns
    (long_df, summary_df, suitability_df)."""
    quick = params.get("QUICK", False)
    kw = dict(
        taus=tuple(params.get("TAUS", tuple(round(0.1 * k, 1)
                                            for k in range(9)))),
        betas=tuple(params.get("BETAS", (0.5, 1.5, 4.0))),
        tie_models=tuple(params.get("TIE_MODELS", ("const", "threshold"))),
        order_kinds=tuple(params.get("ORDER_KINDS", ("random", "pos", "neg"))),
        reps=params.get("REPS", 30),
        n=params.get("N", 400),
        order_rho=params.get("ORDER_RHO", 0.5),
        alpha=params.get("ALPHA", 1.0),
        master_seed=params.get("MASTER_SEED", 20260705),
    )
    if quick:
        kw.update(taus=(0.0, 0.2, 0.4, 0.6, 0.8), betas=(1.5,),
                  tie_models=("threshold",), reps=params.get("REPS_QUICK", 3))
    run = Run(params.get("NB_ID", "nb05_simulation"),
              {**params, "effective_grid": kw})
    run.log(f"grid: {kw}")
    df = run_simulation(**kw)
    run.save_table(df, "simulation_long.csv")

    summary = (df.groupby(["tie_model", "beta", "order_kind", "tau",
                           "algorithm", "kind"])
               .agg(rho_truth_mean=("rho_truth", "mean"),
                    rho_truth_std=("rho_truth", "std"),
                    rho_input_mean=("rho_input", "mean"),
                    rho_input_std=("rho_input", "std"),
                    top_mean=("top", "mean"), bot_mean=("bot", "mean"),
                    tie_emp_mean=("tie_rate_emp", "mean"),
                    nontrans_mean=("nontransitivity", "mean"),
                    comparisons_mean=("comparisons", "mean"))
               .reset_index())
    run.save_table(summary, "simulation_summary.csv")
    suit = suitability_table(df, rho_thresholds=tuple(
        params.get("RHO_THRESHOLDS", (0.90, 0.95))))
    run.save_table(suit, "suitability.csv")
    run.log("\nSuitability thresholds (max τ under the worst input order):")
    run.log(suit.to_string(index=False))

    field = None
    if params.get("FIELD_STATS_CSV") and params.get("FIELD_BENCH_CSV"):
        field = field_points_from_results(params["FIELD_STATS_CSV"],
                                          params["FIELD_BENCH_CSV"])
        run.save_table(field, "field_points.csv")

    plt = _plt()

    # figure 2: degradation curves — one standalone figure per beta
    built = figures.fig2_degradation(summary, field_df=field)
    for suffix, fig in (built.items() if isinstance(built, dict)
                        else [(None, built)]):
        run.save_fig(fig, f"fig2_degradation_{suffix}" if suffix
                     else "fig2_degradation")
        plt.close(fig)

    # figure 2b: the mechanism — rho to the INPUT order under 'pos' ordering
    fig = figures.fig2b_input_leak(summary)
    if fig is not None:
        run.save_fig(fig, "fig2b_input_leak")
        plt.close(fig)

    # figure 2c: suitability heatmap (worst-case mean rho), beta mid
    fig = figures.fig2c_suitability(summary)
    run.save_fig(fig, "fig2c_suitability")
    plt.close(fig)

    run.finish({"rows": len(df), "grid": {k: str(v) for k, v in kw.items()},
                "quick": quick})
    return df, summary, suit, run


# ================================ nb06 =======================================

def _mcnemar_exact_p(b, c):
    """Two-sided exact McNemar p-value: X ~ Binom(b+c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def _two_prop_z(x1, x2, n):
    """z for equality of two shares measured on the same n of pairs."""
    p1, p2 = x1 / n, x2 / n
    pool = (x1 + x2) / (2 * n)
    se = math.sqrt(max(pool * (1 - pool) * 2 / n, 1e-300))
    z = (p1 - p2) / se
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, p


def run_batch_test_analysis(params):
    """Clean single-vs-batched feeding test on a fixed pair list.
    Requires the two caches of the batch test; prints the
    collection spec and exits gracefully while they are absent."""
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    pairs_csv = params.get("PAIRS_CSV") or os.path.join(
        data_dir, "batch_test", "pairs.csv")
    cache_single = params.get("CACHE_SINGLE")
    cache_batch = params.get("CACHE_BATCH")

    missing = [p for p in (cache_single, cache_batch)
               if not p or not os.path.exists(p)]
    if missing:
        print("The batch-test data are missing. Two verdict files are needed for the same")
        print("list of pairs (data/batch_test/pairs.csv, 1500 canonical pairs,")
        print("750 groups of 2 pairs with a common object):")
        print("  A: one pair per call - Gemma4:26, instruction auth_v3,")
        print("     order_mode='bidirectional', batch_size=1;")
        print("  B: batches of 2 - the same pairs in the same order, batch_size=2,")
        print("     a batch = one value of the batch_group column.")
        print("Give the two files in PARAMS: CACHE_SINGLE / CACHE_BATCH.")
        return None, None, None

    pairs = pd.read_csv(pairs_csv)
    keys = list(pairs.pair_key)
    m1 = Matrix.from_jsonl(cache_single, label="single")
    m2 = Matrix.from_jsonl(cache_batch, label="batch2")
    run = Run("nb06_batch_test", params,
              inputs=[pairs_csv, cache_single, cache_batch])

    have1 = [k for k in keys if k in m1._data]
    have2 = [k for k in keys if k in m2._data]
    run.log(f"pairs in list: {len(keys)}; in single cache: {len(have1)}; "
            f"in batch cache: {len(have2)}")
    common = [k for k in keys if k in m1._data and k in m2._data]

    def outcome(rec):
        w = rec.get("winner")
        return "tie" if w is None else f"w{w}"

    changed = dec_to_tie = tie_to_dec = 0
    for k in common:
        o1, o2 = outcome(m1._data[k]), outcome(m2._data[k])
        if o1 != o2:
            changed += 1
        if o1 != "tie" and o2 == "tie":
            dec_to_tie += 1
        if o1 == "tie" and o2 != "tie":
            tie_to_dec += 1
    p_mcnemar = _mcnemar_exact_p(dec_to_tie, tie_to_dec)
    run.log(f"changed aggregated outcome: {changed}/{len(common)} "
            f"({changed / len(common):.1%})")
    run.log(f"transitions decisive→tie: {dec_to_tie}, tie→decisive: "
            f"{tie_to_dec}; McNemar exact p = {p_mcnemar:.4g}")

    s1 = matrix_stats(m1.subset(common, label="single"))
    s2 = matrix_stats(m2.subset(common, label="batch2"))
    rows = []
    for field in ("tie_rate", "tie_mutual_E", "tie_disagree"):
        x1 = round(s1[field] * len(common))
        x2 = round(s2[field] * len(common))
        z, p = _two_prop_z(x1, x2, len(common))
        rows.append({"metric": field, "single": s1[field],
                     "batched": s2[field], "z": z, "p": p})
        run.log(f"{field}: {s1[field]:.3f} vs {s2[field]:.3f}  "
                f"(z={z:+.2f}, p={p:.4g})")
    shares = pd.DataFrame(rows)
    run.save_table(shares, "shares.csv")

    ids = sorted({int(x) for k in common for x in k.split("_")})
    _s, r1, _o = bt_ranking(m1.subset(common), ids)
    _s, r2, _o = bt_ranking(m2.subset(common), ids)
    rho_bt = spearman(r1, r2)
    run.log(f"Spearman between the BT rankings of the two regimes "
            f"(over {len(ids)} participating objects): {rho_bt:+.4f}")

    summary = {"n_pairs": len(common), "changed_share": changed / len(common),
               "mcnemar_p": p_mcnemar, "rho_bt_modes": rho_bt}
    run.save_json(summary, "summary.json")
    run.finish(summary)
    return shares, summary, run


# ================================ nb07 =======================================

def run_threshold_analysis(params):
    """Applicability thresholds of the sorting algorithms in practical units.

    Input: simulation_long.csv of the competence x tie-rate sweep. Output: a
    table of thresholds with confidence intervals, the critical error rates and
    the figure "error rate -> maximum tolerable tie rate" for a family of
    accuracy criteria. ZERO LLM calls.
    """
    from .thresholds import critical_error_rate, estimate_thresholds

    sim_dir = params["SIM_RUN"]
    criteria = tuple(params.get("CRITERIA", (0.95, 0.90, 0.85)))
    algorithms = tuple(params.get("ALGORITHMS",
                                  ("quicksort", "merge", "heapsort")))
    order_kind = params.get("ORDER_KIND", "random")
    n_boot = params.get("N_BOOT", 2000)
    seed = params.get("BOOT_SEED", 20260918)

    long_path = os.path.join(sim_dir, "simulation_long.csv")
    run = Run("nb07_thresholds", params, inputs=[long_path])
    long_df = pd.read_csv(long_path)
    run.log(f"source: {os.path.basename(sim_dir)}, rows {len(long_df)}")

    th = estimate_thresholds(long_df, criteria=criteria, n_boot=n_boot,
                             seed=seed)
    th["errors_per_100"] = (th.error_rate * 100).round(2)
    run.save_table(th, "thresholds.csv")

    zrows = []
    for algo in sorted(set(th.algorithm)):
        z = critical_error_rate(long_df, criteria=criteria,
                                order_kind=order_kind, sorts=(algo,))
        z["algorithm"] = algo
        zrows.append(z)
    zdf = pd.concat(zrows, ignore_index=True)
    zdf["critical_errors_per_100"] = (zdf.critical_error_rate * 100).round(2)
    run.save_table(zdf, "critical_error_rates.csv")

    run.log("")
    run.log("Critical error rate (the criterion is not met even without ties):")
    piv = zdf[zdf.algorithm.isin(algorithms)].pivot(
        index="algorithm", columns="criterion",
        values="critical_errors_per_100")
    run.log(piv.to_string())

    # Shared axis limits: the figures of the algorithms are separate, and
    # without this matplotlib would scale each to its own data - heapsort, with
    # the smallest thresholds, would look as roomy as quicksort.
    xlim = ylim = None
    if params.get("SHARED_AXES", True):
        xlim, ylim = figures.threshold_axis_limits(
            th, zdf, algorithms, order_kind=order_kind, criteria=criteria)
        run.log(f"shared axes: x={tuple(round(v, 2) for v in xlim)}, "
                f"y={tuple(round(v, 3) for v in ylim)}")

    for algo in algorithms:
        run.log("")
        run.log(f"Maximum tolerable tie rate, {algo}, order {order_kind}:")
        sub = th[(th.algorithm == algo) & (th.order_kind == order_kind)]
        view = sub.pivot(index="errors_per_100", columns="criterion",
                         values="tau_star")
        run.log(view.round(3).to_string())
        fig = figures.fig_threshold_curves(th, zdf, algorithm=algo,
                                           order_kind=order_kind,
                                           criteria=criteria,
                                           xlim=xlim, ylim=ylim)
        run.save_fig(fig, f"fig_thresholds_{algo}")
        _plt().close(fig)

    run.finish({"algorithms": list(algorithms),
                "criteria": list(criteria),
                "critical_error_rates": {
                    a: {str(c): float(v) for c, v in row.items()}
                    for a, row in piv.iterrows()}})
    return th, zdf, run


# ================================ nb13 =======================================

def _t975(df):
    """Two-sided 95 % Student quantile (Cornish-Fisher expansion of the normal
    quantile; error < 1e-3 for df >= 5)."""
    z = 1.959963984540054
    df = float(df)
    return (z + (z ** 3 + z) / (4 * df)
            + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z)
            / (384 * df ** 3))


def _mean_ci(x):
    x = pd.Series(x).dropna()
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    if n < 2:
        return m, float("nan"), n
    return m, _t975(n - 1) * float(x.std(ddof=1)) / math.sqrt(n), n


_CELL = ["tie_model", "beta", "error_rate", "tau"]
_SORT_ROWS = ("quicksort_order", "bt_quicksort_pairs", "merge_order",
              "heapsort_order", "heapsort_min_order", "prp_heapsort_order")


def _curve_cols(d_curve):
    return [f"bt_random_d{d:g}" for d in d_curve]


def equivalent_budget_table(df, d_curve, n_boot=1000, seed=0):
    """Efficiency of a sort in comparisons per object.

    For each grid cell the mean budget curve rho(d) of random pairs + BT is
    inverted at the sort's mean rho: d_eq is the number of comparisons per
    object at which random pairs + BT become as accurate as the sort, and
    efficiency = d_eq / d_sort (> 1: the sort spends its comparisons better).
    The curve is made monotone (running maximum) before linear interpolation.
    If the sort's rho lies below the curve at its lowest d, d_eq < d_min and
    the reported efficiency d_min / d_sort is an UPPER bound ("lt"); above
    the curve at its highest d it is a LOWER bound ("gt"). The 95 % interval
    is a percentile bootstrap over realizations (curve and sort resampled
    together); censored resamples enter at their bound."""
    D = np.asarray(d_curve, float)
    cols = _curve_cols(d_curve)
    rng = np.random.default_rng(seed)
    recs = []
    for k, g in df.groupby(_CELL):
        piv = g.pivot(index="rep", columns="method", values="rho_truth")
        dpiv = g.pivot(index="rep", columns="method", values="d_per_object")
        if not set(cols) <= set(piv.columns):
            continue
        C = piv[cols].to_numpy()
        nrep = len(C)
        boots = rng.integers(0, nrep, size=(n_boot, nrep))
        for m in _SORT_ROWS:
            if m not in piv.columns:
                continue
            r = piv[m].to_numpy()
            dq = dpiv[m].to_numpy()

            def est(idx):
                cur = np.maximum.accumulate(C[idx].mean(axis=0))
                cur = cur + 1e-12 * np.arange(len(cur))   # strictly increasing
                rr, dd = r[idx].mean(), dq[idx].mean()
                if rr < cur[0]:
                    return "lt", D[0], D[0] / dd
                if rr > cur[-1]:
                    return "gt", D[-1], D[-1] / dd
                de = float(np.interp(rr, cur, D))
                return "ok", de, de / dd

            st, de, ef = est(np.arange(nrep))
            bs = [est(b) for b in boots]
            be = np.array([x[2] for x in bs])
            recs.append({**dict(zip(_CELL, k)), "method": m,
                         "rho_sort": float(r.mean()), "d_sort": float(dq.mean()),
                         "status": st, "d_eq": de, "efficiency": ef,
                         "eff_lo": float(np.percentile(be, 2.5)),
                         "eff_hi": float(np.percentile(be, 97.5)),
                         "boot_censored_share":
                             float(np.mean([x[0] != "ok" for x in bs])),
                         "share_eff_gt1": float(np.mean(be > 1.0))})
    return pd.DataFrame(recs)


def fixed_budget_table(df, d_curve, ref="quicksort_order"):
    """Random pairs + BT at a FIXED budget d0 = the mean quicksort budget at
    the lowest tau of the same (tie model, beta) against quicksort at every
    tau. The curve of each realization is interpolated linearly at
    d0, so the difference is paired within the realization."""
    D = np.asarray(d_curve, float)
    cols = _curve_cols(d_curve)
    tau0 = df["tau"].min()
    q0 = (df[(df.method == ref) & (df.tau == tau0)]
          .groupby(["tie_model", "beta"])["d_per_object"].mean())
    recs = []
    for k, g in df.groupby(_CELL):
        d0 = float(q0.loc[(k[0], k[1])])
        piv = g.pivot(index="rep", columns="method", values="rho_truth")
        rnd = np.array([np.interp(d0, D, row) for row in piv[cols].to_numpy()])
        diff = rnd - piv[ref].to_numpy()
        m, ci, n = _mean_ci(diff)
        recs.append({**dict(zip(_CELL, k)), "d0": d0,
                     "rho_random_d0": float(rnd.mean()),
                     "rho_ref": float(piv[ref].mean()), "n_real": n,
                     "diff_mean": m, "diff_ci95": ci,
                     "ref_significantly_better": bool(m + ci < 0),
                     "random_significantly_better": bool(m - ci > 0)})
    return pd.DataFrame(recs)


def protocol_sim_table(df, tau_max=0.2):
    """The protocol of Section 4.5 on the simulation, assuming the judge is
    KNOWN to be strong at every error level: quicksort if the pilot tie rate
    <= tau_max, otherwise random pairs + BT at d = ln N + 3. Per cell: share
    of quicksort decisions, rho of the protocol, of both options, and the
    mean loss against the better option of the same realization."""
    recs = []
    for k, g in df.groupby(_CELL):
        piv = g.pivot(index="rep", columns="method", values="rho_truth")
        hat = g[g.method == "quicksort_order"].set_index("rep")["pilot_tie_hat"]
        dq = g[g.method == "quicksort_order"]["d_per_object"].mean()
        qs, cn = piv["quicksort_order"], piv["bt_random_conn"]
        use_qs = hat.reindex(piv.index) <= tau_max
        chosen = qs.where(use_qs, cn)
        m, ci, n = _mean_ci(chosen)
        recs.append({**dict(zip(_CELL, k)), "pilot_tau_hat_mean":
                     float(hat.mean()), "share_quicksort": float(use_qs.mean()),
                     "rho_protocol": m, "rho_protocol_ci95": ci,
                     "rho_quicksort": float(qs.mean()), "d_quicksort": float(dq),
                     "rho_random_conn": float(cn.mean()),
                     "loss_vs_best": float((np.maximum(qs, cn) - chosen).mean())})
    return pd.DataFrame(recs)


def run_equal_budget_experiment(params):
    """The three ways of spending a quicksort budget,
    random pairs at d = ln N + 3 and a budget curve, all scored against the
    TRUE order of the simulation. Returns (long_df, summary_df, paired_df,
    run)."""
    from .simulation import (BUDGET_D_CURVE, beta_for_error,
                             run_budget_simulation)
    betas = list(params.get("BETAS", []))
    for e in params.get("ERROR_LEVELS", []):
        betas.append(beta_for_error(e / 100.0))
    betas = sorted(set(betas), reverse=True)
    kw = dict(taus=tuple(params.get("TAUS")), betas=tuple(betas),
              tie_models=tuple(params.get("TIE_MODELS",
                                          ("threshold", "const"))),
              reps=params.get("REPS", 30), n=params.get("N", 400),
              alpha=params.get("ALPHA", 1.0),
              master_seed=params.get("MASTER_SEED", 20261206),
              baselines=bool(params.get("BASELINES", False)),
              variants=bool(params.get("VARIANTS", False)),
              d_curve=tuple(params.get("D_CURVE", BUDGET_D_CURVE)),
              n_pilot=int(params.get("N_PILOT", 600)))
    run = Run(params.get("NB_ID", "nb13_equal_budget"),
              {**params, "effective_grid": kw})
    run.log(f"grid: {kw}")
    df = run_budget_simulation(**kw)
    run.save_table(df, "equal_budget_long.csv")

    keys = ["tie_model", "beta", "error_rate", "tau", "method"]
    recs = []
    for k, g in df.groupby(keys):
        m, ci, n = _mean_ci(g["rho_truth"])
        recs.append({**dict(zip(keys, k)), "n_real": n,
                     "rho_mean": m, "rho_ci95": ci,
                     "rho_std": float(g["rho_truth"].std(ddof=1)),
                     "top_mean": float(g["top"].mean()),
                     "bot_mean": float(g["bot"].mean()),
                     "budget_mean": float(g["budget"].mean()),
                     "d_mean": float(g["d_per_object"].mean()),
                     "connected_share": float(g["connected"].astype(float)
                                              .mean())
                     if g["connected"].notna().any() else float("nan"),
                     "tie_rate_emp": float(g["tie_rate_emp"].mean())})
    summary = pd.DataFrame(recs)
    run.save_table(summary, "equal_budget_summary.csv")

    # paired differences per realization against the quicksort order
    piv = df.pivot_table(index=["tie_model", "beta", "error_rate", "tau",
                                "rep"], columns="method",
                         values="rho_truth").reset_index()
    comparisons = [(m_, "quicksort_order") for m_ in
                   ("bt_random_qs_budget", "bt_quicksort_pairs",
                    "bt_random_conn")]
    if kw["baselines"]:
        comparisons += [
            ("quicksort_coin", "quicksort_order"),
            ("merge_coin", "merge_order"),
            ("heapsort_coin", "heapsort_order"),
            ("quicksort_coin_bt_pairs", "bt_quicksort_pairs"),
            ("davidson_random_qs_budget", "bt_random_qs_budget"),
            ("davidson_random_conn", "bt_random_conn"),
            ("repeated_qs_bt_conn", "bt_random_conn"),
            ("repeated_qs_bt_2conn", "bt_random_2conn")]
    if kw["variants"]:
        comparisons += [("heapsort_min_order", "heapsort_order"),
                        ("prp_heapsort_order", "heapsort_order")]
    precs = []
    for k, g in piv.groupby(["tie_model", "beta", "error_rate", "tau"]):
        base = dict(zip(["tie_model", "beta", "error_rate", "tau"], k))
        for other, ref in comparisons:
            diff = g[other] - g[ref]
            m, ci, n = _mean_ci(diff)
            precs.append({**base, "method": other, "vs": ref, "n_real": n,
                          "diff_mean": m, "diff_ci95": ci,
                          "share_ref_better": float((diff < 0).mean()),
                          "ref_significantly_better": bool(m + ci < 0),
                          "method_significantly_better": bool(m - ci > 0)})
    paired = pd.DataFrame(precs)
    run.save_table(paired, "equal_budget_paired.csv")

    eq = paired[paired.method == "bt_random_qs_budget"]
    run.log("\nEqual budget (BT on random pairs − quicksort order), "
            "threshold tie model:")
    tab = (eq[eq.tie_model == "threshold"]
           .assign(eps=lambda x: (100 * x.error_rate).round(1))
           .pivot_table(index="eps", columns="tau", values="diff_mean"))
    run.log(tab.to_string(float_format="%.3f"))
    run.log(f"\ncells where quicksort is significantly better: "
            f"{int(eq.ref_significantly_better.sum())} of {len(eq)}; "
            f"where BT on random pairs is significantly better: "
            f"{int(eq.method_significantly_better.sum())}")

    def thr_pivot(t, col, method=None):
        t = t[t.tie_model == "threshold"]
        if method is not None:
            t = t[t.method == method]
        return (t.assign(eps=lambda x: (100 * x.error_rate).round(1))
                 .pivot_table(index="eps", columns="tau", values=col))

    eff = equivalent_budget_table(df, kw["d_curve"])
    run.save_table(eff, "equal_budget_efficiency.csv")
    run.log("\nBudget of quicksort, comparisons per object (threshold tie model):")
    run.log(thr_pivot(eff, "d_sort", "quicksort_order")
            .to_string(float_format="%.1f"))
    run.log("\nEfficiency of quicksort d_equiv / d_quicksort (threshold "
            "tie model; censored cells give a bound):")
    run.log(thr_pivot(eff, "efficiency", "quicksort_order")
            .to_string(float_format="%.2f"))
    fixed = fixed_budget_table(df, kw["d_curve"])
    run.save_table(fixed, "equal_budget_fixed.csv")
    run.log("\nFixed budget (BT on random pairs at d0 = budget of "
            "quicksort at the smallest tau − quicksort), threshold tie model:")
    run.log(thr_pivot(fixed, "diff_mean").to_string(float_format="%.3f"))
    proto = protocol_sim_table(df)
    run.save_table(proto, "equal_budget_protocol.csv")
    run.log("\nProtocol (pilot, threshold 0.2): share of decisions “quicksort”, "
            "threshold tie model:")
    run.log(thr_pivot(proto, "share_quicksort").to_string(float_format="%.2f"))
    run.finish({"rows": len(df), "cells": len(eq),
                "quicksort_better_cells":
                    int(eq.ref_significantly_better.sum()),
                "random_bt_better_cells":
                    int(eq.method_significantly_better.sum())})
    return df, summary, paired, run


# ================================ nb14 =======================================

def _sign_test_p(diff):
    """Exact two-sided sign test (zeros dropped)."""
    pos = int((diff > 0).sum())
    neg = int((diff < 0).sum())
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * p)


def run_equal_budget_real(params):
    """Table 6 on the real matrices with N_RUNS quicksort
    runs per matrix (random input orders as in nb03, plus the file order),
    means with 95 % CIs, paired differences and an exact sign test.
    Reference = full-matrix Copeland of the same judge, as in Table 6."""
    from .budget import quicksort_equal_budget
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    n_runs = params.get("N_RUNS", 30)
    orders = tuple(params.get("INPUT_ORDERS", ("perm", "file")))
    mats = load_matrices(data_dir, labels)
    run = Run(params.get("NB_ID", "nb14_equal_budget_real"), params,
              inputs=matrix_paths(data_dir, labels))
    parts = []
    for label, m in mats.items():
        _s, gold_r, gold_o = copeland_ranking(m, m.row_ids)
        for io in orders:
            run.log(f"-- {label}, input order {io}: {n_runs} runs ...")
            df = quicksort_equal_budget(m, gold_r, gold_o, n_runs=n_runs,
                                        input_order=io,
                                        perm_seed0=params.get("PERM_SEED0",
                                                              1000),
                                        rand_seed0=params.get("RAND_SEED0",
                                                              100))
            df["tie_rate"] = matrix_stats(m)["tie_rate"]
            parts.append(df)
    long = pd.concat(parts, ignore_index=True)
    run.save_table(long, "equal_budget_real_long.csv")

    recs, precs = [], []
    for (label, io), g in long.groupby(["matrix", "input_order"]):
        base = {"matrix": label, "input_order": io,
                "tie_rate": float(g["tie_rate"].iloc[0]),
                "budget_min": int(g["n_pairs"].min()),
                "budget_max": int(g["n_pairs"].max()),
                "budget_mean": float(g["n_pairs"].mean())}
        for tag in ("sort", "bt_on_pairs", "bt_random_equal"):
            mn, ci, n = _mean_ci(g[f"rho_{tag}"])
            recs.append({**base, "method": tag, "n_runs": n,
                         "rho_mean": mn, "rho_ci95": ci,
                         "rho_min": float(g[f"rho_{tag}"].min()),
                         "rho_max": float(g[f"rho_{tag}"].max()),
                         "bot_mean": float(g[f"bot_{tag}"].mean()),
                         "top_mean": float(g[f"top_{tag}"].mean())})
        for a, b in (("bt_random_equal", "sort"),
                     ("bt_random_equal", "bt_on_pairs"),
                     ("bt_on_pairs", "sort")):
            diff = g[f"rho_{a}"] - g[f"rho_{b}"]
            mn, ci, n = _mean_ci(diff)
            precs.append({**base, "method": a, "vs": b, "n_runs": n,
                          "diff_mean": mn, "diff_ci95": ci,
                          "share_method_better": float((diff > 0).mean()),
                          "sign_test_p": _sign_test_p(diff)})
    summary = pd.DataFrame(recs)
    paired = pd.DataFrame(precs)
    run.save_table(summary, "equal_budget_real_summary.csv")
    run.save_table(paired, "equal_budget_real_paired.csv")
    run.log("\nMean ρ to the reference (95 % CI):")
    run.log(summary.pivot_table(index=["input_order", "matrix"],
                                columns="method", values="rho_mean")
            .to_string(float_format="%.3f"))
    run.log("\nPaired differences:")
    run.log(paired.to_string(index=False, float_format="%.4f"))
    run.finish({"matrices": list(mats), "n_runs": n_runs})
    return long, summary, paired, run


# ================================ nb15 =======================================

def _pair_arrays(matrix, keys):
    """(a, b, out) arrays for the given cache keys: out = +1 if a (smaller id)
    wins, -1 if b wins, 0 for a tie."""
    a, b, out = [], [], []
    for k in keys:
        x, y = (int(t) for t in k.split("_"))
        w = matrix._data[k].get("winner")
        a.append(x)
        b.append(y)
        out.append(0 if w is None else (1 if w == x else -1))
    return a, b, out


def _theta_ranking(theta, ids):
    from .aggregators import _ranks_from_scores
    return _ranks_from_scores({i: float(theta[i]) for i in ids}, ids)


def run_baselines_real(params):
    """Baselines on the real matrices (reference = full-matrix
    Copeland of the same judge):
      A  Table 2: Davidson on the full matrix; the five sorts with the
         coin-flip tie rule over the nb03 permutations (coin seed = perm id);
      B  Table 5: random pairs at fixed fractions — BT, Davidson on the same
         pairs, BT on pairs of repeated randomized quicksort (input order
         reshuffled per run) at the same budget;
      C  Table 6: over the nb14 runs (same permutations, pivot seeds and
         random pairs) — coin-flip quicksort order and BT on its pairs,
         Davidson on the equal-budget random pairs."""
    from .baselines import (coin_flip_win, davidson_theta_pairs,
                            repeated_quicksort_pairs)
    from .simulation import bt_theta_pairs
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    n_perm = params.get("N_PERM", 100)
    perm_seed0 = params.get("PERM_SEED0", 1000)
    rates = tuple(params.get("RATES", (0.01, 0.02, 0.05, 0.10)))
    n_budget_seeds = params.get("BUDGET_SEEDS", 10)
    n_runs = params.get("N_RUNS", 30)
    topk = params.get("TOPK", 50)
    mats = load_matrices(data_dir, labels)
    run = Run(params.get("NB_ID", "nb15_baselines_real"), params,
              inputs=matrix_paths(data_dir, labels))
    A, B, C = [], [], []
    for label, m in mats.items():
        ids = m.row_ids
        n = m.n_items
        win = m.winner_fn()
        keys_all = m.keys()
        tie = matrix_stats(m)["tie_rate"]
        _s, gold_r, gold_o = copeland_ranking(m, ids)

        def score(ranks, ordered):
            t, b_ = topbot_overlap(ordered, gold_o, k=topk)
            return spearman(ranks, gold_r), t, b_

        # ---- A: full matrix ---------------------------------------------------
        a, b, out = _pair_arrays(m, keys_all)
        th, nu = davidson_theta_pairs(n, a, b, out)
        r_, o_ = _theta_ranking(th, ids)
        rho, t, b_ = score(r_, o_)
        A.append({"matrix": label, "tie_rate": tie, "method": "davidson",
                  "rule": "full", "perm_id": -1, "rho_gold": rho, "top": t,
                  "bot": b_, "davidson_nu": nu, "rho_input": float("nan")})
        run.log(f"-- {label}: Davidson full nu={nu:.3f} rho={rho:.4f}; "
                f"coin-flip sorts over {n_perm} permutations ...")
        for p in [-1] + list(range(n_perm)):
            order = list(range(n))
            if p >= 0:
                random.Random(perm_seed0 + p).shuffle(order)
            wc = None
            for name in SORT_NAMES:
                wc = coin_flip_win(win, 7000 + p + 1)  # same coins per perm
                ordered, cost = run_sort(name, wc, order, seed=0)
                rk = ranks_from_order(ordered)
                rho, t, b_ = score(rk, ordered)
                A.append({"matrix": label, "tie_rate": tie, "method": name,
                          "rule": "coin", "perm_id": p, "rho_gold": rho,
                          "top": t, "bot": b_, "comparisons": cost,
                          "rho_input": spearman(rk, input_order_ranks(order))})
        # ---- B: fixed fractions ---------------------------------------------
        run.log(f"   budget fractions {rates} x {n_budget_seeds} seeds ...")
        for rate in rates:
            bud = int(round(rate * len(keys_all)))
            for sd in range(n_budget_seeds):
                rk_ = random.Random(sd).sample(keys_all, bud)
                a, b, out = _pair_arrays(m, rk_)
                for meth, th in (
                        ("bt_random", bt_theta_pairs(n, a, b, out)),
                        ("davidson_random",
                         davidson_theta_pairs(n, a, b, out)[0])):
                    r_, o_ = _theta_ranking(th, ids)
                    rho, t, b_ = score(r_, o_)
                    B.append({"matrix": label, "tie_rate": tie, "rate": rate,
                              "budget": bud, "seed": sd, "method": meth,
                              "rho_gold": rho, "top": t, "bot": b_})
                qk, nr = repeated_quicksort_pairs(win, ids, bud, seed0=sd,
                                                  order_seed0=5000 + 100 * sd)
                a, b, out = _pair_arrays(m, qk)
                r_, o_ = _theta_ranking(bt_theta_pairs(n, a, b, out), ids)
                rho, t, b_ = score(r_, o_)
                B.append({"matrix": label, "tie_rate": tie, "rate": rate,
                          "budget": len(qk), "seed": sd,
                          "method": "repeated_qs_bt", "rho_gold": rho,
                          "top": t, "bot": b_, "qs_runs": nr})
        # ---- C: the nb14 runs ------------------------------------------------
        run.log(f"   equal budget, {n_runs} runs ...")
        for r in range(n_runs):
            order = list(ids)
            random.Random(perm_seed0 + r).shuffle(order)
            _o, _c, qkeys = run_sort("quicksort", win, order, seed=r,
                                     record_pairs=True)
            rk_ = random.Random(100 + r).sample(keys_all, len(qkeys))
            a, b, out = _pair_arrays(m, rk_)
            r_, o_ = _theta_ranking(davidson_theta_pairs(n, a, b, out)[0], ids)
            rho, t, b_ = score(r_, o_)
            C.append({"matrix": label, "tie_rate": tie, "run": r,
                      "method": "davidson_random_equal",
                      "budget": len(qkeys), "rho_gold": rho, "top": t,
                      "bot": b_})
            wc = coin_flip_win(win, 9000 + r)
            ordered, _c2, ckeys = run_sort("quicksort", wc, order, seed=r,
                                           record_pairs=True)
            rho, t, b_ = score(ranks_from_order(ordered), ordered)
            C.append({"matrix": label, "tie_rate": tie, "run": r,
                      "method": "quicksort_coin_order", "budget": len(ckeys),
                      "rho_gold": rho, "top": t, "bot": b_})
            # BT on the coin-flip run's pairs uses the TRUE cached verdicts
            a, b, out = _pair_arrays(m, ckeys)
            r_, o_ = _theta_ranking(bt_theta_pairs(n, a, b, out), ids)
            rho, t, b_ = score(r_, o_)
            C.append({"matrix": label, "tie_rate": tie, "run": r,
                      "method": "quicksort_coin_bt_pairs",
                      "budget": len(ckeys), "rho_gold": rho, "top": t,
                      "bot": b_})
    dA, dB, dC = (pd.DataFrame(x) for x in (A, B, C))
    run.save_table(dA, "baselines_full_long.csv")
    run.save_table(dB, "baselines_budget_long.csv")
    run.save_table(dC, "baselines_equal_budget_long.csv")

    pa = dA[dA.perm_id >= 0].groupby(["matrix", "method", "rule"]).agg(
        rho_gold_mean=("rho_gold", "mean"), rho_gold_std=("rho_gold", "std"),
        rho_input_mean=("rho_input", "mean"),
        rho_input_std=("rho_input", "std"),
        comparisons_mean=("comparisons", "mean")).reset_index()
    pa = pd.concat([pa, dA[dA.method == "davidson"][
        ["matrix", "method", "rule", "rho_gold", "davidson_nu"]].rename(
        columns={"rho_gold": "rho_gold_mean"})], ignore_index=True)
    recs = []
    for k, g in dB.groupby(["matrix", "rate", "method"]):
        mn, ci, nn = _mean_ci(g["rho_gold"])
        recs.append({"matrix": k[0], "rate": k[1], "method": k[2],
                     "budget_mean": float(g["budget"].mean()),
                     "rho_mean": mn, "rho_ci95": ci, "n": nn,
                     "bot_mean": float(g["bot"].mean())})
    pb = pd.DataFrame(recs)
    recs = []
    for k, g in dC.groupby(["matrix", "method"]):
        mn, ci, nn = _mean_ci(g["rho_gold"])
        recs.append({"matrix": k[0], "method": k[1],
                     "budget_mean": float(g["budget"].mean()),
                     "rho_mean": mn, "rho_ci95": ci, "n": nn})
    pc = pd.DataFrame(recs)
    run.save_table(pa, "baselines_full_summary.csv")
    run.save_table(pb, "baselines_budget_summary.csv")
    run.save_table(pc, "baselines_equal_budget_summary.csv")
    run.log("\nA. Full matrix / coin-flip rule (mean over permutations):")
    run.log(pa.to_string(index=False, float_format="%.3f"))
    run.log("\nB. Fixed fractions of pairs:")
    run.log(pb.pivot_table(index=["matrix", "rate"], columns="method",
                           values="rho_mean").to_string(float_format="%.3f"))
    run.log("\nC. Budget of one quicksort run (30 runs):")
    run.log(pc.to_string(index=False, float_format="%.3f"))
    run.finish({"matrices": list(mats)})
    return dA, dB, dC, run


# ================================ nb16 =======================================

def run_implementation_variants(params):
    """Dependence on the implementation. Over the nb03
    permutations (pivot seed 0): quicksort without the final reversal and a
    min-heap heapsort against ours; the heapsort of the PRP implementation
    (llm-rankers) with its comparator (a win only if both presentation orders
    agree; on unidirectional matrices the stored verdict) for the full order
    and top-k extraction, plus our heapsort with the PRP comparator to
    separate the tie set from the sift-down. Reference = full-matrix Copeland
    of the same judge (our winner rule)."""
    from .baselines import (heapsort_min, prp_heapsort_topk, prp_winner_fn,
                            quicksort_desc)
    from .sorts import heapsort, quicksort
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    n_perm = params.get("N_PERM", 100)
    perm_seed0 = params.get("PERM_SEED0", 1000)
    ks = tuple(params.get("TOPK_LIST", (10, 50)))
    mats = load_matrices(data_dir, labels)
    run = Run(params.get("NB_ID", "nb16_implementation_variants"), params,
              inputs=matrix_paths(data_dir, labels))
    rows, ties = [], []
    for label, m in mats.items():
        ids = m.row_ids
        n = m.n_items
        win = m.winner_fn()
        wprp = prp_winner_fn(m)
        tr_prp = sum(1 for k in m.keys()
                     if wprp(*(int(t) for t in k.split("_"))) == 0) / len(m)
        tie = matrix_stats(m)["tie_rate"]
        ties.append({"matrix": label, "tie_rate": tie,
                     "tie_rate_prp_rule": tr_prp})
        _s, gold_r, gold_o = copeland_ranking(m, ids)
        run.log(f"-- {label}: tie rate {tie:.3f}, under the PRP rule "
                f"{tr_prp:.3f}; {n_perm} permutations ...")
        variants = {
            "quicksort": lambda o: quicksort(win, o, seed=0),
            "quicksort_desc": lambda o: quicksort_desc(win, o, seed=0),
            "heapsort": lambda o: heapsort(win, o),
            "heapsort_min": lambda o: heapsort_min(win, o),
            "heapsort_prp_comparator": lambda o: heapsort(wprp, o),
            "prp_heapsort": lambda o: prp_heapsort_topk(wprp, o, n),
        }
        for k in ks:
            variants[f"prp_heapsort_top{k}"] = (
                lambda o, k=k: prp_heapsort_topk(wprp, o, k))
        for p in range(n_perm):
            order = list(range(n))
            random.Random(perm_seed0 + p).shuffle(order)
            inp = input_order_ranks(order)
            for name, fn in variants.items():
                ordered = fn(order)
                rk = ranks_from_order(ordered)
                row = {"matrix": label, "tie_rate": tie, "variant": name,
                       "perm_id": p, "rho_gold": spearman(rk, gold_r),
                       "rho_input": spearman(rk, inp)}
                for k in ks:
                    row[f"prec_at_{k}"] = len(set(ordered[:k])
                                              & set(gold_o[:k])) / k
                rows.append(row)
    long = pd.DataFrame(rows)
    run.save_table(long, "variants_long.csv")
    run.save_table(pd.DataFrame(ties), "variants_tie_rates.csv")
    agg = {"rho_gold_mean": ("rho_gold", "mean"),
           "rho_gold_std": ("rho_gold", "std"),
           "rho_input_mean": ("rho_input", "mean"),
           "rho_input_std": ("rho_input", "std")}
    for k in ks:
        agg[f"prec_at_{k}_mean"] = (f"prec_at_{k}", "mean")
    summ = long.groupby(["matrix", "tie_rate", "variant"]).agg(**agg)\
        .reset_index()
    run.save_table(summ, "variants_summary.csv")
    run.log(pd.DataFrame(ties).to_string(index=False, float_format="%.3f"))
    run.log(summ.to_string(index=False, float_format="%.3f"))
    run.finish({"matrices": list(mats), "n_perm": n_perm})
    return long, summ, run


# ================================ nb19 =======================================

def run_heap_mechanism(params):
    """Phase ablation of heapsort (build vs extraction)
    in the simulation and on the real matrices. Returns (sim_df, real_df,
    sim_summary, real_summary, run)."""
    from .mechanism import (ABLATIONS, run_heap_mechanism_real,
                            run_heap_mechanism_sim)
    from .simulation import beta_for_error
    betas = list(params.get("BETAS", [4.0]))
    for e in params.get("ERROR_LEVELS", []):
        betas.append(beta_for_error(e / 100.0))
    betas = sorted(set(betas), reverse=True)
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    run = Run(params.get("NB_ID", "nb19_heap_mechanism"), params,
              inputs=matrix_paths(data_dir, labels))
    sim = run_heap_mechanism_sim(
        tuple(params.get("TAUS")), tuple(betas),
        tuple(params.get("TIE_MODELS", ("threshold", "const"))),
        reps=params.get("REPS", 30), n=params.get("N", 400),
        master_seed=params.get("MASTER_SEED", 20261208))
    run.save_table(sim, "heap_mechanism_sim_long.csv")
    cols = [f"rho_{k}" for k in ABLATIONS] + [
        "rho_heap_none", "rho_heap_build", "stuck_share", "prp_stuck_share",
        "root_pct_stuck", "root_pct_moved"]
    recs = []
    for k, g in sim.groupby(["tie_model", "beta", "error_rate", "tau"]):
        r = dict(zip(["tie_model", "beta", "error_rate", "tau"], k))
        for c in cols:
            m, ci, n = _mean_ci(g[c])
            r[c] = m
            r[c + "_ci95"] = ci
        r["n_real"] = len(g)
        recs.append(r)
    ssum = pd.DataFrame(recs)
    run.save_table(ssum, "heap_mechanism_sim_summary.csv")
    real = pd.DataFrame()
    rsum = pd.DataFrame()
    if params.get("REAL", True):
        mats = load_matrices(data_dir, labels)
        real = run_heap_mechanism_real(mats, params.get("N_PERM", 100),
                                       params.get("PERM_SEED0", 1000))
        run.save_table(real, "heap_mechanism_real_long.csv")
        recs = []
        for k, g in real.groupby(["matrix", "tie_rate"]):
            r = {"matrix": k[0], "tie_rate": k[1]}
            for c in cols:
                m, ci, n = _mean_ci(g[c])
                r[c] = m
                r[c + "_ci95"] = ci
            recs.append(r)
        rsum = pd.DataFrame(recs)
        run.save_table(rsum, "heap_mechanism_real_summary.csv")
    show = ["tie_model", "error_rate", "tau"] + cols
    run.log("\nSimulation (mean over realizations):")
    run.log(ssum[show].to_string(index=False, float_format="%.3f"))
    if len(rsum):
        run.log("\nReal matrices (mean over permutations):")
        run.log(rsum[["matrix", "tie_rate"] + cols]
                .to_string(index=False, float_format="%.3f"))
    run.finish({"sim_rows": len(sim), "real_rows": len(real)})
    return sim, real, ssum, rsum, run


# ================================ nb22 =======================================

def _topk_summaries(df, keys):
    """Per cell (keys + k + method): budget, precision of the method and of
    BT on as many random pairs, the paired difference BT - method."""
    recs = []
    for cell, g in df.groupby(keys + ["k", "method"]):
        r = dict(zip(keys + ["k", "method"], cell))
        r["n_runs"] = len(g)
        r["budget_mean"] = float(g["budget"].mean())
        r["budget_min"] = int(g["budget"].min())
        r["budget_max"] = int(g["budget"].max())
        m, ci, _n = _mean_ci(g["precision"])
        r["precision_mean"], r["precision_ci95"] = m, ci
        if g["precision_bt_equal"].notna().any():
            m, ci, _n = _mean_ci(g["precision_bt_equal"])
            r["precision_bt_equal_mean"], r["precision_bt_equal_ci95"] = m, ci
            diff = (g["precision_bt_equal"] - g["precision"]).astype(float)
            m, ci, _n = _mean_ci(diff)
            r["diff_bt_minus_method"], r["diff_ci95"] = m, ci
            r["share_bt_better"] = float((diff > 0).mean())
            r["share_method_better"] = float((diff < 0).mean())
            r["sign_test_p"] = _sign_test_p(diff)
        if "bt_equal_connected" in g:
            r["bt_connected_share"] = float(
                g["bt_equal_connected"].astype(float).mean())
        recs.append(r)
    return pd.DataFrame(recs)


def run_topk_experiment(params):
    """Dedicated top-k methods (quickselect, our
    heapsort stopped after k extractions, the PRP heapsort top-k, a knockout
    tournament tree) against BT on as many random pairs, precision@k for
    k = 10 and 50. Real matrices: 100 permutations of nb03, reference =
    full-matrix Copeland. Simulation: threshold tie model, the nb18 grid of
    error rates and tie rates, random input order, truth = top k by latent
    strength."""
    from .simulation import beta_for_error
    from .topk import run_topk_sim, topk_real
    data_dir = params.get("DATA_DIR") or DEFAULT_DATA
    labels = params.get("MATRICES")
    ks = tuple(params.get("KS", (10, 50)))
    run = Run(params.get("NB_ID", "nb22_topk"), params,
              inputs=matrix_paths(data_dir, labels))
    real = pd.DataFrame()
    if params.get("REAL", True):
        mats = load_matrices(data_dir, labels)
        parts = []
        for label, m in mats.items():
            run.log(f"-- {label}: {params.get('N_PERM', 100)} permutations")
            d = pd.DataFrame(topk_real(m, ks=ks,
                                       n_perm=params.get("N_PERM", 100),
                                       perm_seed0=params.get("PERM_SEED0",
                                                             1000),
                                       rand_seed0=params.get("RAND_SEED0",
                                                             100)))
            d["tie_rate"] = matrix_stats(m)["tie_rate"]
            parts.append(d)
        real = pd.concat(parts, ignore_index=True)
        run.save_table(real, "topk_real_long.csv")
        rs = _topk_summaries(real, ["matrix", "tie_rate"])
        run.save_table(rs, "topk_real_summary.csv")
        run.log("\nReal matrices: precision@k (method / BT on as many random "
                "pairs):")
        run.log(rs[["matrix", "k", "method", "budget_mean", "precision_mean",
                    "precision_bt_equal_mean", "diff_bt_minus_method",
                    "sign_test_p"]].to_string(index=False,
                                              float_format="%.3f"))
    sim = pd.DataFrame()
    if params.get("SIM", True):
        betas = sorted({beta_for_error(e / 100.0)
                        for e in params.get("ERROR_LEVELS", [])}
                       | set(params.get("BETAS", [])), reverse=True)
        sim = run_topk_sim(tuple(params["TAUS"]), tuple(betas),
                           reps=params.get("REPS", 30),
                           n=params.get("N", 400), ks=ks,
                           master_seed=params.get("MASTER_SEED", 20261209),
                           workers=params.get("WORKERS", 1))
        run.save_table(sim, "topk_sim_long.csv")
        ss = _topk_summaries(sim, ["beta", "error_rate", "tau"])
        run.save_table(ss, "topk_sim_summary.csv")
        run.log("\nSimulation: BT on as many random pairs minus the method "
                "(precision@k):")
        piv = ss[ss.method.isin(["quickselect", "heapsort_topk",
                                 "prp_heapsort_topk", "tournament"])]
        run.log(piv.pivot_table(index=["k", "method", "error_rate"],
                                columns="tau",
                                values="diff_bt_minus_method")
                .to_string(float_format="%.2f"))
    run.finish({"real_rows": len(real), "sim_rows": len(sim)})
    return real, sim, run


# ================================ nb23 =======================================

def run_scale_experiment(params):
    """Rule d = ln N + 3 at N up to 10^4. Lazy
    synthetic judge (ranklib.scale), threshold tie model, the nb18 grid of
    error rates and tie rates; BT on random pairs over a grid of comparisons
    per object, quicksort and quickselect with BT on as many random pairs."""
    from .scale import SCALE_D_GRID, run_scale_sim
    from .simulation import beta_for_error
    betas = sorted({beta_for_error(e / 100.0)
                    for e in params.get("ERROR_LEVELS", [])}
                   | set(params.get("BETAS", [])), reverse=True)
    run = Run(params.get("NB_ID", "nb23_scale"), params, inputs=[])
    df = run_scale_sim(tuple(params["NS"]), tuple(params["TAUS"]),
                       tuple(betas), reps=params.get("REPS", 30),
                       master_seed=params.get("MASTER_SEED", 20261210),
                       d_grid=tuple(params.get("D_GRID", SCALE_D_GRID)),
                       ks=tuple(params.get("KS", (10, 50))),
                       workers=params.get("WORKERS", 1))
    run.save_table(df, "scale_long.csv")
    recs = []
    keys = ["n", "beta", "error_rate", "tau", "method", "d_target"]
    df2 = df.copy()
    df2["d_target"] = df2["d_target"].fillna(-1.0)
    for cell, g in df2.groupby(keys):
        r = dict(zip(keys, cell))
        r["n_real"] = len(g)
        r["budget_mean"] = float(g["budget"].mean())
        r["d_mean"] = float(g["d_per_object"].mean())
        if g["connected"].notna().any():
            r["connected_share"] = float(g["connected"].astype(float).mean())
        for c in ("rho_truth", "prec10", "prec50"):
            if c in g and g[c].notna().any():
                m, ci, _n = _mean_ci(g[c])
                r[f"{c}_mean"], r[f"{c}_ci95"] = m, ci
        if g["bt_seconds"].notna().any():
            r["bt_seconds_mean"] = float(g["bt_seconds"].mean())
        recs.append(r)
    summ = pd.DataFrame(recs)
    summ["d_target"] = summ["d_target"].replace(-1.0, np.nan)
    summ["p_connected_theory"] = np.where(
        summ["method"] == "bt_random",
        np.exp(-summ["n"] * np.exp(-summ["d_mean"])), np.nan)
    run.save_table(summ, "scale_summary.csv")
    bt = summ[summ.method == "bt_random"]
    run.log("Connected share at d per object (all cells pooled by n, d):")
    run.log(bt.groupby(["n", "d_target"])[["connected_share",
                                           "p_connected_theory"]]
            .mean().unstack("n").to_string(float_format="%.2f"))
    run.log("\nrho to the truth, BT on random pairs (ε = 9.4 %, mean over τ):")
    sel = bt[(bt.error_rate - 0.094).abs() < 0.002]
    run.log(sel.groupby(["d_target", "n"])["rho_truth_mean"].mean()
            .unstack("n").to_string(float_format="%.3f"))
    run.finish({"rows": len(df)})
    return df, summ, run
