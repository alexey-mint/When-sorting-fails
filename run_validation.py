# -*- coding: utf-8 -*-
"""Checks on the published matrices: the translated corpus, the external set
P-DD, the protocol, top-k, the Holm correction, cost and accuracy.

    python -X utf8 run_validation.py --which eng        # nb08, translated corpus
    python -X utf8 run_validation.py --which ext        # nb10, external set P-DD
    python -X utf8 run_validation.py --which traj       # nb12, trajectory tie rate
    python -X utf8 run_validation.py --which pdd        # nb17, protocol on P-DD
    python -X utf8 run_validation.py --which qa2        # nb20, protocol on QA2
    python -X utf8 run_validation.py --which ties       # nb21, tie profile by distance
    python -X utf8 run_validation.py --which pdd_topk   # nb24, protocol item 4 on P-DD
    python -X utf8 run_validation.py --which topk_input # nb25, input order of top-k
    python -X utf8 run_validation.py --which holm       # nb26, Holm correction
    python -X utf8 run_validation.py --which cost       # nb27, cost and accuracy
    python -X utf8 run_validation.py --which perm_ext   # nb28, P-DD and the translated
                                                        # corpus over 100 input orders
    python -X utf8 run_validation.py --which rerun      # nb29, agreement of repeated runs
    python -X utf8 run_validation.py --which planned    # nb31, quicksort against BT at
                                                        # the budget of the protocol
    python -X utf8 run_validation.py --which planned_topk  # nb32, the same for quickselect
    python -X utf8 run_validation.py --which set_size   # nb33, sorts at N = 200 to 2000
    python -X utf8 run_validation.py --which all

ext, pdd, pdd_topk and perm_ext need the human ratings of P-DD: run
prepare_pdd.py first. holm, planned and planned_topk read saved runs (nb15, nb18,
nb22, nb23).
Writes only to results/. ZERO LLM calls.
"""
import argparse
import csv
import io
import itertools
import json
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ranklib.aggregators import _ranks_from_scores, bt_ranking   # noqa: E402
from ranklib.matrix import Matrix                                # noqa: E402
from ranklib.metrics import (nontransitivity_exact_dense,        # noqa: E402
                             ranks_from_order, spearman)
from ranklib.runlog import Run                                   # noqa: E402
from ranklib.simulation import (bt_theta_dense, copeland_scores_dense,  # noqa: E402
                                rc_scores_dense)
from ranklib.simulation import bt_theta_pairs as bt_theta_dense_pairs  # noqa: E402
from ranklib.sorts import run_sort                               # noqa: E402

DATA = os.path.join(HERE, "data")
MATRICES = os.path.join(DATA, "matrices")
COLLECTION_LOG = os.path.join(DATA, "collection_log.jsonl")

SORTS = (("quicksort", "Quicksort"), ("merge", "Merge sort"),
         ("heapsort", "Heapsort"), ("insertion", "Insertion sort"),
         ("bubble", "Bubble sort"))


# --------------------------------------------------------------------------
def load_cache(path, n):
    """Dense verdict matrix + tie composition, streamed line by line."""
    V = np.zeros((n, n), np.int8)
    kinds = {"total": 0, "mutual_eq": 0, "conflict": 0, "half_eq": 0,
             "one_pass": 0}
    keys, bad, rec = set(), 0, 0
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec += 1
            r = json.loads(line)
            keys.add(r["key"])
            i, j = (int(x) for x in r["key"].split("_"))
            w = r.get("winner")
            if not (0 <= i < j < n) or w not in (i, j, None):
                bad += 1
                continue
            if w == i:
                V[i, j], V[j, i] = 1, -1
            elif w == j:
                V[i, j], V[j, i] = -1, 1
            else:
                a_, b_ = r.get("raw_ab"), r.get("raw_ba")
                kinds["total"] += 1
                if b_ is None:
                    kinds["one_pass"] += 1
                elif a_ == "E" and b_ == "E":
                    kinds["mutual_eq"] += 1
                elif "E" in (a_, b_):
                    kinds["half_eq"] += 1
                else:
                    kinds["conflict"] += 1
    return V, kinds, rec, len(keys), bad


def copeland_ref(V):
    n = len(V)
    sc = copeland_scores_dense(V)
    ids = list(range(n))
    ranks, order = _ranks_from_scores({i: float(sc[i]) for i in ids}, ids)
    return sc, ranks, order


def descriptors(tag, V, kinds, rec, uniq, bad):
    n = len(V)
    pairs = n * (n - 1) // 2
    nt, _d, _c = nontransitivity_exact_dense((V > 0).astype(float))
    sc, _r, _o = copeland_ref(V)
    _u, cnt = np.unique(sc, return_counts=True)
    return {
        "matrix": tag, "n_objects": n, "n_pairs_expected": pairs,
        "n_records": rec, "n_unique_keys": uniq, "n_defective": bad,
        "tie_rate": kinds["total"] / pairs,
        "mutual_eq_rate": kinds["mutual_eq"] / pairs,
        "direction_conflict_rate": kinds["conflict"] / pairs,
        "half_eq_rate": kinds["half_eq"] / pairs,
        "nontransitivity": nt,
        "reference_levels": len(_u),
        "reference_tied_pair_rate": sum(c * (c - 1) // 2 for c in cnt) / pairs,
    }


def methods_rows(tag, V, ref, qseeds=(0, 1, 2)):
    n = len(V)
    ids = list(range(n))
    out = []

    def add(method, seed, rho):
        out.append({"matrix": tag, "method": method, "seed": seed,
                    "rho_to_reference": rho})

    def ranks_of(s):
        return _ranks_from_scores({i: float(s[i]) for i in ids}, ids)[0]

    add("bradley_terry", "", spearman(ranks_of(bt_theta_dense(V)), ref))
    add("rank_centrality", "", spearman(ranks_of(rc_scores_dense(V)), ref))
    w = (V > 0).sum(1).astype(float)
    d = ((V > 0) | (V < 0)).sum(1).astype(float)
    add("win_rate", "",
        spearman(ranks_of(np.where(d > 0, w / np.maximum(d, 1), 0.5)), ref))
    win = (lambda M: (lambda i, j: int(M[i, j])))(V)
    for algo, _ru in SORTS:
        seeds = qseeds if algo == "quicksort" else ("",)
        for s in seeds:
            kw = {"seed": s} if s != "" else {}
            o, _c = run_sort(algo, win, ids, **kw)
            add(algo, s, spearman(ranks_from_order(o), ref))
    return out


def collection_log(pred):
    for line in io.open(COLLECTION_LOG, encoding="utf-8"):
        r = json.loads(line)
        if pred(r):
            yield r


# --------------------------------------------------------------------------
def nb08_english():
    man = json.load(open(os.path.join(DATA, "MANIFEST.json"), encoding="utf-8"))
    B = "GA2_"
    SRC = {
        "GA2": os.path.join(DATA, man["matrices"]["Gemma4-v3-bidir"]),
        "GA2(en_ru)": os.path.join(MATRICES, B + "en_ru.jsonl"),
        "GA2(en)": os.path.join(MATRICES, B + "en.jsonl"),
    }
    run = Run("nb08_english_corpus",
              {"purpose": "transfer of the conclusions to the English translation of the corpus",
               "matrices": list(SRC), "n_objects": 399,
               "source_project": "LLM collector run logs (not published)"},
              inputs=list(SRC.values()))
    desc, meth, refs = [], [], {}
    for tag, p in SRC.items():
        V, kinds, rec, uniq, bad = load_cache(p, 399)
        desc.append(descriptors(tag, V, kinds, rec, uniq, bad))
        _sc, ref, _o = copeland_ref(V)
        refs[tag] = ref
        meth += methods_rows(tag, V, ref)
        del V
    agree = [{"matrix_a": a, "matrix_b": b,
              "rho": spearman(refs[a], refs[b])}
             for a, b in itertools.combinations(SRC, 2)]
    timing = []
    for r in collection_log(lambda r: r.get("n_pairs_total") == 79401
                     and "Gemma4-26" in str(r.get("exp_id"))):
        timing.append({"exp_id": r["exp_id"], "input_csv": r["input_csv"],
                       "duration_seconds": r["duration_seconds"],
                       "n_llm_calls": r["n_llm_calls"],
                       "seconds_per_call": r["duration_seconds"] / r["n_llm_calls"],
                       "eq_rate": r.get("eq_rate"),
                       "disagreement_rate": r.get("disagreement_rate")})
    run.save_table(pd.DataFrame(desc), "descriptors.csv")
    run.save_table(pd.DataFrame(meth), "methods.csv")
    run.save_table(pd.DataFrame(agree), "reference_agreement.csv")
    run.save_table(pd.DataFrame(timing), "timing.csv")
    run.log("DESCRIPTORS")
    run.log(pd.DataFrame(desc)[["matrix", "tie_rate", "mutual_eq_rate",
                                "direction_conflict_rate", "nontransitivity"]]
            .to_string(index=False, float_format="%.5f"))
    run.log("\nAGREEMENT OF REFERENCE RANKINGS")
    run.log(pd.DataFrame(agree).to_string(index=False, float_format="%.3f"))
    run.log("\nALGORITHMS")
    run.log(pd.DataFrame(meth).pivot_table(
        index="method", columns="matrix", values="rho_to_reference")
        .to_string(float_format="%.3f"))
    run.finish({"matrices": len(SRC), "defective_records": sum(
        d["n_defective"] for d in desc)})


def nb10_external():
    cache = os.path.join(
        MATRICES, "PDD.jsonl")
    csvin = os.path.join(DATA, "pdd_context_200.csv")
    src = os.path.join(DATA, "external", "context_data_release.csv")
    N = 200
    FRACS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20, 0.50)
    run = Run("nb10_external_corpus",
              {"purpose": "check of the conclusions on a published external dataset",
               "dataset": "HolisticEval / P-DD (Pang et al., 2020)",
               "n_objects": N, "prompt": "coh_eng_v1", "root_clause": False,
               "judge": "Gemma4:26", "order_mode": "bidirectional",
               "budget_fractions": FRACS,
               "budget_estimator": "Bradley-Terry on the sampled pairs only "
                                   "(Matrix.subset + bt_ranking, as in nb04)"},
              inputs=[src, csvin, cache])
    V, kinds, rec, uniq, bad = load_cache(cache, N)
    ids = list(range(N))
    _sc, ref, _o = copeland_ref(V)
    win = (lambda M: (lambda i, j: int(M[i, j])))(V)

    run.save_table(pd.DataFrame([descriptors("P-DD", V, kinds, rec, uniq, bad)]),
                   "descriptors.csv")
    meth = methods_rows("P-DD", V, ref)
    run.save_table(pd.DataFrame(meth), "methods.csv")

    rng = random.Random(20260925)
    perms = [rng.sample(ids, N) for _ in range(100)]
    order_rows, order_runs = [], []
    for algo, _ru in SORTS:
        kw = {"seed": 0} if algo == "quicksort" else {}
        ri, rr = [], []
        for pi, p in enumerate(perms):
            o, _c = run_sort(algo, win, p, **kw)
            out = ranks_from_order(o)
            ri.append(spearman(out, ranks_from_order(p)))
            rr.append(spearman(out, ref))
            order_runs.append({"algorithm": algo, "permutation": pi,
                               "seed": kw.get("seed", ""),
                               "rho_to_input": ri[-1],
                               "rho_to_reference": rr[-1]})
        order_rows.append({"algorithm": algo, "n_permutations": len(perms),
                           "rho_to_input_mean": float(np.mean(ri)),
                           "rho_to_input_sd": float(np.std(ri, ddof=1)),
                           "rho_to_reference_mean": float(np.mean(rr))})
    order_rows.append({"algorithm": "file_order_vs_reference",
                       "n_permutations": 0,
                       "rho_to_input_mean": spearman(ranks_from_order(ids), ref),
                       "rho_to_input_sd": 0.0, "rho_to_reference_mean": np.nan})
    run.save_table(pd.DataFrame(order_rows), "input_order.csv")
    run.save_table(pd.DataFrame(order_runs), "input_order_runs.csv")

    # Budget curve: Bradley-Terry on the sampled pairs only, the estimator of
    # the article's curves (nb04, ranklib.budget.budget_curve). bt_theta_dense
    # needs a complete matrix: on a zero-filled one it would score every
    # unsampled pair as a played tie.
    mat = Matrix.from_jsonl(cache, label="P-DD")
    iu, ju = np.triu_indices(N, 1)
    TOT = len(iu)
    budget = []
    for frac in FRACS:
        k = int(round(TOT * frac))
        rr, conn = [], 0
        for s in range(3):
            sel = random.Random(1000 + s).sample(range(TOT), k)
            a, b = iu[sel], ju[sel]
            sub = mat.subset([f"{x}_{y}" for x, y in zip(a, b)])
            rr.append(spearman(bt_ranking(sub, ids)[1], ref))
            par = list(range(N))

            def find(x, p=par):
                while p[x] != x:
                    p[x] = p[p[x]]
                    x = p[x]
                return x

            for i2, j2 in zip(a, b):
                r2, s2 = find(i2), find(j2)
                if r2 != s2:
                    par[r2] = s2
            conn += len({find(v) for v in range(N)}) == 1
        budget.append({"fraction_of_pairs": frac, "n_pairs": k,
                       "comparisons_per_object": 2 * k / N,
                       "rho_to_reference_mean": float(np.mean(rr)),
                       "n_connected_of_3": conn})
    run.save_table(pd.DataFrame(budget), "budget.csv")

    rows = list(csv.DictReader(io.open(csvin, encoding="utf-8", newline="")))
    hm = np.array([float(r["human_mean"]) for r in rows])
    hsd = np.array([float(r["human_sd"]) for r in rows])
    href = _ranks_from_scores({i: float(hm[i]) for i in ids}, ids)[0]
    hu, hc = np.unique(hm, return_counts=True)
    ranks_of = lambda s: _ranks_from_scores(                    # noqa: E731
        {i: float(s[i]) for i in ids}, ids)[0]
    # one row per run: quicksort has three pivot seeds, the rest are deterministic
    hum = [{"compared_with": "copeland_reference", "seed": "",
            "rho_to_human": spearman(ref, href)},
           {"compared_with": "bradley_terry", "seed": "",
            "rho_to_human": spearman(ranks_of(bt_theta_dense(V)), href)}]
    for algo, _ru in SORTS:
        for s in ((0, 1, 2) if algo == "quicksort" else ("",)):
            kw = {"seed": s} if s != "" else {}
            o, _c = run_sort(algo, win, ids, **kw)
            hum.append({"compared_with": algo, "seed": s,
                        "rho_to_human": spearman(ranks_from_order(o), href)})
    run.save_table(pd.DataFrame(hum), "human_agreement.csv")
    run.save_json({"human_levels": int(len(hu)),
                   "human_tied_pair_rate": float(
                       sum(c * (c - 1) // 2 for c in hc) / TOT),
                   "median_rater_sd": float(np.median(hsd)),
                   "unanimous_pairs": int((hsd == 0).sum())},
                  "human_reference_properties.json")

    run.log("DESCRIPTORS")
    run.log(pd.DataFrame([descriptors("P-DD", V, kinds, rec, uniq, bad)])
            .to_string(index=False, float_format="%.5f"))
    run.log("\nALGORITHMS")
    run.log(pd.DataFrame(meth).to_string(index=False, float_format="%.3f"))
    run.log("\nINPUT ORDER")
    run.log(pd.DataFrame(order_rows).to_string(index=False, float_format="%.3f"))
    run.log("\nBUDGET")
    run.log(pd.DataFrame(budget).to_string(index=False, float_format="%.3f"))
    run.log("\nCOMPARISON WITH HUMAN RATINGS")
    run.log(pd.DataFrame(hum).to_string(index=False, float_format="%.3f"))
    run.finish({"n_records": rec, "defective": bad,
                "tie_rate": kinds["total"] / TOT})


# --------------------------------------------------------------------------
def connected(n, a, b):
    """Is the undirected graph on n vertices with edges (a, b) connected?

    Min-label propagation with pointer jumping; labels never leave their
    component, so the graph is connected iff a single label survives."""
    lab = np.arange(n)
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if np.array_equal(new, lab):
            return bool((lab == lab[0]).all())
        lab = new


def nb12_trajectory_ties():
    """Trajectory tie rate: share of ties among the unique pairs a sorting
    algorithm requests, on the stored matrices. Same input orders as nb03
    (file order = perm_id -1; permutation p = random.Random(1000 + p),
    quicksort pivot seed 0) plus the file order with pivot seeds 0-2."""
    from ranklib.experiments import load_matrices, matrix_paths
    from ranklib.matrix import matrix_stats
    LBL = {"Gemma4-v3-bidir": "GA2", "Gemma4-v3-uni": "GA1",
           "Gemma4-v2": "GR1", "llama-v2": "LR2", "Qwen3-v3-bidir": "QA2"}
    n_perm, perm_seed0 = 100, 1000
    mats = load_matrices(DATA, list(LBL))    # the four published + QA2
    run = Run("nb12_trajectory_ties",
              {"purpose": "trajectory tie rate of the sorting algorithms vs the "
                          "tournament tie rate (Section 3.2 of the article)",
               "n_perm": n_perm, "perm_seed0": perm_seed0,
               "file_order_quicksort_seeds": [0, 1, 2],
               "definition": "ties among unique requested pairs / "
                             "unique requested pairs"},
              inputs=matrix_paths(DATA, list(LBL)))
    rows = []
    for label, m in mats.items():
        win = m.winner_fn()
        n = m.n_items
        tour = matrix_stats(m)["tie_rate"]

        def one(algo, order, perm_id, seed):
            _o, calls, keys = run_sort(algo, win, order, seed=seed,
                                       record_pairs=True)
            ties = sum(1 for k in keys if m._data[k].get("winner") is None)
            rows.append({"matrix": LBL[label], "tournament_tie_rate": tour,
                         "algorithm": algo, "perm_id": perm_id, "seed": seed,
                         "calls": calls, "unique_pairs": len(keys),
                         "trajectory_tie_rate": ties / len(keys)})

        for algo, _ru in SORTS:
            seeds = (0, 1, 2) if algo == "quicksort" else (0,)
            for s in seeds:
                one(algo, list(range(n)), -1, s)
            for p in range(n_perm):
                perm = list(range(n))
                random.Random(perm_seed0 + p).shuffle(perm)
                one(algo, perm, p, 0)
    long = pd.DataFrame(rows)
    pr = long[long.perm_id >= 0]
    summ = (pr.groupby(["matrix", "algorithm"])
            .agg(tournament_tie_rate=("tournament_tie_rate", "first"),
                 traj_mean=("trajectory_tie_rate", "mean"),
                 traj_std=("trajectory_tie_rate", "std"),
                 traj_min=("trajectory_tie_rate", "min"),
                 traj_max=("trajectory_tie_rate", "max"))
            .reset_index())
    fo = (long[long.perm_id == -1]
          .groupby(["matrix", "algorithm"])["trajectory_tie_rate"]
          .agg(lambda x: "/".join(f"{v:.3f}" for v in x))
          .rename("traj_file_order").reset_index())
    summ = summ.merge(fo, on=["matrix", "algorithm"])
    summ["traj_minus_tournament"] = summ.traj_mean - summ.tournament_tie_rate
    run.save_table(long, "trajectory_ties_long.csv")
    run.save_table(summ, "trajectory_ties_summary.csv")
    run.log("TRAJECTORY TIE RATE (100 permutations; file order: seeds 0-2 "
            "for quicksort)")
    run.log(summ.to_string(index=False, float_format="%.3f"))
    run.finish({"rows": len(long)})


def nb17_protocol_pdd():
    """The protocol of the article (section 4.5), frozen
    as written, applied to P-DD as held-out data and scored against the
    HUMAN ranking (and the tournament reference) at equal budgets.

    Frozen protocol: a pilot of 600 random pairs estimates the tie rate; at
    a tie rate above 0.2 (or a judge of unknown strength) the comparisons are
    random pairs aggregated with BT, d = ln N + 3 per object, the pilot pairs
    counted in the budget; the 2x budget (for a weak judge) is reported too.
    Alternatives at equal budget: the order of quicksort, merge sort and
    heapsort on a random input order (draw r: permutation r, pivot seed r)
    and BT on as many random pairs as quicksort requested. 30 draws."""
    cache = os.path.join(
        MATRICES, "PDD.jsonl")
    csvin = os.path.join(DATA, "pdd_context_200.csv")
    N, PILOT, DRAWS, TAU_MAX = 200, 600, 30, 0.2
    d_conn = float(np.log(N) + 3.0)
    b_conn = int(round(N * d_conn / 2.0))
    run = Run("nb17_protocol_pdd",
              {"purpose": "the protocol of the article on P-DD "
                          "as held-out data",
               "pilot_pairs": PILOT, "tau_max_for_sorting": TAU_MAX,
               "d_conn": d_conn, "budget_conn": b_conn,
               "budget_2conn": 2 * b_conn, "draws": DRAWS,
               "seeds": "draw r: pairs random.Random(30000 + r); "
                        "permutation random.Random(31000 + r); pivot seed r"},
              inputs=[csvin, cache])
    V, kinds, _rec, _u, _b = load_cache(cache, N)
    rows = list(csv.DictReader(io.open(csvin, encoding="utf-8", newline="")))
    hm = np.array([float(r["human_mean"]) for r in rows])
    href = _ranks_from_scores({i: float(hm[i]) for i in range(N)},
                              list(range(N)))[0]
    _protocol_draws(run, V, kinds, N, href, "pdd", PILOT, DRAWS, TAU_MAX,
                    seed_pairs=30000, seed_perm=31000)
    run.finish({"draws": DRAWS, "budget_conn": b_conn})


def _protocol_draws(run, V, kinds, N, href, tag, PILOT, DRAWS, TAU_MAX,
                    seed_pairs, seed_perm):
    """Frozen protocol of section 4.5 on one full matrix V (draws as in
    nb17). href = an external reference (human ranking) or None; the
    judge's own Copeland reference is always reported. Writes
    protocol_<tag>_{long,summary,ceiling,paired}.csv."""
    d_conn = float(np.log(N) + 3.0)
    b_conn = int(round(N * d_conn / 2.0))
    ids = list(range(N))
    _sc, ref, _o = copeland_ref(V)
    win = (lambda M: (lambda i, j: int(M[i, j])))(V)
    iu, ju = np.triu_indices(N, 1)
    TOT = len(iu)
    cols = (["rho_human"] if href is not None else []) + ["rho_reference"]
    main_col = cols[0]

    def bt_on(sel):
        a, b = iu[sel], ju[sel]
        th = bt_theta_dense_pairs(N, a, b, V[a, b])
        return _ranks_from_scores({i: float(th[i]) for i in ids}, ids)[0]

    out = []

    def emit(r, method, budget, ranks, extra=None):
        rec = {"draw": r, "method": method, "budget": budget,
               "d_per_object": 2.0 * budget / N}
        if href is not None:
            rec["rho_human"] = spearman(ranks, href)
        rec["rho_reference"] = spearman(ranks, ref)
        out.append({**rec, **(extra or {})})

    for r in range(DRAWS):
        order = random.Random(seed_pairs + r).sample(range(TOT), TOT)
        pilot = order[:PILOT]
        tau_hat = float(np.mean(V[iu[pilot], ju[pilot]] == 0))
        se = 0.5 / np.sqrt(PILOT)
        decision = "random_bt" if tau_hat > TAU_MAX else "sorting_allowed"
        for tg, bud in (("protocol_bt_conn", b_conn),
                        ("protocol_bt_2conn", 2 * b_conn)):
            emit(r, tg, bud, bt_on(order[:bud]),
                 {"pilot_tau_hat": tau_hat, "pilot_se_max": se,
                  "decision": decision})
        perm = random.Random(seed_perm + r).sample(ids, N)
        o, _c, keys = run_sort("quicksort", win, perm, seed=r,
                               record_pairs=True)
        bq = len(keys)
        emit(r, "quicksort_order", bq, ranks_from_order(o))
        emit(r, "bt_random_qs_budget", bq, bt_on(order[:bq]))
        for algo in ("merge", "heapsort"):
            o, _c, keys = run_sort(algo, win, perm, record_pairs=True)
            emit(r, f"{algo}_order", len(keys), ranks_from_order(o))
    df = pd.DataFrame(out)
    full = _ranks_from_scores({i: float(v) for i, v in
                               enumerate(bt_theta_dense(V))}, ids)[0]
    c_full = {"method": "bt_full_tournament", "budget": TOT}
    c_ref = {"method": "copeland_reference", "budget": TOT}
    if href is not None:
        c_full["rho_human"] = spearman(full, href)
        c_ref["rho_human"] = spearman(ref, href)
    c_full["rho_reference"] = spearman(full, ref)
    c_ref["rho_reference"] = 1.0
    ceil = pd.DataFrame([c_full, c_ref])
    recs = []
    for mth, g in df.groupby("method"):
        rec = {"method": mth, "budget_mean": float(g.budget.mean()),
               "d_mean": float(g.d_per_object.mean())}
        for col in cols:
            x = g[col]
            rec[f"{col}_mean"] = float(x.mean())
            rec[f"{col}_ci95"] = float(2.045 * x.std(ddof=1)
                                       / np.sqrt(len(x)))
        recs.append(rec)
    summ = pd.DataFrame(recs)
    piv = df.pivot_table(index="draw", columns="method", values=main_col)
    paired = []
    for a_, b_ in (("protocol_bt_conn", "quicksort_order"),
                   ("bt_random_qs_budget", "quicksort_order"),
                   ("protocol_bt_conn", "merge_order")):
        d = piv[a_] - piv[b_]
        paired.append({"method": a_, "vs": b_,
                       f"diff_{main_col}_mean": float(d.mean()),
                       "diff_ci95": float(2.045 * d.std(ddof=1)
                                          / np.sqrt(len(d))),
                       "share_method_better": float((d > 0).mean())})
    run.save_table(df, f"protocol_{tag}_long.csv")
    run.save_table(summ, f"protocol_{tag}_summary.csv")
    run.save_table(ceil, f"protocol_{tag}_ceiling.csv")
    run.save_table(pd.DataFrame(paired), f"protocol_{tag}_paired.csv")
    taus = df[df.method == "protocol_bt_conn"]
    run.log(f"pilot {PILOT} pairs: estimated tie rate "
            f"{taus.pilot_tau_hat.mean():.3f} (range "
            f"{taus.pilot_tau_hat.min():.3f}–{taus.pilot_tau_hat.max():.3f}, "
            f"tournament {kinds['total'] / TOT:.3f}); decision “random pairs + "
            f"BT” in {int((taus.decision == 'random_bt').sum())} of {DRAWS}")
    run.log(summ.to_string(index=False, float_format="%.3f"))
    run.log(ceil.to_string(index=False, float_format="%.3f"))
    run.log(pd.DataFrame(paired).to_string(index=False, float_format="%.4f"))


def nb20_protocol_qa2():
    """The frozen protocol (as nb17) on QA2, the fifth matrix (Qwen3-14B),
    which was collected after the thresholds were set. No human ranking:
    scored against QA2's own Copeland reference. Seeds differ from nb17."""
    man = json.load(io.open(os.path.join(DATA, "MANIFEST.json"),
                            encoding="utf-8"))
    cache = os.path.join(DATA, man["matrices_extra"]["Qwen3-v3-bidir"])
    N, PILOT, DRAWS, TAU_MAX = 399, 600, 30, 0.2
    d_conn = float(np.log(N) + 3.0)
    b_conn = int(round(N * d_conn / 2.0))
    run = Run("nb20_protocol_qa2",
              {"purpose": "the protocol of the article on QA2 (Qwen3-14B), collected "
                          "after the thresholds had been set; reference: Copeland on QA2",
               "pilot_pairs": PILOT, "tau_max_for_sorting": TAU_MAX,
               "d_conn": d_conn, "budget_conn": b_conn,
               "budget_2conn": 2 * b_conn, "draws": DRAWS,
               "seeds": "draw r: pairs random.Random(32000 + r); "
                        "permutation random.Random(33000 + r); pivot seed r"},
              inputs=[cache])
    V, kinds, _rec, _u, _b = load_cache(cache, N)
    _protocol_draws(run, V, kinds, N, None, "qa2", PILOT, DRAWS, TAU_MAX,
                    seed_pairs=32000, seed_perm=33000)
    run.finish({"draws": DRAWS, "budget_conn": b_conn})


def nb21_tie_profile():
    """Tie rate as a function of the distance between the two objects in the
    judge's own Copeland reference, by deciles of |rank_i - rank_j|, on the
    five full matrices. Shows how far along the scale the ties reach
    (explains heapsort on QA2, journal 2026-12-07)."""
    from ranklib.aggregators import copeland_ranking
    from ranklib.experiments import load_matrices
    labels = ["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2",
              "Qwen3-v3-bidir", "llama-v2"]
    mats = load_matrices(DATA, labels)
    run = Run("nb21_tie_profile",
              {"purpose": "tie rate by deciles of the distance in the Copeland "
                          "reference of the same matrix", "bins": 10,
               "matrices": labels},
              inputs=[m.path for m in mats.values()])
    rows = []
    for lb in labels:
        m = mats[lb]
        _s, r, _o = copeland_ranking(m, m.row_ids)
        d, t = [], []
        for k, rec in m._data.items():
            i, j = map(int, k.split("_"))
            d.append(abs(r[i] - r[j]))
            t.append(rec["winner"] is None)
        d, t = np.array(d, dtype=float), np.array(t)
        q = np.quantile(d, np.linspace(0, 1, 11))
        dec = np.clip(np.searchsorted(q, d, side="right") - 1, 0, 9)
        for b in range(10):
            sel = dec == b
            rows.append({"matrix": lb, "decile": b + 1,
                         "dist_lo": float(d[sel].min()),
                         "dist_hi": float(d[sel].max()),
                         "n_pairs": int(sel.sum()),
                         "tie_rate": float(t[sel].mean()),
                         "tie_rate_matrix": float(t.mean())})
    df = pd.DataFrame(rows)
    run.save_table(df, "tie_profile.csv")
    piv = df.pivot(index="matrix", columns="decile", values="tie_rate")
    run.log((piv.loc[labels] * 100).to_string(float_format="%.1f"))
    run.finish({"matrices": labels})


def _sign_p(d):
    """Exact two-sided sign test on paired differences (zeros dropped)."""
    from math import comb
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    k = sum(1 for x in d if x > 0)
    m = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


def _frac_precision(selected, scores, k):
    """precision@k against a reference given by scores with possible ties:
    objects above the k-th largest score count 1, objects tied with it count
    (free slots) / (number tied), so the value is the expected precision
    under a random tie-break of the reference."""
    s = np.asarray(scores, float)
    vk = np.sort(s)[::-1][k - 1]
    above = s > vk
    tied = s == vk
    w_tied = (k - int(above.sum())) / int(tied.sum())
    return float(sum(1.0 if above[x] else (w_tied if tied[x] else 0.0)
                     for x in selected[:k]) / k)


def nb24_topk_pdd():
    """Protocol item 4 (top-k) of the article, frozen as written, on P-DD as
    held-out data, scored against the HUMAN top k (fractional precision for
    ties in the human means) and against the judge's Copeland reference.
    Draw r: one random order of all pairs (random.Random(34000 + r)); the
    first 600 pairs are the pilot; input permutation random.Random(35000 + r),
    pivot seed r. k = 10 (threshold 0.4) and k = 25, the share of k = 50 at
    N = 400, with the stricter k = 50 threshold 0.3. Every top-k algorithm is
    paired with BT on as many random pairs (prefix of the same order); BT at
    ln N + 3 (pilot included) and twice that; the full quicksort order."""
    from ranklib.topk import TOPK_NAMES, run_topk
    cache = os.path.join(
        MATRICES, "PDD.jsonl")
    csvin = os.path.join(DATA, "pdd_context_200.csv")
    N, PILOT, DRAWS = 200, 600, 100
    KS = {10: 0.4, 25: 0.3}
    b_conn = int(round(N * (np.log(N) + 3.0) / 2.0))
    run = Run("nb24_topk_pdd",
              {"purpose": "item 4 of the protocol (top-k) on P-DD as held-out "
                          "data, scored against the human top k "
                          "and the Copeland reference",
               "pilot_pairs": PILOT, "draws": DRAWS,
               "k_thresholds": {str(k): v for k, v in KS.items()},
               "budget_conn": b_conn,
               "seeds": "draw r: pairs random.Random(34000 + r); permutation "
                        "random.Random(35000 + r); pivot seed r",
               "human_ties": "fractional precision: objects tied with the "
                             "k-th human mean share the free slots"},
              inputs=[csvin, cache])
    V, kinds, _rec, _u, _b = load_cache(cache, N)
    rows = list(csv.DictReader(io.open(csvin, encoding="utf-8", newline="")))
    hm = np.array([float(r["human_mean"]) for r in rows])
    _sc, _ref, ref_order = copeland_ref(V)
    win = (lambda M: (lambda i, j: int(M[i, j])))(V)
    iu, ju = np.triu_indices(N, 1)
    TOT = len(iu)
    ids = list(range(N))

    def bt_order(sel):
        a, b = iu[sel], ju[sel]
        th = bt_theta_dense_pairs(N, a, b, V[a, b])
        return [int(x) for x in np.argsort(-th, kind="stable")]

    out = []
    for r in range(DRAWS):
        order = random.Random(34000 + r).sample(range(TOT), TOT)
        tau_hat = float(np.mean(V[iu[order[:PILOT]], ju[order[:PILOT]]] == 0))
        perm = random.Random(35000 + r).sample(ids, N)
        cache_bt = {}

        def bt_top(m):
            if m not in cache_bt:
                cache_bt[m] = bt_order(order[:m])
            return cache_bt[m]

        q_o, _qc, q_keys = run_sort("quicksort", win, perm, seed=r,
                                    record_pairs=True)
        for k, thr in KS.items():
            base = {"draw": r, "k": k, "pilot_tau_hat": tau_hat,
                    "protocol_choice": ("quickselect" if tau_hat <= thr
                                        else "random_bt")}

            def emit(method, budget, o, o_bt=None):
                rec = {**base, "method": method, "budget": budget,
                       "prec_human": _frac_precision(o, hm, k),
                       "prec_reference": len(set(o[:k]) & set(ref_order[:k]))
                       / k}
                if o_bt is not None:
                    rec["prec_human_bt_equal"] = _frac_precision(o_bt, hm, k)
                    rec["prec_reference_bt_equal"] = len(
                        set(o_bt[:k]) & set(ref_order[:k])) / k
                out.append(rec)

            for name in TOPK_NAMES:
                o, _calls, pairs = run_topk(name, win, perm, k, seed=r)
                emit(name, len(pairs), o, bt_top(len(pairs)))
            emit("quicksort_full", len(q_keys), q_o, bt_top(len(q_keys)))
            emit("bt_random_conn", b_conn, bt_top(b_conn))
            emit("bt_random_2conn", 2 * b_conn, bt_top(2 * b_conn))
    df = pd.DataFrame(out)
    th_full = bt_theta_dense(V)
    full_order = [int(x) for x in np.argsort(-th_full, kind="stable")]
    ceil = pd.DataFrame([
        {"k": k, "method": m, "prec_human": _frac_precision(o, hm, k),
         "prec_reference": len(set(o[:k]) & set(ref_order[:k])) / k}
        for k in KS for m, o in (("bt_full_tournament", full_order),
                                 ("copeland_reference", ref_order))])
    recs = []
    for (k, mth), g in df.groupby(["k", "method"]):
        rec = {"k": k, "method": mth, "budget_mean": float(g.budget.mean()),
               "budget_min": int(g.budget.min()),
               "budget_max": int(g.budget.max())}
        for col in ("prec_human", "prec_reference"):
            rec[f"{col}_mean"] = float(g[col].mean())
            rec[f"{col}_ci95"] = float(1.984 * g[col].std(ddof=1)
                                       / np.sqrt(len(g)))
            if f"{col}_bt_equal" in g and g[f"{col}_bt_equal"].notna().all():
                d = (g[f"{col}_bt_equal"] - g[col]).tolist()
                rec[f"{col}_bt_equal_mean"] = float(
                    g[f"{col}_bt_equal"].mean())
                rec[f"{col}_diff_bt_minus_method"] = float(np.mean(d))
                rec[f"{col}_sign_p"] = _sign_p(d)
        recs.append(rec)
    summ = pd.DataFrame(recs)
    # the protocol's choice per draw against the alternative
    proto = []
    for k in KS:
        g = df[df.k == k].pivot_table(index="draw", columns="method",
                                      values="prec_human")
        ch = df[(df.k == k) & (df.method == "quickselect")].set_index(
            "draw").protocol_choice
        chosen = np.where(ch == "quickselect", g["quickselect"],
                          g["bt_random_conn"])
        proto.append({"k": k, "quickselect_chosen": int(
            (ch == "quickselect").sum()), "draws": DRAWS,
            "prec_human_protocol_mean": float(np.mean(chosen)),
            "prec_human_quickselect_mean": float(g["quickselect"].mean()),
            "prec_human_bt_conn_mean": float(g["bt_random_conn"].mean()),
            "sign_p_quickselect_vs_bt_conn": _sign_p(
                (g["bt_random_conn"] - g["quickselect"]).tolist())})
    run.save_table(df, "topk_pdd_long.csv")
    run.save_table(summ, "topk_pdd_summary.csv")
    run.save_table(ceil, "topk_pdd_ceiling.csv")
    run.save_table(pd.DataFrame(proto), "topk_pdd_protocol.csv")
    t = df[(df.k == 10) & (df.method == "quickselect")].pilot_tau_hat
    run.log(f"pilot {PILOT} pairs: tie rate {t.mean():.3f} "
            f"({t.min():.3f}–{t.max():.3f}), tournament {kinds['total'] / TOT:.3f}")
    run.log(summ.to_string(index=False, float_format="%.3f"))
    run.log(ceil.to_string(index=False, float_format="%.3f"))
    run.log(pd.DataFrame(proto).to_string(index=False, float_format="%.3f"))
    run.finish({"draws": DRAWS})


def nb25_topk_input_order():
    """Input-order diagnostic for the top-k algorithms on the five matrices:
    over the 100 input permutations of nb03/nb22 (random.Random(1000 + p),
    pivot seed p) the mean input-position percentile of the k objects
    returned (0 = first in the input, 100 = last; 50 = no dependence on the
    input order), with the reference top k and the full quicksort for
    comparison."""
    from ranklib.experiments import load_matrices
    from ranklib.topk import TOPK_NAMES, run_topk
    from ranklib.aggregators import copeland_ranking
    labels = ["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2",
              "Qwen3-v3-bidir", "llama-v2"]
    KS, NPERM = (10, 50), 100
    mats = load_matrices(DATA, labels)
    run = Run("nb25_topk_input_order",
              {"purpose": "input-order diagnostic for the top-k algorithms "
                          "on the real matrices",
               "matrices": labels, "ks": list(KS), "n_perm": NPERM,
               "measure": "mean input-position percentile of the k objects "
                          "returned, 100 * pos / (N - 1)"},
              inputs=matrix_paths_safe(labels))
    out = []
    for lb in labels:
        M = mats[lb]
        win = M.winner_fn()
        ids = M.row_ids
        n = len(ids)
        _s, _r, gold = copeland_ranking(M, ids)
        for p in range(NPERM):
            order = list(ids)
            random.Random(1000 + p).shuffle(order)
            pos = {x: i for i, x in enumerate(order)}
            pct = lambda sel: 100.0 * float(np.mean([pos[x] for x in sel])) \
                / (n - 1)
            q_o, _c = run_sort("quicksort", win, order, seed=p)[:2]
            for k in KS:
                base = {"matrix": lb, "perm": p, "k": k}
                out.append({**base, "method": "reference",
                            "input_pct": pct(gold[:k])})
                out.append({**base, "method": "quicksort_full",
                            "input_pct": pct(q_o[:k])})
                for name in TOPK_NAMES:
                    o, _calls, _pairs = run_topk(name, win, order, k, seed=p)
                    out.append({**base, "method": name,
                                "input_pct": pct(o[:k])})
        run.log(f"-- {lb}: {NPERM} permutations")
    df = pd.DataFrame(out)
    summ = df.groupby(["matrix", "k", "method"]).input_pct.agg(
        ["mean", "std"]).reset_index()
    run.save_table(df, "topk_input_order_long.csv")
    run.save_table(summ, "topk_input_order_summary.csv")
    piv = summ.pivot_table(index=["k", "method"], columns="matrix",
                           values="mean")[labels]
    run.log(piv.to_string(float_format="%.1f"))
    run.finish({"matrices": labels})


def _betacf(a, b, x):
    """Continued fraction of the incomplete beta function (Numerical
    Recipes, betacf)."""
    import math
    MAXIT, EPS, FPMIN = 300, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betai(a, b, x):
    import math
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _ttest_p(d):
    """Two-sided paired t-test p-value (Student t via the incomplete beta);
    equivalent to the 95 % t-interval criterion used in the runs."""
    d = np.asarray(d, float)
    n = len(d)
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / (sd / np.sqrt(n))
    df = n - 1
    return float(_betai(0.5 * df, 0.5, df / (df + t * t)))


def _holm(pvals, alpha=0.05):
    """Holm step-down: boolean array of rejections at FWER alpha."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    rej = np.zeros(m, bool)
    for rank, idx in enumerate(order):
        if p[idx] <= alpha / (m - rank):
            rej[idx] = True
        else:
            break
    return rej


def nb26_multiple_comparisons():
    """Holm correction for every count of significant cells reported in the
    article. Reads the stored per-
    realization results (read-only), recomputes per cell the test the run
    used (paired t for the equal-budget and baseline runs, exact sign test
    for top-k and scale) and reports, per family, the counts at the
    per-cell 5 % level and after Holm (family-wise 5 %)."""
    R = os.path.join(HERE, "results")
    F18 = os.path.join(R, "20261206_115840_nb18_equal_budget_fine")
    F15 = os.path.join(R, "20261205_220620_nb15_baselines_sim")
    F22 = os.path.join(R, "20261207_190825_nb22_topk")
    F23 = os.path.join(R, "20261207_192038_nb23_scale")
    inputs = [os.path.join(F18, "equal_budget_long.csv"),
              os.path.join(F15, "equal_budget_long.csv"),
              os.path.join(F22, "topk_sim_long.csv"),
              os.path.join(F23, "scale_long.csv")]
    run = Run("nb26_multiple_comparisons",
              {"purpose": "Holm correction for the counts of significant cells "
                          "reported in the article",
               "alpha": 0.05, "sources": inputs}, inputs=inputs)
    fam_rows, cell_rows = [], []

    def family(name, cells, test):
        """cells: list of (cell_label_dict, diff array), diff = A - B with
        A the method named first in the family name."""
        ps = np.array([(_ttest_p if test == "t" else _sign_p)(d)
                       for _c, d in cells])
        means = np.array([float(np.mean(d)) for _c, d in cells])
        raw = ps < 0.05
        hol = _holm(ps)
        for (c, _d), p, m_, r_, h_ in zip(cells, ps, means, raw, hol):
            cell_rows.append({"family": name, **c, "diff_mean": m_, "p": p,
                              "sig_raw": bool(r_), "sig_holm": bool(h_)})
        fam_rows.append({
            "family": name, "test": test, "cells": len(cells),
            "first_better_raw": int((raw & (means > 0)).sum()),
            "second_better_raw": int((raw & (means < 0)).sum()),
            "ns_raw": int((~raw).sum()),
            "first_better_holm": int((hol & (means > 0)).sum()),
            "second_better_holm": int((hol & (means < 0)).sum()),
            "ns_holm": int((~hol).sum())})

    # nb18: BT on random pairs at quicksort's budget vs quicksort; fixed budget
    L = pd.read_csv(os.path.join(F18, "equal_budget_long.csv"))
    cfg = json.load(io.open(os.path.join(F18, "config.json"), encoding="utf-8"))
    params = cfg.get("params", cfg)
    d_curve = params.get("D_CURVE")
    CELL = ["tie_model", "beta", "tau"]
    cells, cells_fix = [], []
    D = np.asarray(d_curve, float)
    cols = [f"bt_random_d{d:g}" for d in d_curve]
    tau0 = L.tau.min()
    q0 = (L[(L.method == "quicksort_order") & (L.tau == tau0)]
          .groupby(["tie_model", "beta"])["d_per_object"].mean())
    for k, g in L.groupby(CELL):
        piv = g.pivot(index="rep", columns="method", values="rho_truth")
        lab = {"tie_model": k[0], "error_rate": float(
            g.error_rate.iloc[0]), "tau": k[2]}
        cells.append((lab, (piv["bt_random_qs_budget"]
                            - piv["quicksort_order"]).to_numpy()))
        d0 = float(q0.loc[(k[0], k[1])])
        rnd = np.array([np.interp(d0, D, row)
                        for row in piv[cols].to_numpy()])
        cells_fix.append((lab, rnd - piv["quicksort_order"].to_numpy()))
    family("nb18 BT random (qs budget) - quicksort, both tie models", cells,
           "t")
    family("nb18 BT random (fixed budget) - quicksort, both tie models",
           cells_fix, "t")
    # nb15 baselines in the simulation
    L = pd.read_csv(os.path.join(F15, "equal_budget_long.csv"))
    pairs = [("repeated_qs_bt_conn", "bt_random_conn"),
             ("repeated_qs_bt_2conn", "bt_random_2conn"),
             ("quicksort_coin", "quicksort_order"),
             ("merge_coin", "merge_order"),
             ("heapsort_coin", "heapsort_order")]
    groups = list(L.groupby(CELL))
    for a_, b_ in pairs:
        cells = []
        for k, g in groups:
            piv = g.pivot(index="rep", columns="method", values="rho_truth")
            cells.append(({"tie_model": k[0], "error_rate": float(
                g.error_rate.iloc[0]), "tau": k[2]},
                (piv[a_] - piv[b_]).to_numpy()))
        family(f"nb15 {a_} - {b_}", cells, "t")
    # nb22 top-k in the simulation: BT at an equal budget - method
    L = pd.read_csv(os.path.join(F22, "topk_sim_long.csv"))
    L = L[L.precision_bt_equal.notna()]
    for (k, m), g in L.groupby(["k", "method"]):
        cells = []
        for (b, t), gg in g.groupby(["beta", "tau"]):
            cells.append(({"k": int(k), "error_rate": float(
                gg.error_rate.iloc[0]), "tau": t},
                (gg.precision_bt_equal - gg.precision).to_numpy()))
        family(f"nb22 k={k} BT equal budget - {m}", cells, "sign")
    # nb23 scale: quickselect and quicksort against BT at their budgets
    L = pd.read_csv(os.path.join(F23, "scale_long.csv"))
    idx = ["n", "beta", "tau", "rep"]
    for n in sorted(L.n.unique()):
        Ln = L[L.n == n]
        specs = [("quicksort", "quicksort_order", "bt_random_qs_budget",
                  "rho_truth")]
        specs += [(f"quickselect k={k}", f"quickselect_k{k}",
                   f"bt_random_qsel_k{k}_budget", f"prec{k}")
                  for k in (10, 50)]
        for lab, ma, mb, col in specs:
            A = Ln[Ln.method == mb].set_index(idx)[col]
            B = Ln[Ln.method == ma].set_index(idx)[col]
            d = (A - B).dropna()
            cells = [({"n": int(n), "beta": b, "tau": t}, gg.to_numpy())
                     for (b, t), gg in d.groupby(level=["beta", "tau"])]
            family(f"nb23 N={n} BT at budget of {lab} - {lab}", cells,
                   "sign")
    fam = pd.DataFrame(fam_rows)
    run.save_table(fam, "holm_families.csv")
    run.save_table(pd.DataFrame(cell_rows), "holm_cells.csv")
    run.log(fam.to_string(index=False))
    run.finish({"families": len(fam)})


def nb27_cost_accuracy():
    """Cost-accuracy summary for GA2 and LR2: per method the distinct pairs requested, model calls (two per
    pair, both matrices are bidirectional), rho to the Copeland reference,
    precision@10 and the correlation of the output with the input order.
    Runs p = 0..99 as in nb03/nb22: input permutation random.Random(1000 + p),
    pivot seed p, random key order random.Random(100 + p) for BT on random
    pairs (prefixes). Time per pair: wall-clock rate of the GA2 tournament
    (started/finished in its status file)."""
    import datetime as _dt
    import math
    from ranklib.aggregators import bt_ranking, copeland_ranking
    from ranklib.experiments import load_matrices
    from ranklib.topk import run_topk
    labels = ["Gemma4-v3-bidir", "llama-v2"]
    NPERM, K = 100, 10
    mats = load_matrices(DATA, labels)
    st = json.load(io.open(os.path.join(
        MATRICES, "GA2.status.json"), encoding="utf-8"))
    wall = (_dt.datetime.fromisoformat(st["finished_at"])
            - _dt.datetime.fromisoformat(st["started_at"])).total_seconds()
    sec_per_pair = wall / 79401
    run = Run("nb27_cost_accuracy",
              {"purpose": "summary table “cost - accuracy” for "
                          "the supplement",
               "matrices": labels, "n_perm": NPERM, "k": K,
               "ga2_wall_seconds": wall, "seconds_per_pair": sec_per_pair},
              inputs=matrix_paths_safe(labels))
    out = []
    for lb in labels:
        M = mats[lb]
        win = M.winner_fn()
        ids = M.row_ids
        n = len(ids)
        _s, ref, gold = copeland_ranking(M, ids)
        top = set(gold[:K])
        all_keys = list(M._data.keys())
        b_conn = int(round(n * (math.log(n) + 3.0) / 2.0))
        for p in range(NPERM):
            order = list(ids)
            random.Random(1000 + p).shuffle(order)
            inp = {x: i for i, x in enumerate(order)}
            kord = random.Random(100 + p).sample(all_keys, len(all_keys))

            def emit(method, pairs, o, full=True):
                rec = {"matrix": lb, "perm": p, "method": method,
                       "pairs": pairs,
                       "prec10": len(set(o[:K]) & top) / K}
                if full:
                    rk = ranks_from_order(o)
                    rec["rho_reference"] = spearman(rk, ref)
                    rec["corr_input"] = spearman(rk, inp)
                out.append(rec)

            for m in (b_conn, 2 * b_conn):
                _s2, _r2, o = bt_ranking(M.subset(kord[:m]), ids)
                emit("bt_random_conn" if m == b_conn else "bt_random_2conn",
                     m, o)
            for algo in ("quicksort", "merge", "heapsort"):
                o, _c, keys = run_sort(algo, win, order, seed=p,
                                       record_pairs=True)
                emit(algo, len(keys), o)
            o, _c, pairs = run_topk("quickselect", win, order, K, seed=p)
            emit("quickselect_k10", len(pairs), o, full=False)
        out.append({"matrix": lb, "perm": -1, "method": "full_tournament",
                    "pairs": n * (n - 1) // 2, "prec10": 1.0,
                    "rho_reference": 1.0, "corr_input": 0.0})
        run.log(f"-- {lb}: {NPERM} permutations")
    df = pd.DataFrame(out)
    summ = df.groupby(["matrix", "method"]).agg(
        pairs_mean=("pairs", "mean"), pairs_min=("pairs", "min"),
        pairs_max=("pairs", "max"), rho_reference=("rho_reference", "mean"),
        prec10=("prec10", "mean"), corr_input=("corr_input", "mean")
    ).reset_index()
    summ["calls_mean"] = 2 * summ.pairs_mean
    summ["model_minutes"] = summ.pairs_mean * sec_per_pair / 60.0
    run.save_table(df, "cost_accuracy_long.csv")
    run.save_table(summ, "cost_accuracy_summary.csv")
    run.log(f"GA2 tournament wall time {wall:.0f} s, {sec_per_pair:.4f} s/pair")
    run.log(summ.to_string(index=False, float_format="%.3f"))
    run.finish({"seconds_per_pair": sec_per_pair})


def nb28_permuted_external():
    """Sorting algorithms on P-DD and on the translated corpus, averaged over
    100 random input orders (the paper's convention for Tables 2 and S2).

    nb08 and nb10 ran the sorts on the file order only. P-DD uses the
    permutations of nb10 (random.Random(20260925)), so its agreement with the
    reference and with the input must repeat input_order.csv; the agreement
    with the human ranking is new. The translated corpus uses the permutations
    of nb03 (random.Random(1000 + p)); GA2 is included as a check against
    Table 2. The quicksort pivot seed is fixed at 0, as in nb03 and nb10."""
    man = json.load(open(os.path.join(DATA, "MANIFEST.json"), encoding="utf-8"))
    B = "GA2_"
    pdd = os.path.join(
        MATRICES, "PDD.jsonl")
    csvin = os.path.join(DATA, "pdd_context_200.csv")
    SRC = {"P-DD": (pdd, 200),
           "GA2": (os.path.join(DATA, man["matrices"]["Gemma4-v3-bidir"]), 399),
           "GA2(en_ru)": (os.path.join(MATRICES, B + "en_ru.jsonl"), 399),
           "GA2(en)": (os.path.join(
               MATRICES, B + "en.jsonl"), 399)}
    NPERM = 100
    run = Run("nb28_permuted_external",
              {"purpose": "sorting algorithms on P-DD and on the translated corpus, averaged "
                          "over random input orders",
               "n_permutations": NPERM, "quicksort_pivot_seed": 0,
               "permutations": "P-DD: Random(20260925).sample, as nb10; "
                               "others: Random(1000 + p).shuffle, as nb03"},
              inputs=[p for p, _n in SRC.values()] + [csvin])
    rows = list(csv.DictReader(io.open(csvin, encoding="utf-8", newline="")))
    hm = [float(r["human_mean"]) for r in rows]
    href = _ranks_from_scores(dict(enumerate(hm)), list(range(200)))[0]
    out = []
    for tag, (path, n) in SRC.items():
        V, _kinds, _rec, _uniq, _bad = load_cache(path, n)
        _sc, ref, _o = copeland_ref(V)
        win = (lambda M: (lambda i, j: int(M[i, j])))(V)
        ids = list(range(n))
        if tag == "P-DD":
            rng = random.Random(20260925)
            perms = [rng.sample(ids, n) for _ in range(NPERM)]
        else:
            perms = []
            for p in range(NPERM):
                order = list(ids)
                random.Random(1000 + p).shuffle(order)
                perms.append(order)
        for algo, _ru in SORTS:
            kw = {"seed": 0} if algo == "quicksort" else {}
            for pi, perm in enumerate(perms):
                o, c = run_sort(algo, win, perm, **kw)
                rk = ranks_from_order(o)
                out.append({"matrix": tag, "algorithm": algo,
                            "permutation": pi, "comparisons": c,
                            "rho_reference": spearman(rk, ref),
                            "rho_input": spearman(rk, ranks_from_order(perm)),
                            "rho_human": spearman(rk, href)
                            if tag == "P-DD" else np.nan})
        run.log(f"-- {tag}: {NPERM} permutations")
    df = pd.DataFrame(out)
    summ = df.groupby(["matrix", "algorithm"]).agg(
        rho_reference_mean=("rho_reference", "mean"),
        rho_reference_sd=("rho_reference", "std"),
        rho_input_mean=("rho_input", "mean"),
        rho_human_mean=("rho_human", "mean"),
        rho_human_sd=("rho_human", "std")).reset_index()
    run.save_table(df, "permuted_external_long.csv")
    run.save_table(summ, "permuted_external_summary.csv")
    run.log(summ.to_string(index=False, float_format="%.3f"))
    run.finish({"matrices": len(SRC)})


def nb29_rerun_agreement():
    """Do repeated runs of a sorting algorithm reveal its error?

    Agreement (Spearman) between the outputs of runs of one algorithm on one
    matrix: (a) the same input order, for quicksort with different pivot
    seeds (the other sorts are deterministic on cached verdicts, so their
    reruns coincide by construction, checked here); (b) different random
    input orders. Input orders are those of nb03 (random.Random(1000 + p))."""
    LB = ["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2", "Qwen3-v3-bidir",
          "llama-v2"]
    NIN, NPIV = 30, 10
    paths = {lb: matrix_paths_safe([lb])[0] for lb in LB}
    run = Run("nb29_rerun_agreement",
              {"purpose": "agreement between repeated runs of the sorting algorithms",
               "matrices": LB, "n_input_orders": NIN, "n_pivot_seeds": NPIV},
              inputs=list(paths.values()))
    rows = []
    for lb in LB:
        V, _k, _r, _u, _b = load_cache(paths[lb], 399)
        _sc, ref, _o = copeland_ref(V)
        win = (lambda M: (lambda i, j: int(M[i, j])))(V)
        perms = []
        for p in range(NIN):
            order = list(range(399))
            random.Random(1000 + p).shuffle(order)
            perms.append(order)
        for algo, _ru in SORTS:
            seeds = range(NPIV) if algo == "quicksort" else (None, None)
            first, same, gold = [], [], []
            for perm in perms:
                R = []
                for s in seeds:
                    kw = {} if s is None else {"seed": s}
                    o, _c = run_sort(algo, win, perm, **kw)
                    R.append(ranks_from_order(o))
                first.append(R[0])
                gold += [spearman(r, ref) for r in R]
                same += [spearman(a, b)
                         for a, b in itertools.combinations(R, 2)]
            cross = [spearman(a, b)
                     for a, b in itertools.combinations(first, 2)]
            rows.append({"matrix": lb, "algorithm": algo,
                         "same_input_mean": float(np.mean(same)),
                         "same_input_min": float(np.min(same)),
                         "other_input_mean": float(np.mean(cross)),
                         "other_input_min": float(np.min(cross)),
                         "rho_reference_mean": float(np.mean(gold))})
        run.log(f"-- {lb}")
    df = pd.DataFrame(rows)
    run.save_table(df, "rerun_agreement.csv")
    run.log(df.to_string(index=False, float_format="%.3f"))
    run.finish({"matrices": len(LB)})


def nb31_quicksort_planned_budget():
    """Quicksort against random pairs at the budget the protocol plans.

    The equal-budget runs (nb13, nb18) give BT as many random pairs as
    quicksort requested. The protocol plans ln N + 3 comparisons per object
    for BT instead, and the choice of quicksort needs a pilot first. Both are
    read from the saved realizations of nb23 (N up to 10^4, threshold tie
    model) and nb18 (N = 400, both tie models): the difference of rho to the
    true order is paired by realization, the pilot adds 2 * 600 / N
    comparisons per object to quicksort and nothing to BT, which reuses its
    pairs. Sign as in Table S14: BT minus quicksort."""
    R23, R18 = "20261207_192038_nb23_scale", "20261206_115840_nb18_equal_budget_fine"
    SRC = [os.path.join(HERE, "results", R23, "scale_long.csv"),
           os.path.join(HERE, "results", R18, "equal_budget_long.csv")]
    PILOT, T95 = 600, 2.0452          # t quantile for 30 realizations
    run = Run("nb31_quicksort_planned_budget",
              {"purpose": "quicksort against BT on random pairs at the "
                          "protocol budget ln N + 3 (with and without the pilot)",
               "sources": [R23, R18], "pilot_pairs": PILOT}, inputs=SRC)
    a = pd.read_csv(SRC[0], encoding="utf-8-sig")
    a = a[(a.method == "quicksort_order") |
          ((a.method == "bt_random") & (a.is_conn_rule.astype(str) == "True"))]
    a = a.assign(source="nb23", tie_model="threshold")
    b = pd.read_csv(SRC[1], encoding="utf-8-sig")
    b = b[b.method.isin(["quicksort_order", "bt_random_conn"])]
    b = b.assign(source="nb18")
    key = ["source", "tie_model", "n", "error_rate", "tau"]
    d = pd.concat([a, b], ignore_index=True)[
        key + ["rep", "method", "d_per_object", "rho_truth"]]
    isq = d.method == "quicksort_order"
    j = d[isq].merge(d[~isq], on=key + ["rep"], suffixes=("_qs", "_bt"))
    assert 2 * len(j) == len(d)
    j["diff"] = j.rho_truth_bt - j.rho_truth_qs
    rows = []
    for k, g in j.groupby(key):
        assert len(g) == 30
        ci = T95 * g["diff"].std(ddof=1) / np.sqrt(len(g))
        m, dq = g["diff"].mean(), g.d_per_object_qs.mean()
        rows.append({**dict(zip(key, k)), "n_real": len(g),
                     "d_quicksort": dq,
                     "d_quicksort_with_pilot": dq + 2 * PILOT / k[2],
                     "d_bt": g.d_per_object_bt.mean(),
                     "rho_quicksort": g.rho_truth_qs.mean(),
                     "rho_bt": g.rho_truth_bt.mean(),
                     "diff_mean": m, "diff_ci95": ci,
                     "quicksort_better": bool(m + ci < 0),
                     "bt_better": bool(m - ci > 0)})
    df = pd.DataFrame(rows)
    df["quicksort_cheaper_with_pilot"] = df.d_quicksort_with_pilot < df.d_bt
    run.save_table(df, "quicksort_planned_budget.csv")
    for (src, tm, n), g in df.groupby(["source", "tie_model", "n"]):
        g = g.assign(eps=(100 * g.error_rate).round(1))
        head = f"{src}, {tm}, N = {n}"
        for col, fmt in (("diff_mean", "%.3f"),
                         ("d_quicksort_with_pilot", "%.1f")):
            run.log(f"{head}: {col} (BT at {g.d_bt.mean():.1f} per object)")
            run.log(g.pivot(index="eps", columns="tau", values=col)
                    .to_string(float_format=lambda x, f=fmt: f % x))
        lst = lambda s: ", ".join(f"({x}, {y})" for x, y in  # noqa: E731
                                  zip(s.eps, s.tau)) or "none"
        run.log(f"  quicksort better in {int(g.quicksort_better.sum())}, BT "
                f"in {int(g.bt_better.sum())} of {len(g)} cells; n.s.: "
                + lst(g[~g.quicksort_better & ~g.bt_better]))
        run.log("  quicksort better: " + lst(g[g.quicksort_better]))
        run.log("  better and cheaper with the pilot: "
                + lst(g[g.quicksort_better & g.quicksort_cheaper_with_pilot]))
    run.finish({"cells": len(df)})


def nb32_quickselect_planned_budget():
    """Quickselect against random pairs at the budget the protocol plans.

    As nb31, for top-k queries: precision@k of quickselect at the budget it
    requests and of BT at ln N + 3 random comparisons per object, paired by
    realization of nb23 (threshold tie model, N up to 10^4). Positive
    difference: quickselect is more accurate. The pilot adds 2 * 600 / N
    comparisons per object to quickselect."""
    R23 = "20261207_192038_nb23_scale"
    SRC = os.path.join(HERE, "results", R23, "scale_long.csv")
    PILOT, T95 = 600, 2.0452          # t quantile for 30 realizations
    run = Run("nb32_quickselect_planned_budget",
              {"purpose": "quickselect against BT on random pairs at the "
                          "protocol budget ln N + 3 (with and without the pilot)",
               "source": R23, "pilot_pairs": PILOT}, inputs=[SRC])
    a = pd.read_csv(SRC, encoding="utf-8-sig")
    key = ["n", "error_rate", "tau"]
    b = a[(a.method == "bt_random") & (a.is_conn_rule.astype(str) == "True")]
    rows = []
    for k in (10, 50):
        q = a[a.method == f"quickselect_k{k}"]
        j = q.merge(b, on=key + ["rep"], suffixes=("_qsel", "_bt"))
        assert len(j) == len(q) == len(b)
        j["diff"] = j[f"prec{k}_qsel"] - j[f"prec{k}_bt"]
        for kk, g in j.groupby(key):
            assert len(g) == 30
            m, ci = g["diff"].mean(), T95 * g["diff"].std(ddof=1) / np.sqrt(30)
            dq = g.d_per_object_qsel.mean()
            rows.append({"k": k, **dict(zip(key, kk)), "n_real": len(g),
                         "d_quickselect": dq,
                         "d_quickselect_with_pilot": dq + 2 * PILOT / kk[0],
                         "d_bt": g.d_per_object_bt.mean(),
                         "precision_quickselect": g[f"prec{k}_qsel"].mean(),
                         "precision_bt": g[f"prec{k}_bt"].mean(),
                         "diff_mean": m, "diff_ci95": ci,
                         "quickselect_better": bool(m - ci > 0),
                         "bt_better": bool(m + ci < 0)})
    df = pd.DataFrame(rows)
    run.save_table(df, "quickselect_planned_budget.csv")
    for (k, n), g in df.groupby(["k", "n"]):
        g = g.assign(eps=(100 * g.error_rate).round(1))
        run.log(f"k = {k}, N = {n}: quickselect - BT at ln N + 3 "
                f"({g.d_bt.mean():.1f} per object)")
        run.log(g.pivot(index="eps", columns="tau", values="diff_mean")
                .to_string(float_format=lambda x: f"{x:+.3f}"))
        z = g[g.tau <= 0.2 + 1e-9]
        for lab, zz in (("eps <= 9.4 %", z[z.eps <= 9.4]), ("all eps", z)):
            run.log(f"  tau <= 0.2, {lab}: difference {zz.diff_mean.min():+.3f}"
                    f" to {zz.diff_mean.max():+.3f}, significantly worse in "
                    f"{int(zz.bt_better.sum())} of {len(zz)}; quickselect asks "
                    f"{zz.d_quickselect.min():.1f}-{zz.d_quickselect.max():.1f}"
                    f" per object")
    run.finish({"cells": len(df)})


def _heap_n_job(args):
    n, tau, rep, beta = args
    from ranklib.simulation import gen_verdicts
    rng = np.random.default_rng([20261213, n, int(round(100 * tau)), rep])
    s = rng.standard_normal(n)
    V, _tie = gen_verdicts(s, beta, "threshold", tau, rng)
    VL = V.tolist()
    true = ranks_from_order(list(np.argsort(-s, kind="stable")))
    order = [int(x) for x in rng.permutation(n)]
    out = []
    for algo in ("heapsort", "quicksort", "merge"):
        o, c = run_sort(algo, lambda i, j: VL[i][j], order, seed=rep)
        out.append({"n": n, "tau": tau, "rep": rep, "algorithm": algo,
                    "rho_truth": spearman(ranks_from_order(o), true),
                    "d_per_object": 2 * c / n})
    return out


def nb33_sorts_by_set_size():
    """Does the tie rate at which a sort fails depend on the set size?

    Heapsort, quicksort and merge sort in the simulation at beta = 4
    (eps = 9.4 %), threshold tie model, random input order, N = 200 to 2000,
    30 realizations per point."""
    from concurrent.futures import ProcessPoolExecutor
    NS, TAUS, REPS, BETA = (200, 400, 1000, 2000), (0.1, 0.2, 0.3, 0.4, 0.6), 30, 4.0
    run = Run("nb33_sorts_by_set_size",
              {"purpose": "dependence of the thresholds of the sorting algorithms on the set size",
               "ns": list(NS), "taus": list(TAUS), "reps": REPS, "beta": BETA},
              inputs=[])
    jobs = [(n, t, r, BETA) for n in NS for t in TAUS for r in range(REPS)]
    with ProcessPoolExecutor(8) as ex:
        rows = [x for y in ex.map(_heap_n_job, jobs) for x in y]
    df = pd.DataFrame(rows)
    run.save_table(df, "sorts_by_set_size_long.csv")
    s = (df.groupby(["algorithm", "n", "tau"]).rho_truth
         .agg(["mean", "std", "size"]).reset_index())
    s["ci95"] = 2.0452 * s["std"] / np.sqrt(s["size"])
    run.save_table(s, "sorts_by_set_size_summary.csv")
    run.log(s.pivot(index=["algorithm", "n"], columns="tau", values="mean")
            .to_string(float_format="%.3f"))
    run.log(f"largest 95 % half-width: {s.ci95.max():.3f}")
    run.finish({"realizations": len(jobs)})


def matrix_paths_safe(labels):
    from ranklib.experiments import matrix_paths
    return matrix_paths(DATA, labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all",
                    choices=["eng", "ext", "traj", "pdd",
                             "qa2", "ties", "pdd_topk", "topk_input", "holm", "cost", "perm_ext",
                             "rerun", "planned",
                             "planned_topk", "set_size", "all"])
    a = ap.parse_args()
    if a.which in ("eng", "all"):
        nb08_english()
    if a.which in ("ext", "all"):
        nb10_external()
    if a.which in ("traj", "all"):
        nb12_trajectory_ties()
    if a.which in ("pdd", "all"):
        nb17_protocol_pdd()
    if a.which in ("qa2", "all"):
        nb20_protocol_qa2()
    if a.which in ("ties", "all"):
        nb21_tie_profile()
    if a.which in ("pdd_topk", "all"):
        nb24_topk_pdd()
    if a.which in ("topk_input", "all"):
        nb25_topk_input_order()
    if a.which in ("holm", "all"):
        nb26_multiple_comparisons()
    if a.which in ("cost", "all"):
        nb27_cost_accuracy()
    if a.which in ("perm_ext", "all"):
        nb28_permuted_external()
    if a.which in ("rerun", "all"):
        nb29_rerun_agreement()
    if a.which in ("planned", "all"):
        nb31_quicksort_planned_budget()
    if a.which in ("planned_topk", "all"):
        nb32_quickselect_planned_budget()
    if a.which in ("set_size", "all"):
        nb33_sorts_by_set_size()


if __name__ == "__main__":
    main()
