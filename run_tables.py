# -*- coding: utf-8 -*-
"""The tables that come directly from the verdict matrices.

    python -X utf8 run_tables.py stats     # nb01: Table 1
    python -X utf8 run_tables.py bench     # nb02: one run per matrix on the file order
    python -X utf8 run_tables.py order     # nb03: Tables 2, 4, S2; Figs. 3, S1 (~10 min)
    python -X utf8 run_tables.py budget    # nb04: Table 5; Fig. S5
    python -X utf8 run_tables.py batch     # nb06: Table 9
    python -X utf8 run_tables.py all

bench and budget compare the replay with the reports written when the first
matrices were collected (ranklib.published) and stop on a mismatch. Every run
writes a new folder to results/. ZERO LLM calls.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ranklib import experiments as ex                            # noqa: E402

# GA2, GA1, GR1, LR2, QA2 (data/MANIFEST.json maps the labels to the files)
FIVE = ["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2", "llama-v2",
        "Qwen3-v3-bidir"]
STATS = dict(MATRICES=FIVE)
BENCH = dict(MATRICES=FIVE, QSORT_SEEDS=[0, 1, 2], TOPK=50, VALIDATE=True)
ORDER = dict(MATRICES=FIVE, N_PERM=100, PERM_SEED0=1000, QSORT_SEED=0, TOPK=50)
BUDGET = dict(MATRICES=FIVE, RATES=[0.01, 0.02, 0.05, 0.10, 0.20, 0.50],
              SEEDS=[0, 1, 2], TOPK=50, VALIDATE=True, TRAJECTORY=True)
BATCH = dict(DATA_DIR=None, PAIRS_CSV=None,
             CACHE_SINGLE="data/batch_test/single.jsonl",
             CACHE_BATCH="data/batch_test/batched.jsonl")

STEPS = {"stats": (ex.run_matrix_stats, STATS),
         "bench": (ex.run_algorithms_bench, BENCH),
         "order": (ex.run_input_order, ORDER),
         "budget": (ex.run_budget_curves, BUDGET),
         "batch": (ex.run_batch_test_analysis, BATCH)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=list(STEPS) + ["all"])
    a = ap.parse_args()
    os.chdir(HERE)                       # the batch-test paths are relative
    for name, (fn, params) in STEPS.items():
        if a.what in (name, "all"):
            fn(params)


if __name__ == "__main__":
    main()
