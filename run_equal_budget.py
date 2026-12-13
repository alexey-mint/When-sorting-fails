# -*- coding: utf-8 -*-
"""Three ways of spending the budget of one quicksort run: its order, BT on
its pairs, BT on as many random pairs.

    python -X utf8 run_equal_budget.py --real    # Table 6: 30 runs per real matrix
    python -X utf8 run_equal_budget.py --fine    # nb18: the equal-budget simulation
                                                 # (Tables 7, S9, S11-S14), about an hour
    python -X utf8 run_equal_budget.py --quick   # smoke test
    python -X utf8 run_equal_budget.py           # nb13: coarser grid, used by
                                                 # run_baselines.py --sim

In the simulation every method is scored against the TRUE order. The input
order is random; the pivot seed is the number of the realization.
ZERO LLM calls.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ranklib.experiments import run_equal_budget_experiment   # noqa: E402

PARAMS = dict(
    NB_ID="nb13_equal_budget",
    TAUS=[round(0.1 * k, 1) for k in range(9)],      # 0 ... 0.8
    BETAS=[4.0, 1.5, 0.5],                            # anchors of the article
    ERROR_LEVELS=[2, 4, 6, 8, 13, 16],                # errors per 100
    TIE_MODELS=["threshold", "const"],
    REPS=30,
    N=400,
    ALPHA=1.0,
    MASTER_SEED=20261206,
)

# a finer grid near zero ties, a budget curve below d = 2 for the efficiency,
# heapsort variants, the protocol check
FINE_PARAMS = dict(
    NB_ID="nb18_equal_budget_fine",
    TAUS=[0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8],
    BETAS=[4.0, 1.5, 0.5],                            # anchors of the article
    ERROR_LEVELS=[1, 2, 3, 4, 6, 13],                 # ~ logarithmic scale
    TIE_MODELS=["threshold", "const"],
    REPS=30,
    N=400,
    ALPHA=1.0,
    MASTER_SEED=20261207,
    D_CURVE=[0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 40],
    VARIANTS=True,
    N_PILOT=600,
)

REAL_PARAMS = dict(
    NB_ID="nb14_equal_budget_real",
    MATRICES=["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2", "llama-v2",
              "Qwen3-v3-bidir"],
    N_RUNS=30,                    # runs per matrix
    INPUT_ORDERS=["perm", "file"],
    PERM_SEED0=1000,              # permutations of nb03
    RAND_SEED0=100,               # random pairs of Table 6
)

if __name__ == "__main__":
    if "--real" in sys.argv:
        from ranklib.experiments import run_equal_budget_real   # noqa: E402
        run_equal_budget_real(REAL_PARAMS)
        sys.exit(0)
    if "--fine" in sys.argv:
        PARAMS = FINE_PARAMS
    if "--quick" in sys.argv:
        PARAMS = dict(PARAMS)
        PARAMS.update(NB_ID="nb13_equal_budget_quick", TAUS=[0.0, 0.4, 0.8],
                      BETAS=[4.0], ERROR_LEVELS=[], TIE_MODELS=["threshold"],
                      REPS=3)
    run_equal_budget_experiment(PARAMS)
