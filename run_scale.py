# -*- coding: utf-8 -*-
"""The budget rule d = ln N + 3 and top-k selection at N up to 10^4
(Table S19).

A synthetic judge with verdicts on demand (ranklib.scale), threshold tie model,
N = 400, 1,000, 3,000 and 10,000. BT on random pairs over a grid of comparisons
per object (plus ln N + 3): connectivity of the graph, rho to the truth,
precision@10/50; quicksort and quickselect with BT on as many random pairs.
ZERO LLM calls.

    python -X utf8 run_scale.py
    python -X utf8 run_scale.py --quick    # smoke test
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ranklib.experiments import run_scale_experiment   # noqa: E402

PARAMS = dict(
    NB_ID="nb23_scale",
    NS=[400, 1000, 3000, 10000],
    TAUS=[0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8],   # grid of nb18
    BETAS=[4.0, 1.5, 0.5],
    ERROR_LEVELS=[1, 2, 3, 4, 6, 13],
    REPS=30,
    D_GRID=[2, 4, 6, 8, 10, 12, 16, 20, 30, 40],
    KS=[10, 50],
    MASTER_SEED=20261210,
    WORKERS=14,
)

if __name__ == "__main__":
    if "--quick" in sys.argv:
        PARAMS.update(NB_ID="nb23_scale_quick", NS=[400, 3000],
                      TAUS=[0.0, 0.4], BETAS=[4.0], ERROR_LEVELS=[], REPS=2,
                      WORKERS=2)
    run_scale_experiment(PARAMS)
