# -*- coding: utf-8 -*-
"""Further baselines: BT with the Davidson tie parameter, repeated randomized
quicksort + BT (Maystre, Grossglauser 2017), a coin flip on every tie.
ZERO LLM calls.

    python -X utf8 run_baselines.py --real   # real matrices (Tables S15, S16)
    python -X utf8 run_baselines.py --sim    # simulation (Section S8.2)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_equal_budget import PARAMS as SIM_PARAMS             # noqa: E402
from ranklib.experiments import (run_baselines_real,           # noqa: E402
                                 run_equal_budget_experiment)

REAL_PARAMS = dict(
    NB_ID="nb15_baselines_real",
    MATRICES=["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2", "llama-v2",
              "Qwen3-v3-bidir"],
    N_PERM=100, PERM_SEED0=1000,      # permutations of nb03
    RATES=[0.01, 0.02, 0.05, 0.10],   # fractions of Table 5
    BUDGET_SEEDS=10,
    N_RUNS=30,                        # runs of nb14
)

if __name__ == "__main__":
    if "--real" in sys.argv:
        run_baselines_real(REAL_PARAMS)
    if "--sim" in sys.argv:
        run_equal_budget_experiment({**SIM_PARAMS,
                                     "NB_ID": "nb15_baselines_sim",
                                     "BASELINES": True})
