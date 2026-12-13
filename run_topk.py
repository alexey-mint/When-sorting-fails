# -*- coding: utf-8 -*-
"""Top-k selection at an equal budget (Tables 8, S17, S18).

Quickselect, our heapsort stopped after k extractions, the PRP heapsort and a
tournament tree against BT on as many random pairs, precision@k at k = 10 and
50. Real matrices: 100 input orders, the Copeland ranking of the full matrix as
the reference. Simulation: threshold tie model, random input order, 30
realizations per point. ZERO LLM calls.

    python -X utf8 run_topk.py            # real matrices + simulation
    python -X utf8 run_topk.py --quick    # smoke test
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ranklib.experiments import run_topk_experiment   # noqa: E402

PARAMS = dict(
    NB_ID="nb22_topk",
    MATRICES=["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2", "llama-v2",
              "Qwen3-v3-bidir"],
    KS=[10, 50],
    N_PERM=100, PERM_SEED0=1000, RAND_SEED0=100,     # permutations of nb03
    TAUS=[0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8],   # grid of nb18
    BETAS=[4.0, 1.5, 0.5],                            # ε = 9.4 / 21.3 / 36.9 %
    ERROR_LEVELS=[1, 2, 3, 4, 6, 13],
    REPS=30,
    N=400,
    MASTER_SEED=20261209,
    WORKERS=14,
)

if __name__ == "__main__":
    if "--quick" in sys.argv:
        PARAMS.update(NB_ID="nb22_topk_quick", N_PERM=3, TAUS=[0.0, 0.4],
                      BETAS=[4.0], ERROR_LEVELS=[], REPS=2, WORKERS=2,
                      MATRICES=["Gemma4-v3-uni"])
    run_topk_experiment(PARAMS)
