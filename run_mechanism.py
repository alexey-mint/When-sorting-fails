# -*- coding: utf-8 -*-
"""Why heapsort becomes negatively correlated with the reference (Table S10).

Phase ablation: ties are resolved by an oracle (the true order in the
simulation, the Copeland reference on the real matrices) in the build phase
only, in the extraction phase only, in both or in neither. Also the share of
extractions in which the leaf put at the root stays there, for our heapsort and
for that of PRP. ZERO LLM calls.

    python -X utf8 run_mechanism.py           # simulation + real matrices
    python -X utf8 run_mechanism.py --quick   # smoke test
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ranklib.experiments import run_heap_mechanism   # noqa: E402

PARAMS = dict(
    NB_ID="nb19_heap_mechanism",
    MATRICES=["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2", "llama-v2",
              "Qwen3-v3-bidir"],
    TAUS=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    BETAS=[4.0, 1.5, 0.5],                 # anchors of the article
    TIE_MODELS=["threshold", "const"],
    REPS=30,
    N=400,
    MASTER_SEED=20261208,
    REAL=True,
    N_PERM=100,                            # permutations of nb03
    PERM_SEED0=1000,
)

if __name__ == "__main__":
    if "--quick" in sys.argv:
        PARAMS.update(NB_ID="nb19_heap_mechanism_quick", TAUS=[0.0, 0.4, 1.0],
                      BETAS=[4.0], TIE_MODELS=["const"], REPS=3, REAL=False)
    run_heap_mechanism(PARAMS)
