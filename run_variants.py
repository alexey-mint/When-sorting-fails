# -*- coding: utf-8 -*-
"""Dependence on the implementation (Table S8): quicksort without the final
reversal, heapsort with a min-heap, the heapsort of the PRP implementation
(llm-rankers) with its tie rule and top-k extraction. ZERO LLM calls.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ranklib.experiments import run_implementation_variants   # noqa: E402

PARAMS = dict(NB_ID="nb16_implementation_variants", N_PERM=100,
              PERM_SEED0=1000, TOPK_LIST=[10, 50],
              MATRICES=["Gemma4-v3-bidir", "Gemma4-v3-uni", "Gemma4-v2", "llama-v2",
              "Qwen3-v3-bidir"])

if __name__ == "__main__":
    run_implementation_variants(PARAMS)
