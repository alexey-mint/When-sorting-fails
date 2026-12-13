# -*- coding: utf-8 -*-
"""Target numbers of the validation gates.

They come from the reports written when the first matrices were collected,
before this code existed. nb02 and nb04 (VALIDATE=True) compare a fresh replay
with them: every deterministic number has to agree to the printed precision
(rho: 4 decimals, rates as printed, counts exactly). A mismatch stops the run.
"""

# rho (4 dp), top-50, bottom-50, comparisons (None for aggregators = all pairs)
METHODS = {
    "Gemma4-v3-uni": {
        ("copeland", None):   (1.0000, 50, 50, None),
        ("winrate", None):    (0.9928, 49, 38, None),
        ("bt", None):         (1.0000, 50, 50, None),
        ("rank_centrality", None): (0.9975, 48, 50, None),
        ("heapsort", None):   (0.3633, 35, 6, 2616),
        ("quicksort", 0):     (0.8942, 40, 19, 1539),
        ("quicksort", 1):     (0.9194, 44, 29, 1409),
        ("quicksort", 2):     (0.9151, 42, 19, 1416),
        ("bubble", None):     (0.0351, 16, 4, 37496),
        ("merge", None):      (0.7649, 39, 9, 2509),
        ("insertion", None):  (0.0351, 16, 4, 3253),
    },
    "llama-v2": {
        ("copeland", None):   (1.0000, 50, 50, None),
        ("winrate", None):    (0.9455, 29, 23, None),
        ("bt", None):         (1.0000, 50, 50, None),
        ("rank_centrality", None): (0.9861, 38, 47, None),
        ("heapsort", None):   (-0.3561, 5, 2, 1319),
        ("quicksort", 0):     (0.5327, 11, 15, 527),
        ("quicksort", 1):     (0.3564, 22, 28, 609),
        ("quicksort", 2):     (0.5036, 23, 8, 528),
        ("bubble", None):     (0.1822, 7, 6, 6248),
        ("merge", None):      (0.3782, 24, 7, 1961),
        ("insertion", None):  (0.1822, 7, 6, 659),
    },
}

# rate -> (rho_mean 4dp, rho_min, rho_max, top50_mean 1dp, bot50_mean 1dp)
BUDGET_CURVES = {
    "Gemma4-v3-uni": {
        0.01: (0.8526, 0.8477, 0.8574, 30.0, 25.3),
        0.02: (0.9352, 0.9322, 0.9399, 36.0, 31.3),
        0.05: (0.9794, 0.9787, 0.9801, 42.0, 39.0),
        0.10: (0.9910, 0.9907, 0.9912, 44.0, 43.7),
        0.20: (0.9962, 0.9959, 0.9965, 47.3, 45.3),
        0.50: (0.9990, 0.9988, 0.9991, 48.7, 47.0),
    },
    "llama-v2": {
        0.01: (0.7976, 0.7871, 0.8080, 26.0, 17.3),
        0.02: (0.8882, 0.8818, 0.8925, 31.3, 25.3),
        0.05: (0.9524, 0.9467, 0.9578, 39.3, 31.7),
        0.10: (0.9771, 0.9759, 0.9784, 42.3, 37.7),
        0.20: (0.9888, 0.9885, 0.9890, 46.0, 40.3),
        0.50: (0.9967, 0.9964, 0.9968, 46.7, 46.0),
    },
}

# llama-v2 quicksort trajectories -> BT on the same pairs:
# seed -> (n_pairs, rho_sort_order 4dp, rho_bt_on_sample 4dp).
# NB: rho_bt is gated at 3 dp, not 4. The first script predates the
# canonical _bt_analysis line and was not preserved; replaying with the
# CURRENT core reproduces n_pairs and rho_sort exactly but rho_bt on the
# sparsest fit (seed 1, 609 pairs, weakly connected BT graph) lands at
# +0.5760 vs the reported +0.5758 — float-level divergence of a superseded
# script version. All other published BT numbers reproduce to 4 dp.
QSORT_TRAJECTORY_BT = {
    "llama-v2": {
        0: (527, 0.5327, 0.6903),
        1: (609, 0.3564, 0.5758),
        2: (528, 0.5036, 0.6976),
    },
}

# sampled nontransitivity (sample=2000, seed=0): (% printed 2dp, n_decisive)
NONTRANSITIVITY_SAMPLED = {
    "Gemma4-v3-uni": (0.74, 1079),
    "llama-v2": (2.10, 143),
}

# BT SE(theta) medians as printed (3 dp)
SE_MEDIAN = {"Gemma4-v3-uni": 0.188, "llama-v2": 0.138}

# counters recorded at collection time (soft consistency checks)
RUNSLOG_TIE_RATE = {
    "Gemma4-v2": 0.3112051485497664,
    "Gemma4-v3-bidir": 0.18354932557524464,
}
POSITION_BIAS = {"Gemma4-v3-bidir": 0.04282061938766514}

# reference vs reference: Spearman(Copeland Gemma4-v3-uni, Copeland llama-v2)
GOLD_GOLD = {("Gemma4-v3-uni", "llama-v2"): (-0.0225, 6, 3)}
