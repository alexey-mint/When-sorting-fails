# -*- coding: utf-8 -*-
"""ranklib: the code behind the article "When Sorting Fails: Ranking from
LLM Pairwise Comparisons Under High Tie Rates".

Replays ranking algorithms on the published verdict matrices
(matrix, aggregators, sorts, topk, baselines, budget, bench), runs the
controlled simulation (simulation, mechanism, scale, thresholds) and holds the
experiment runners (experiments), the figure builders (figures) and the run
log (runlog). ZERO LLM calls anywhere in this package.

The version is that of the authors' working copy; every run record in
results/runs_log.jsonl carries the version it was computed with.
"""

__version__ = "1.10.0"

from .matrix import Matrix, matrix_stats          # noqa: F401
from .aggregators import (                        # noqa: F401
    copeland_ranking, winrate_ranking, bradley_terry_strengths,
    bt_ranking, bt_strengths_se, rank_centrality,
)
from .sorts import SORTS, run_sort                # noqa: F401
from .metrics import (                            # noqa: F401
    spearman, ranks_from_order, topbot_overlap,
    nontransitivity_sampled, nontransitivity_exact,
)
