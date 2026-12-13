# Scripts and notebooks

Run everything from the package root. Only `tournament.ipynb` (through
`collector.py`) calls a language model; everything else works on stored data.
Each simulation run writes a NEW folder `results/<YYYYMMDD_HHMMSS>_<id>/` and
appends one line to `runs_log.jsonl` in the package root (the records of the
published runs are in `results/runs_log.jsonl`); nothing that already exists is
overwritten. The published runs stay next to your own runs, so the two can be
compared file by file.

Tables and figures are numbered as in the article; "S" marks the supplement.

| File | What it does | Article | Runtime |
|---|---|---|---|
| `tournament.ipynb` + `collector.py` | Collects a complete tournament with an LLM judge (Phase A) and analyses a matrix without the model (Phase B) | Sections 3.2, 3.3, S2 (all eight matrices) | Phase A: hours; Phase B: ~1 min |
| `run_tables.py` | Matrix statistics, the algorithms over 100 input orders, budget curves, the batch test | Tables 1, 2, 4, 5, 9, S2 | ~4 min |
| `nb05_simulation.ipynb` | Controlled simulation, experiment E4 | Tables 3, S3, S4; Figures 1, S4 | ~25 min (full grid) |
| `nb07_thresholds.ipynb` | Judge competence × tie rate sweep; applicability thresholds of the sorts | Figures 2, S2, S3; Tables S5–S7 | ~30 s; the sweep itself ~2.5 h |
| `run_equal_budget.py` | Three ways of spending the budget of a quicksort run: real matrices (`--real`) and simulation (`--fine`) | Tables 6, 7, S9, S11–S14 | ~1 min; `--fine` ~45 min |
| `run_baselines.py` | Davidson model, repeated quicksort + BT, coin flip on ties (`--real`, `--sim`) | Tables S15, S16; Section S8.2 | ~2 min; `--sim` ~40 min |
| `run_topk.py` | Top-k selection at an equal budget | Tables 8, S17, S18 | ~12 min, 14 processes |
| `run_scale.py` | The budget rule and top-k at N up to 10,000 | Table S19 | ~100 min, 14 processes |
| `run_variants.py` | Quicksort without the reversal, min-heap, the PRP heapsort | Table S8 | seconds |
| `run_mechanism.py` | Phase ablation of heapsort | Table S10 | ~2 min |
| `run_validation.py --which …` | Translated corpus, P-DD, the protocol, top-k on P-DD, the Holm correction, cost and accuracy, quicksort and quickselect against the protocol budget, the sorts by set size | Sections 4.2, 4.5, 4.6, S8.4, S8.5, S8.6, S10 | ~6 min for `all` |
| `run_connectivity.py` | Connectivity of a random comparison graph (Erdős–Rényi bound checked by Monte Carlo) | Section 4.4 | seconds |
| `regen_figures.py --paper` | Rebuilds the figures of the article from the saved tables | Figures 1–4, S1–S5 | ~1 min |
| `prepare_pdd.py` | Converts the P-DD release file to the collector's input schema | Sections 4.6, S10 | seconds |

The module docstring of each script lists its options. The long simulations
(`run_topk.py`, `run_scale.py`) set the number of processes in `WORKERS`; the
results do not depend on it.

## Environment

Python 3.12 with the packages in `requirements.txt`; Jupyter for the notebooks.
The runs dated July to October 2026 were made with Python 3.10 and slightly
older versions of the same packages. With other versions small differences in
the last digits are possible.

`run_validation.py --which ext`, `pdd`, `pdd_topk` and `perm_ext` need the human
ratings of P-DD: run `prepare_pdd.py` first.

## tournament.ipynb and collector.py — collecting a tournament

The notebook the authors used to collect the eight matrices, cleaned up; the
logic lives in `collector.py`. All settings are in the first code cell.

- `PRESET` — one of the eight matrices. Each preset fixes:
  - the instruction (`prompts/`);
  - the presentation: both orders, or one call per pair in a random order;
  - the note for top-level comments;
  - the input file and the judge.
- `COLLECT` — run Phase A (model calls) or skip it.
- `ANALYZE` — analyse the matrix just collected (`"collected"`) or the
  published one in `data/matrices/` (`"published"`).
- `N_ROWS` — `None` for all objects, or a small number for a first test.
- `SERVER_URL` / `OLLAMA_URL` — the model servers: llama-server with its
  OpenAI-compatible endpoint for Gemma4:26 and Qwen3-14B, and Ollama for
  llama3.1:8b.

**Phase A** puts every pair to the judge and appends each verdict to
`tournaments/<input>_REF_<backend>_<model>_<instruction>_<order>.cache.jsonl`,
in the format of the published matrices.

- A status file and `tournaments/runs_log.jsonl` make the collection
  resumable: after an interruption, run the cell again.
- Requests use temperature 0, seed 0 and at most 8 answer tokens; requests to
  llama-server ask for at least 16.
- For llama-server the request also disables "thinking" on reasoning chat
  templates.
- Failed calls and answers without a letter count as "equal" and are listed in
  `tournaments/failures.log`.

The Russian original of the corpus is not published, so GA2, GA1, GR1, QA2
and LR2 cannot be collected again. The English presets (GA2_en_ru, GA2_en) and PDD
can, with the same model served locally.

**Phase B** needs no model. It builds the reference rankings of the full
matrix: Copeland, win rate and Bradley–Terry, with standard errors. It replays
heapsort and quicksort (pivot seeds 0, 1, 2) on the matrix, where every
comparison is a lookup. It reports Spearman's ρ to the Copeland reference and
the number of comparisons each method used. It also computes the
non-transitivity rate, both sampled and exact. The report and the reference
ranking are saved to `tournaments/`. The last cell compares a new collection
with the published matrix: agreement of the verdicts, tie rates and ρ between
the two references.

`collector.py` is the part of the authors' collection code (pairwise_core
2.5) needed for complete tournaments. The instructions come from
`prompts/registry.json`, which also sets the language of the note for
top-level comments; only the two backends used for the published matrices are
kept. With a stub judge it sends the same prompts and stores the same records
as the original for the seven configurations of the first matrices; QA2 uses the
configuration of GA2 with another model.

## nb05_simulation.ipynb — controlled simulation (E4)

A synthetic judge ranks 400 objects with hidden N(0, 1) strengths. The judge
is described by its competence β and its tie rate τ, with two tie models
(constant and threshold). The input order of the objects is random, positively
correlated with the truth, or the mirror of the latter. Every realization
generates one full verdict matrix and runs all nine algorithms on it. The
design is described in Section 3.7 of the article.

All parameters are in the first code cell (`PARAMS`):

- `QUICK=True` is a smoke test (one β, five τ levels, three repetitions).
  `QUICK=False` is the full grid of the article, 9 τ × 2 tie models × 3 β ×
  3 input orders × 30 repetitions = 4,860 realizations.
- `MASTER_SEED=20260705` is the seed of the published run. Every realization
  draws its own random generator from the master seed, the index of its
  combination in the grid and the repetition number, so the same grid with the
  same seed reproduces the same numbers.
- `FIELD_STATS_CSV` / `FIELD_BENCH_CSV` point to the published tables of the
  real tournaments (runs nb01 and nb02). Their tie rates and accuracies are
  written to `field_points.csv` for comparison with the simulated curves.

Outputs:

- `simulation_long.csv` — one row per realization × algorithm.
- `simulation_summary.csv` — means and standard deviations per combination.
  Tables 3, S3 and S4 are taken from this file: threshold tie model,
  random input order, β = 4 / 1.5 / 0.5.
- `suitability.csv` — the largest τ at which an algorithm still clears ρ ≥ 0.90
  or 0.95 under the worst input order.
- Figures and `report.txt`.

## nb07_thresholds.ipynb — thresholds in practical units

β is not identifiable on its own, so this notebook expresses the judge's
competence as its error rate ε, the share of decisive verdicts given to the
weaker object. `ranklib.simulation.error_rate` and `beta_for_error` convert
between the two.

**Step 1, the sweep.** The simulation of nb05 on a finer grid: 11 error rates
(2–18 %) × 9 tie rates (0–0.4) × 3 input orders × 30 repetitions, threshold
tie model, seed 20260918. The seed differs from nb05, so the sweep is also an
independent replication of the main run. By default the notebook reads the
published sweep `results/20260918_120914_nb07_competence_sweep`; set
`RUN_SWEEP = True` to recompute it (about 2.5 hours).

**Step 2, the thresholds.** For every algorithm, error rate and input order
the notebook finds the largest tie rate at which the mean Spearman correlation
with the truth still meets the criterion (ρ ≥ 0.95, 0.90, 0.85). The crossing
is interpolated on the Fisher scale, with a bootstrap 95 % confidence interval
over the repetitions (2,000 resamples). It also finds the critical error rate,
at which the criterion fails even without ties.

Outputs:

- `thresholds.csv` — Tables S5–S7.
- `critical_error_rates.csv`.
- `fig_thresholds_<algorithm>` — Figure 2 (quicksort), Figures S2 (merge sort)
  and S3 (heapsort).
- `report.txt`.

## run_connectivity.py — how many random pairs are enough

```bash
python -X utf8 run_connectivity.py
```

With k random pairs out of N objects each object takes part in d = 2k/N
comparisons on average. The comparison graph is connected with probability
about exp(−N·e^(−d)) (Erdős and Rényi, 1959), so a target probability P needs
d = ln N − ln(−ln P) comparisons per object; ln N + 3 gives P ≈ 0.95. The
script checks this by Monte Carlo for N = 399 and N = 200: 1,000 draws per
point, fractions of pairs from 1 % to 10 %, seed 20260926.

Outputs:

- `connectivity.csv` — the formula against the observed share of connected
  graphs, and the expected against the observed number of isolated objects.
- `thresholds.csv` — the required comparisons per object for P = 1/e, 0.95
  and 0.99.
- `report.txt`.

This is the basis of the budget rule of Section 4.4.

## regen_figures.py — figures from the saved tables

```bash
python -X utf8 regen_figures.py --paper  # the figures of the article
python -X utf8 regen_figures.py          # the working versions, one plot per file
python -X utf8 regen_figures.py --list   # only show which run feeds which figure
```

For every figure the script takes the freshest run folder that contains the
required table and rebuilds the figure with `ranklib.figures`. With `--paper`
it writes PDF, PNG and a `.txt` file with the plotted numbers into
`figures/<time>_paper/`:

| Article | File |
|---|---|
| Figure 1 | `fig2` |
| Figure 2 | `fig3` |
| Figure 3 | `fig4` |
| Figure 4 | `fig7` |
| Figure S1 | `fig1` |
| Figures S2, S3 | `figA1`, `figA2` |
| Figure S4 | `fig5` |
| Figure S5 | `fig6` |

## prepare_pdd.py — the external data set

The HolisticEval / P-DD set (Pang et al., 2020) is not redistributed here.
Download `context_data_release.csv` into `data/external/`:

```bash
curl -L --create-dirs -o data/external/context_data_release.csv https://raw.githubusercontent.com/alexzhou907/dialogue_evaluation/master/context_data_release.csv
```

Then run the script:

```bash
python -X utf8 prepare_pdd.py
```

The script compares the SHA256 of your download with the file we used. It then
writes `data/pdd_context_200.csv` in the collector's schema: a header is added,
the columns are renamed, and the mean and SD of the ten ratings are added.
Texts and row order are unchanged, so object k of `data/matrices/PDD.jsonl` is
row k (0-based) of the release file. The script reports whether the result is
identical to the file the PDD matrix was collected on. `--check` only reports.

## ranklib — the library behind the notebooks

| Module | Contents |
|---|---|
| `simulation.py` | The synthetic judge: verdict generation, tie models, input orders, dense aggregators, the grid runner, `error_rate` / `beta_for_error` |
| `thresholds.py` | Threshold estimation on the Fisher scale with bootstrap CIs; critical error rate |
| `aggregators.py` | Copeland, win rate, Bradley–Terry (MM with regularization, standard errors), Rank Centrality |
| `sorts.py` | Bubble, insertion, merge, heapsort, quicksort with a comparator; any input order; comparison counting |
| `metrics.py` | Spearman ρ, top/bottom overlaps, non-transitivity (sampled and exact) |
| `figures.py` | All figure builders and the functions that export the plotted numbers |
| `topk.py` | Quickselect, heapsort stopped after k extractions, the PRP heapsort, the tournament tree |
| `baselines.py` | Davidson model, repeated quicksort, coin flip on ties, heapsort variants |
| `mechanism.py` | Heapsort with ties resolved by an oracle in one phase; blocked extractions |
| `scale.py` | A judge with verdicts on demand for N up to 10,000 |
| `matrix.py`, `budget.py`, `bench.py` | Verdict matrices, budget curves, all nine algorithms on one matrix |
| `published.py`, `validate.py` | Numbers of the first collection reports and the comparison with them |
| `experiments.py` | The runners called by the scripts and the notebooks |
| `runlog.py` | Run folders and `runs_log.jsonl` |

The version of `ranklib` is that of the authors' working copy; each record in
`results/runs_log.jsonl` names the version that computed the run.

## Run folders and the run log

Every run folder contains `config.json` (the parameters exactly as passed),
the output tables (CSV, UTF-8 with BOM), `report.txt`, and the figures for the
runs that draw them. Each run also appends one JSON line to
`runs_log.jsonl`:

- `run_id`, `nb_id`, `status`, `started_at`, `duration_seconds`;
- `ranklib_version`, `git_commit` (the authors' repository), `python`;
- `config`;
- `inputs_sha256_12` — the first 12 hex digits of the SHA256 of every input
  file;
- `artifacts` and key summary numbers.

For the published runs the input hashes can be checked against
`SHA256SUMS.txt`: the matrices in `data/matrices/` are byte-identical to the
inputs the runs read.

## Verification

Reruns from a clean copy of this package reproduce the published tables; what
was compared, and how, is listed in [README.md](README.md#verification). To check
your own rerun, compare the files of the new run folder with those of the
published one. A later version of `run_baselines.py --sim` writes one extra
column (`pilot_tie_hat`); the other columns are the same.
