# When Sorting Fails: data and code

Data and code for the article **"When Sorting Fails: Ranking from LLM Pairwise
Comparisons Under High Tie Rates"** (manuscript in preparation).

The article studies what happens when a ranking is extracted from the pairwise
verdicts of a large language model (LLM) that often answers "equal" or
contradicts itself. It compares nine algorithms: four aggregators (Copeland,
win rate, Bradley–Terry, Rank Centrality) and five comparison sorts (quicksort,
merge sort, heapsort, insertion sort, bubble sort), on complete tournaments
collected with three judges and in a controlled simulation with a synthetic
judge. This package contains:

- the verdict matrices of all eight complete tournaments and the verdicts of
  the batched-submission test;
- the English translation of the comment corpus;
- the judge instructions and the code that collected the tournaments;
- the code of every experiment of the article;
- the result tables behind every table and figure of the article.

## Contents

| Path | What it is |
|---|---|
| `data/corpus_400-2_en.csv` | English translation of the corpus: 399 "parent – reply" pairs of YouTube comments |
| `data/README.txt` | Description of the corpus, the same as in its Zenodo record |
| `data/matrices/` | The eight verdict matrices (`GA2.jsonl` … `PDD.jsonl`) and their metadata `matrices.json` |
| `data/batch_test/` | The batched-submission test (experiment E5): the list of 1,500 pairs and the verdicts of both regimes |
| `data/MANIFEST.json`, `data/collection_log.jsonl` | Which file holds which matrix, for the code; the log records of the eight collections |
| `prompts/` | The judge instructions, verbatim, with `registry.json` and a description |
| `collector.py`, `tournament.ipynb` | Collection of a complete tournament with an LLM judge and its offline analysis |
| `ranklib/` | The library: algorithms, metrics, simulation, experiment runners, figure builders; no model calls |
| `run_tables.py` | The tables that come directly from the matrices (Tables 1, 2, 4, 5, 9) |
| `run_equal_budget.py`, `run_baselines.py`, `run_topk.py`, `run_scale.py`, `run_variants.py`, `run_mechanism.py` | Equal-budget comparisons, further baselines, top-k selection, large sets, heapsort variants and the phase ablation |
| `run_validation.py` | The translated corpus, P-DD, the protocol, the Holm correction, cost and accuracy |
| `nb05_simulation.ipynb`, `nb07_thresholds.ipynb` | Controlled simulation (experiment E4) and applicability thresholds |
| `run_connectivity.py` | Connectivity of a random comparison graph |
| `prepare_pdd.py` | Converts the external HolisticEval / P-DD set to the collector's schema |
| `regen_figures.py`, `figures/` | The figures of the article, rebuilt from the tables in `results/` |
| `results/` | The runs behind the tables and figures of the article, with `runs_log.jsonl` |
| `SCRIPTS.md` | What every script and notebook does and how to run it |
| `LICENSE`, `LICENSE-DATA` | MIT for the code, CC BY-NC 4.0 for the data |
| `SHA256SUMS.txt` | Checksums of all files |

## Quick start

```bash
pip install -r requirements.txt
python -X utf8 regen_figures.py --paper  # the figures of the article from results/
python -X utf8 run_connectivity.py       # a few seconds
jupyter notebook nb05_simulation.ipynb   # QUICK=True: a smoke run in a minute or two
```

`tournament.ipynb` with `COLLECT = False` and `ANALYZE = "published"` analyses
any published matrix without a model: reference rankings plus replays of
heapsort and quicksort. Details are in [SCRIPTS.md](SCRIPTS.md).

## The corpus

The corpus is also published on Zenodo as a standalone data set,
https://doi.org/10.5281/zenodo.23014057; `data/corpus_400-2_en.csv` is the
same file. Please cite the Zenodo record when you use the corpus.

Comments under one YouTube video; the enriched subsample (internal label
`400-2`) of Section 3.1 of the article. In line with the YouTube data policy
the original comments are not published. The file holds their English
translation, made by the GPT6-Astra model. The model was instructed to render
the meaning rather than the letter, including the deliberate spelling
distortions, character substitutions and allusions with which the authors
evade moderation.

| Column | Content |
|---|---|
| `id` | Object number, 0–398; equal to the object index in the verdict matrices |
| `parent_text_clean` | The parent: the description of the video for a top-level comment, otherwise the comment the reply answers |
| `textOriginal_clean` | The reply |
| `_parent_method` | How the parent was determined (see below) |

The values of `_parent_method`:

- `top_level` (112 rows) — a top-level comment; its parent is the video
  description.
- `second_level` (77) — a reply that does not start with an @-mention; its
  parent is the root comment of the thread.
- `mention_backtrack` (210) — a reply that starts with an @-mention; its parent
  is the comment of the mentioned user, found by walking back through the
  thread. If that user is not in the thread, the root comment of the thread is
  used instead.

The rows are in the order of the original subsample. This order is not random
with respect to the judging criterion: extreme cases were added by hand
(Section 3.1). That matters for the input-order experiments.

The published file is anonymized. In the authors' working data, user names
were replaced by pseudonyms such as user1 and user2. The pseudonyms were used
to link replies to their parent comments; the file contains neither the names
nor the pseudonyms. Also removed are comment identifiers, avatar and channel
links, likes, dates and the Russian originals. The texts contain no @-mentions
or links.

## The verdict matrices

One JSON line per pair of objects, all n(n−1)/2 pairs (79,401 for the corpus,
19,900 for P-DD):

```json
{"key": "0_3", "winner": 3, "raw_ab": "A", "raw_ba": "B", "confidence": "strong", "ts": 1781375368.1498132}
```

- `key` — `"i_j"` with i < j, the object ids.
- `winner` — the id of the winner, or `null` for a tie. A tie is a mutual
  "equal" or a contradiction between the two presentation orders; the share of
  `null` is the tie rate of the article.
- `raw_ab` — the judge's letter when object j was shown first (as pair A).
- `raw_ba` — the letter when object i was shown first. The letters refer to
  positions in the prompt, not to objects.
- `confidence`, for the matrices with both orders:
  - `strong` — the two orders agree;
  - `weak` — one order is decisive and the other says "equal";
  - `disagreement` — the orders contradict each other, which counts as a tie.
- `confidence`, for the matrices with one call per pair: `single`. There the
  presentation order was drawn at random and not stored (`raw_ba` = `null`).
  For decisive verdicts it follows from `winner` and `raw_ab`; for ties it is
  unknown.
- `ts` — time of the call (Unix seconds).

Keep the files as they are: the budget curves of the article sample pairs
from the key order of the file.

| Matrix | Judge | Instruction | Presentation | Objects | Model calls | Tie rate |
|---|---|---|---|---|---|---|
| GA2 | Gemma4:26 | authenticity (ru) | both orders | corpus (Russian) | 158,802 | 18.35 % |
| GA1 | Gemma4:26 | authenticity (ru) | one call, random order | corpus (Russian) | 79,401 | 21.09 % |
| GR1 | Gemma4:26 | relevance (ru) | one call, random order | corpus (Russian) | 79,401 | 31.12 % |
| QA2 | Qwen3-14B | authenticity (ru) | both orders | corpus (Russian) | 158,802 | 38.70 % |
| LR2 | llama3.1:8b | relevance (ru) | both orders | corpus (Russian) | 158,802 | 56.27 % |
| GA2_en_ru | Gemma4:26 | authenticity (ru) | both orders | corpus (English) | 158,802 | 16.85 % |
| GA2_en | Gemma4:26 | authenticity (en) | both orders | corpus (English) | 158,802 | 16.30 % |
| PDD | Gemma4:26 | coherence (en) | both orders | P-DD | 39,800 | 28.57 % |

- Gemma4:26 is gemma-4-26B-A4B-it-GGUF:IQ4_XS and Qwen3-14B its GGUF file
  Q6_K, both served by llama.cpp's llama-server; llama3.1:8b is
  llama3.1:8b-instruct-q4_K_M in Ollama.
- All runs used temperature 0 and one pair per call.
- The note for top-level comments was on for the seven corpus matrices and off
  for P-DD.
- The ids of all seven corpus matrices refer to the rows of
  `corpus_400-2_en.csv`; the translation keeps the row order of the Russian
  original.

`matrices.json` records all of this per matrix, together with the collection
period, the counts and the SHA256 of each file.

## The external data set (P-DD)

The HolisticEval / P-DD set (Pang et al., 2020) is not redistributed. Download
its release file and run `prepare_pdd.py` to rebuild
`data/pdd_context_200.csv`, the input of the PDD matrix; object k of
`PDD.jsonl` is row k of the release file. See [SCRIPTS.md](SCRIPTS.md).

## Results and the article

Each folder `results/<time>_<id>/` holds the parameters (`config.json`), the
tables (CSV), and a log (`report.txt`) of one run. `results/runs_log.jsonl` has
one record per run: code version, parameters, and the SHA256 prefixes of the
inputs.

"S" marks the supplement.

| Article | Run folder | Main files | Script |
|---|---|---|---|
| Table 1 | `20261207_154423_nb01_matrix_stats` | `table1_view.csv`, `matrix_stats.csv` | `run_tables.py stats` |
| Tables 2, 4, S2; Figures 3, S1 | `20261207_173411_nb03_input_order` | `input_order_summary.csv`, `input_order_long.csv` | `run_tables.py order` |
| Tables 3, S3, S4; Figures 1, S4 | `20260705_223837_nb05_simulation` | `simulation_summary.csv`, `simulation_long.csv` | `nb05_simulation.ipynb` |
| Table 5; Figure S5 | `20261207_181852_nb04_budget_curves` | `budget_summary.csv`, `budget_long.csv` | `run_tables.py budget` |
| Table 6 | `20261207_174959_nb14_equal_budget_real_qa2` | `equal_budget_real_summary.csv`, `equal_budget_real_paired.csv` | `run_equal_budget.py --real` |
| Figure 4; Tables 7, S9, S11–S14 | `20261206_115840_nb18_equal_budget_fine` | `equal_budget_long.csv` and the summaries | `run_equal_budget.py --fine` |
| Tables 8, S17, S18 | `20261207_190825_nb22_topk` | `topk_real_summary.csv`, `topk_sim_summary.csv` | `run_topk.py` |
| Table 9 | `20260706_232020_nb06_batch_test` | `shares.csv`, `summary.json`, `report.txt` | `run_tables.py batch` |
| Figures 2, S2, S3; Tables S5–S7 | `20260918_210724_nb07_thresholds`, from the sweep `20260918_120914_nb07_competence_sweep` | `thresholds.csv`, `critical_error_rates.csv` | `nb07_thresholds.ipynb` |
| Table S8 | `20261207_175225_nb16_implementation_variants_qa2` | `variants_summary.csv` | `run_variants.py` |
| Table S10 | `20261207_173415_nb19_heap_mechanism_qa2` | `heap_mechanism_sim_summary.csv`, `heap_mechanism_real_summary.csv` | `run_mechanism.py` |
| Tables S15, S16; Section S8.2 | `20261207_175043_nb15_baselines_real_qa2`, `20261205_220620_nb15_baselines_sim` | `baselines_*_summary.csv` | `run_baselines.py` |
| Table S19 | `20261207_192038_nb23_scale` | `scale_summary.csv` | `run_scale.py` |
| Section S8.4: quicksort against the protocol budget | `20261213_161213_nb31_quicksort_planned_budget` | `quicksort_planned_budget.csv` | `run_validation.py --which planned` |
| Sections 4.5, S8.4: quickselect against the protocol budget | `20261213_172358_nb32_quickselect_planned_budget` | `quickselect_planned_budget.csv` | `run_validation.py --which planned_topk` |
| Sections 4.2, S8.4: sorting algorithms at N = 200 to 2,000 | `20261213_172359_nb33_sorts_by_set_size` | `sorts_by_set_size_summary.csv` | `run_validation.py --which set_size` |
| Table S21 | `20261208_093304_nb26_multiple_comparisons` | the counts per family | `run_validation.py --which holm` |
| Table S22 | `20261208_101153_nb27_cost_accuracy` | `cost_accuracy_summary.csv` | `run_validation.py --which cost` |
| Table S23; Section S10.1 | `20261207_175106_nb17_protocol_pdd`, `20261207_175113_nb20_protocol_qa2` | `protocol_*_summary.csv` | `run_validation.py --which pdd`, `qa2` |
| Table S24 | `20261208_000107_nb24_topk_pdd` | `topk_pdd_summary.csv` | `run_validation.py --which pdd_topk` |
| Sections 4.6, S10: translated corpus, P-DD | `20260925_214500_nb08_english_corpus`, `20261002_125400_nb10_external_corpus`, `20261213_111629_nb28_permuted_external` | `descriptors.csv`, `budget.csv`, `permuted_external_summary.csv` | `run_validation.py --which eng`, `ext`, `perm_ext` |
| Section 3.2: trajectory tie rate | `20261207_182201_nb12_trajectory_ties` | the tables of the run | `run_validation.py --which traj` |
| Sections 4.3, S7.3: ties by distance | `20261207_175134_nb21_tie_profile` | the tables of the run | `run_validation.py --which ties` |
| Section 4.4: connectivity | `20260926_134640_nb11_connectivity` | `connectivity.csv`, `thresholds.csv` | `run_connectivity.py` |
| Section S8.3: input order of top-k | `20261208_000118_nb25_topk_input_order` | the tables of the run | `run_validation.py --which topk_input` |

Four runs are not quoted in the article: `20261207_154501_nb02_algorithms_bench`
(one run per matrix on the file order), `20261213_115127_nb29_rerun_agreement`
(agreement between repeated runs of a sort), and `20260705_222729_nb01_matrix_stats`
with `20260705_222911_nb02_algorithms_bench`, earlier runs over four matrices
that nb05 reads.

Notes on the result tables:

- They use the labels of the authors' stand in the `matrix` column: `llama-v2`
  = LR2, `Gemma4-v2` = GR1, `Gemma4-v3-uni` = GA1, `Gemma4-v3-bidir` = GA2,
  `Qwen3-v3-bidir` = QA2.
- The logs of the stand were written in Russian. Their labels and headings
  were translated into English for this package; the numbers are unchanged.
- The authenticity instruction is called `auth_v3` throughout the package; the
  authors' original logs name it `relevance_v3` (see `prompts/README.md`).
- The Russian original of the corpus, which is not published, appears as
  `corpus_400-2_ru.csv` in `timing.csv` and `collection_log.jsonl`.

## What is not included

- The Russian original of the corpus.
- The P-DD set (see above).

Everything else behind the article is in this package: all experiments except
the collection of verdicts run without a language model.

## Verification

Reruns from a clean copy of this package were compared with the published files:

- **Runs on the verdict matrices** (`run_tables.py`, `run_equal_budget.py
  --real`, `run_baselines.py --real`, `run_variants.py`, `run_mechanism.py`,
  `run_validation.py --which all`, `run_connectivity.py`): every table and every
  `report.txt` is identical byte for byte.
- **Long simulations** (`nb05`, `run_equal_budget.py --fine`,
  `run_baselines.py --sim`, `run_topk.py`, `run_scale.py`): the first
  realization of every grid point was recomputed, and its rows are identical to
  the published ones (the timing column of `run_scale.py` aside). The full grid of `nb05` had been reproduced byte for byte
  in September 2026.
- **Thresholds (nb07)**, computed from the published sweep: identical up to
  rounding in the 16th digit.
- **Figures.** `regen_figures.py --paper` reproduces the figure files of the
  article.
- **P-DD.** `prepare_pdd.py` reproduces the file the PDD matrix was collected
  on.
- **Collector.** With a stub judge, `collector.py` sends the same prompts and
  stores the same records as the original collection code for the seven
  configurations of the first matrices. QA2 uses the configuration of GA2 with
  another model.

`config.json` can differ in the name of the run, and that of `--which holm` in
the paths of its inputs. The environment was Python 3.12 with numpy 2.5.1,
pandas 2.3.3 and matplotlib 3.11.1, on Windows.

## License

- The code (`*.py`, `*.ipynb`, `ranklib/`) is under the MIT License, see
  [LICENSE](LICENSE).
- The data (`data/`, `prompts/`, `results/`, `figures/`) is under CC BY-NC 4.0,
  see [LICENSE-DATA](LICENSE-DATA).
- The corpus consists of translations of publicly posted comments; the rights
  to the original comments remain with their authors. Please do not attempt to
  identify them.

## Citation

The article: manuscript in preparation. The reference will be added after
publication.

The corpus: Mints, O. (2026). YouTube comment dialogues: 399 parent comment –
reply pairs from a socio-political discussion, translated into English
(Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.23014057
