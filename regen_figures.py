# -*- coding: utf-8 -*-
"""Regenerate all figures from saved result tables — no experiments re-run.

Every figure is fully determined by a CSV already saved in a
results/<time>_<nb_id>/ folder. This script finds the FRESHEST such folder per
figure, reads its table(s) (read-only — the originals in results/ are never
touched), rebuilds the figure via ranklib.figures (the same builders the
notebooks use, so labels never diverge), and writes PNG (300 dpi) + SVG into a
NEW folder figures/<YYYYMMDD_HHMMSS>/. Nothing existing is overwritten.

    python -X utf8 regen_figures.py           # rebuild all figures
    python -X utf8 regen_figures.py --list    # show source folders, do nothing
    python -X utf8 regen_figures.py --paper   # figures of the article -> figures/<time>_paper/

ZERO LLM calls.
"""
import datetime
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ranklib import figures                     # noqa: E402
from ranklib.runlog import save_figure          # noqa: E402

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")

# figure name -> (nb_id, required CSV, builder, data_fn). The builder returns a
# figure; data_fn returns [(section_title, DataFrame)] with the exact numbers
# plotted, written next to the image as <fig>.txt. Extra inputs (topk / field
# points) are resolved once in prepare_inputs() and passed to BOTH.
SPEC = [
    ("fig_methods_vs_tie_rate", "nb02_algorithms_bench", "methods_long.csv",
     figures.fig_methods_vs_tie_rate, figures.data_fig_methods_vs_tie_rate),
    ("fig3_input_order", "nb03_input_order", "input_order_summary.csv",
     figures.fig3_input_order, figures.data_fig3_input_order),
    ("fig1_budget", "nb04_budget_curves", "budget_summary.csv",
     figures.fig1_budget, figures.data_fig1_budget),
    ("fig2_degradation", "nb05_simulation", "simulation_summary.csv",
     figures.fig2_degradation, figures.data_fig2_degradation),
    ("fig2b_input_leak", "nb05_simulation", "simulation_summary.csv",
     figures.fig2b_input_leak, figures.data_fig2b_input_leak),
    ("fig2c_suitability", "nb05_simulation", "simulation_summary.csv",
     figures.fig2c_suitability, figures.data_fig2c_suitability),
]

FLOAT_FMT = "{:.3f}".format


def latest_run_dir(nb_id, required_csv):
    """Freshest results/<time>_<nb_id>/ containing required_csv (run_id starts
    with the timestamp, so lexicographic max == most recent). None if absent."""
    if not os.path.isdir(RESULTS):
        return None
    cands = []
    for name in os.listdir(RESULTS):
        d = os.path.join(RESULTS, name)
        if (os.path.isdir(d) and name.endswith("_" + nb_id)
                and os.path.exists(os.path.join(d, required_csv))):
            cands.append(name)
    if not cands:
        return None
    return os.path.join(RESULTS, sorted(cands)[-1])


def _read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def prepare_inputs(fig_name, csv_name, src_dir):
    """Load the source table and resolve the figure's extra kwargs (shared by
    the builder and the data dumper). Returns (df, kwargs)."""
    df = _read_csv(os.path.join(src_dir, csv_name))
    kwargs = {}
    if fig_name == "fig1_budget":
        topk = 50
        cfg = os.path.join(src_dir, "config.json")
        if os.path.exists(cfg):
            with open(cfg, encoding="utf-8") as f:
                topk = json.load(f).get("TOPK", 50) or 50
        kwargs["topk"] = topk
    elif fig_name == "fig2_degradation":
        fp = os.path.join(src_dir, "field_points.csv")
        kwargs["field_df"] = _read_csv(fp) if os.path.exists(fp) else None
    return df, kwargs


def write_data_txt(path, fig_name, src_dir, csv_name, sections):
    """Write the plotted numbers as a readable text file (one section per
    table). `sections` = [(title, DataFrame)]. The row index is printed only
    for pivots (a real index); plain frames keep their default RangeIndex
    hidden."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Data behind {fig_name}\n")
        f.write(f"source: results/{os.path.basename(src_dir)}/{csv_name}\n")
        f.write(f"generated: "
                f"{datetime.datetime.now().isoformat(timespec='seconds')}\n")
        for title, table in sections:
            f.write(f"\n=== {title} ===\n")
            f.write(table.to_string(
                index=not isinstance(table.index, pd.RangeIndex),
                float_format=FLOAT_FMT))
            f.write("\n")


def _sections(data):
    """data_* helpers return [(title, df)] or {suffix: [(title, df)]}."""
    if isinstance(data, dict):
        return [s for part in data.values() for s in (part or [])]
    return data or []


def build_paper():
    """The figures of the article (figures.fig_paper_* builders) as PDF + PNG,
    plus a <name>.txt with the plotted numbers, in a NEW folder
    figures/<time>_paper/. fig2 = Fig. 1, fig3 = Fig. 2, fig4 = Fig. 3,
    fig1 = Fig. S1, figA1 and figA2 = Figs. S2 and S3, fig5 = Fig. S4,
    fig6 = Fig. S5, fig7 = Fig. 4."""
    src = {
        "nb02": latest_run_dir("nb02_algorithms_bench", "methods_long.csv"),
        "nb03": latest_run_dir("nb03_input_order", "input_order_summary.csv"),
        "nb04": latest_run_dir("nb04_budget_curves", "budget_summary.csv"),
        "nb05": latest_run_dir("nb05_simulation", "simulation_summary.csv"),
        "nb07": latest_run_dir("nb07_thresholds", "thresholds.csv"),
        "nb18": latest_run_dir("nb18_equal_budget_fine",
                               "equal_budget_summary.csv"),
    }
    for k, v in src.items():
        print(f"{k:<6}{os.path.basename(v) if v else 'MISSING'}")
    if not all(src.values()):
        print("missing sources — nothing built")
        return
    long_df = _read_csv(os.path.join(src["nb02"], "methods_long.csv"))
    perm = _read_csv(os.path.join(src["nb03"], "input_order_summary.csv"))
    perm_sorts = perm[perm.kind == "sort"]
    budget = _read_csv(os.path.join(src["nb04"], "budget_summary.csv"))
    sim = _read_csv(os.path.join(src["nb05"], "simulation_summary.csv"))
    th = _read_csv(os.path.join(src["nb07"], "thresholds.csv"))
    zdf = _read_csv(os.path.join(src["nb07"], "critical_error_rates.csv"))
    equal = _read_csv(os.path.join(src["nb18"], "equal_budget_summary.csv"))
    topk = 50
    cfg = os.path.join(src["nb04"], "config.json")
    if os.path.exists(cfg):
        with open(cfg, encoding="utf-8") as f:
            topk = json.load(f).get("TOPK", 50) or 50
    algos = ("quicksort", "merge", "heapsort")
    xlim, ylim = figures.threshold_axis_limits(th, zdf, algos)

    def thr(algo):
        return (lambda: figures.fig_paper_thresholds(
                    th, zdf, algorithm=algo, xlim=xlim, ylim=ylim),
                figures.data_threshold_curves(th, zdf, algorithm=algo),
                f"results/{os.path.basename(src['nb07'])}/thresholds.csv "
                f"+ critical_error_rates.csv")

    def where(key, csv):
        return f"results/{os.path.basename(src[key])}/{csv}"

    items = [
        ("fig2", lambda: figures.fig_paper_degradation(sim),
         figures.data_fig2_degradation(sim),
         where("nb05", "simulation_summary.csv")),
        ("fig3",) + thr("quicksort"),
        ("fig4", lambda: figures.fig_paper_input_order(perm_sorts),
         figures.data_fig3_input_order(perm),
         where("nb03", "input_order_summary.csv")),
        ("fig1", lambda: figures.fig_paper_methods_vs_tie_rate(perm_sorts,
                                                               long_df),
         figures.data_fig_methods_vs_tie_rate(long_df)
         + figures.data_fig3_input_order(perm),
         where("nb02", "methods_long.csv") + " + "
         + where("nb03", "input_order_summary.csv")),
        ("figA1",) + thr("merge"),
        ("figA2",) + thr("heapsort"),
        ("fig5", lambda: figures.fig_paper_input_leak(sim),
         figures.data_fig2b_input_leak(sim),
         where("nb05", "simulation_summary.csv")),
        ("fig6", lambda: figures.fig_paper_budget(budget, topk=topk),
         figures.data_fig1_budget(budget, topk=topk),
         where("nb04", "budget_summary.csv")),
        ("fig7", lambda: figures.fig_paper_quicksort_budget(equal),
         figures.data_quicksort_budget(equal),
         where("nb18", "equal_budget_summary.csv")),
    ]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(FIGURES, f"{stamp}_paper")
    os.makedirs(out_dir)
    plt = figures.get_pyplot()
    manifest = []
    for name, build, data, source in items:
        with figures.paper_rc():
            fig = build()
            if fig is None:
                print(f"  skip {name}: builder returned None")
                continue
            fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
            fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300)
            plt.close(fig)
        with open(os.path.join(out_dir, f"{name}.txt"), "w",
                  encoding="utf-8") as f:
            f.write(f"Data behind paper figure {name}\nsource: {source}\n")
            for title, table in _sections(data):
                f.write(f"\n=== {title} ===\n")
                f.write(table.to_string(
                    index=not isinstance(table.index, pd.RangeIndex),
                    float_format=FLOAT_FMT))
                f.write("\n")
        manifest.append(f"{name}\t.pdf/.png/.txt\t<- {source}")
        print(f"  ok   {name}.pdf/.png/.txt")
    with open(os.path.join(out_dir, "manifest.txt"), "w", encoding="utf-8") as f:
        f.write("Figures of the article\n")
        f.write(f"generated: {datetime.datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write("\n".join(manifest) + "\n")
    print(f"\n{len(manifest)} paper figures -> {out_dir}")


def main():
    if "--paper" in sys.argv:
        build_paper()
        return
    list_only = "--list" in sys.argv
    plan = []
    for fig_name, nb_id, csv_name, builder, data_fn in SPEC:
        src = latest_run_dir(nb_id, csv_name)
        plan.append((fig_name, nb_id, csv_name, builder, data_fn, src))

    print(f"{'figure':<24}{'source run folder':<40}")
    print("-" * 64)
    for fig_name, nb_id, csv_name, _b, _d, src in plan:
        print(f"{fig_name:<24}"
              + (os.path.basename(src) if src else f"MISSING ({nb_id}/{csv_name})"))
    if list_only:
        return

    out_dir = os.path.join(
        FIGURES, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    plt = figures.get_pyplot()
    manifest = []
    n_ok = 0
    for fig_name, nb_id, csv_name, builder, data_fn, src in plan:
        if src is None:
            manifest.append(f"{fig_name}\tSKIPPED (no source: {nb_id}/{csv_name})")
            print(f"  skip {fig_name}: source not found")
            continue
        df, kwargs = prepare_inputs(fig_name, csv_name, src)
        built = builder(df, **kwargs)
        if built is None:
            manifest.append(f"{fig_name}\tSKIPPED (builder opted out) "
                            f"<- {os.path.basename(src)}/{csv_name}")
            print(f"  skip {fig_name}: builder returned None "
                  f"(e.g. no '+corr.' input order)")
            continue
        data = data_fn(df, **kwargs)
        # A builder returns one Figure, or {suffix: Figure} when it splits into
        # several standalone figures (fig2_degradation: one per beta).
        items = built.items() if isinstance(built, dict) else [(None, built)]
        for suffix, fig in items:
            name = f"{fig_name}_{suffix}" if suffix else fig_name
            save_figure(fig, out_dir, name)
            plt.close(fig)
            sections = data.get(suffix) if isinstance(data, dict) else data
            write_data_txt(os.path.join(out_dir, f"{name}.txt"),
                           name, src, csv_name, sections or [])
            manifest.append(f"{name}\t.png/.svg/.txt\t<- "
                            f"{os.path.basename(src)}/{csv_name}")
            print(f"  ok   {name}.png/.svg/.txt  <- {os.path.basename(src)}")
            n_ok += 1

    with open(os.path.join(out_dir, "manifest.txt"), "w", encoding="utf-8") as f:
        f.write("Regenerated figures + their source-data tables (<fig>.txt)\n")
        f.write(f"generated: {datetime.datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write("\n".join(manifest) + "\n")
    print(f"\n{n_ok} figures (+ .txt data) -> {out_dir}")


if __name__ == "__main__":
    main()
