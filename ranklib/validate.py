# -*- coding: utf-8 -*-
"""Comparison of freshly computed tables with the numbers in
ranklib.published (nb02 and nb04 run with VALIDATE=True and stop on a
mismatch).

Every check returns (name, ok, detail); assert_all raises on any failure.
"""
from . import published


def approx_printed(x, target, nd):
    """x matches the target as printed with nd decimals."""
    return abs(round(x, nd) - target) < 10 ** (-nd) / 100


def validate_methods(df, label):
    """df = bench.methods_table output for the matrix `label`."""
    checks = []
    for (method, seed), (rho, top, bot, cost) in published.METHODS[label].items():
        sel = df[(df.method == method) &
                 (df.seed.isna() if seed is None else (df.seed == seed))]
        if not len(sel):
            checks.append((f"{label}/{method}/s{seed}", False, "row missing"))
            continue
        row = sel.iloc[0]
        ok = approx_printed(row.rho_vs_gold, rho, 4) and row.top == top \
            and row.bot == bot
        if cost is not None:
            ok = ok and row.comparisons == cost
        checks.append((
            f"{label} {method}" + (f" s{seed}" if seed is not None else ""),
            ok,
            f"got rho={row.rho_vs_gold:+.4f} top={row.top} bot={row.bot} "
            f"cmp={row.comparisons}; want {rho:+.4f}/{top}/{bot}/{cost}"))
    return checks


def validate_budget(summary_df, label):
    """summary_df = budget.summarize_budget_curve output for `label`."""
    checks = []
    for rate, (rm, rmin, rmax, tm, bm) in published.BUDGET_CURVES[label].items():
        sel = summary_df[summary_df.rate == rate]
        if not len(sel):
            checks.append((f"{label}/budget {rate:.0%}", False, "row missing"))
            continue
        row = sel.iloc[0]
        ok = (approx_printed(row.rho_mean, rm, 4)
              and approx_printed(row.rho_min, rmin, 4)
              and approx_printed(row.rho_max, rmax, 4)
              and approx_printed(row.top_mean, tm, 1)
              and approx_printed(row.bot_mean, bm, 1))
        checks.append((
            f"{label} budget {rate:.0%}", ok,
            f"got {row.rho_mean:.4f}[{row.rho_min:.4f},{row.rho_max:.4f}] "
            f"t{row.top_mean:.1f} b{row.bot_mean:.1f}; "
            f"want {rm}[{rmin},{rmax}] t{tm} b{bm}"))
    return checks


def validate_trajectory(tdf, label):
    """tdf = budget.quicksort_trajectory_bt output for `label`. rho_bt gated
    at 1e-3 — see the NB in published.py."""
    checks = []
    for sd, (npairs, rsort, rbt) in published.QSORT_TRAJECTORY_BT[label].items():
        sel = tdf[tdf.seed == sd]
        if not len(sel):
            checks.append((f"{label}/qsort-trajectory s{sd}", False, "row missing"))
            continue
        row = sel.iloc[0]
        ok = (row.n_pairs == npairs and approx_printed(row.rho_sort, rsort, 4)
              and abs(row.rho_bt_on_pairs - rbt) <= 1e-3)
        checks.append((
            f"{label} qsort trajectory s{sd}", ok,
            f"got n={row.n_pairs} sort={row.rho_sort:+.4f} "
            f"bt={row.rho_bt_on_pairs:+.4f}; want {npairs}/{rsort}/{rbt}"))
    return checks


def assert_all(checks, header="validation"):
    bad = [f"  {name}: {detail}" for name, ok, detail in checks if not ok]
    if bad:
        raise AssertionError(
            f"{header}: {len(bad)} of {len(checks)} checks FAILED\n"
            + "\n".join(bad))
    return len(checks)
