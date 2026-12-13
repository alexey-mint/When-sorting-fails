# -*- coding: utf-8 -*-
"""Comparison-matrix container + tie/direction statistics.

A Matrix wraps a verdict file (data/matrices/*.jsonl) as a READ-ONLY object.
Record shape per line:

    {"key": "i_j",            # canonical pair, i < j (row indices)
     "winner": int | null,    # absolute row id of the winner; null = undecided
     "raw_ab": "A"|"B"|"E",   # forward-call verdict
     "raw_ba": "A"|"B"|"E"|null,  # reverse-call verdict (null = unidirectional)
     "confidence": "strong"|"weak"|"disagreement"|"single",
     "ts": float}

winner=null covers BOTH mutual-E ties and direction disagreements — exactly
the article's "tie rate" (a pair the ranking algorithm sees as undecided).

CRITICAL invariant: `_data` preserves the FILE ORDER of keys. The budget
curves sample `random.Random(seed).sample(list(_data.keys()), k)` — key
order must be kept to reproduce the published numbers.
"""
import json
import os
import types


class Matrix:
    """Read-only pairwise-comparison matrix (duck-types ComparisonCache:
    exposes `._data` and `.get(i, j)` so the ported aggregators run as-is)."""

    def __init__(self, data, path=None, label=None):
        self._data = data                     # {key: record}, insertion-ordered
        self.path = path
        self.label = label or (os.path.basename(path) if path else "matrix")

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_jsonl(cls, path, label=None):
        data = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                data[rec["key"]] = rec        # same replay rule as the cache
        return cls(data, path=path, label=label)

    def subset(self, keys, label=None):
        """Sub-matrix over the given keys (order = order of `keys`)."""
        return Matrix({k: self._data[k] for k in keys},
                      label=label or f"{self.label}[{len(keys)}]")

    # -- ComparisonCache read API ---------------------------------------------
    @staticmethod
    def _key(i, j):
        return f"{min(i, j)}_{max(i, j)}"

    def get(self, i, j):
        return self._data.get(self._key(i, j))

    def __len__(self):
        return len(self._data)

    def keys(self):
        return list(self._data.keys())

    # -- geometry --------------------------------------------------------------
    @property
    def n_items(self):
        if not self._data:
            return 0
        return 1 + max(int(x) for rec in self._data.values()
                       for x in rec["key"].split("_"))

    @property
    def row_ids(self):
        return list(range(self.n_items))

    @property
    def n_pairs_complete(self):
        n = self.n_items
        return n * (n - 1) // 2

    # -- comparators for the sorts ----------------------------------------------
    def winner_fn(self):
        """win(i, j) -> +1 (i beats j) / -1 / 0 (tie or unknown pair)."""
        def win(i, j):
            rec = self.get(i, j)
            if rec is None:
                return 0
            w = rec.get("winner")
            if w is None:
                return 0
            return 1 if w == i else -1
        return win


def matrix_stats(m: Matrix) -> dict:
    """Tie-rate decomposition + call accounting, as in Table 1.

    tie_rate        = share of pairs with winner=null (what the algorithm sees)
    tie_mutual_E    = both directions said E (conscious tie; bidirectional only)
    tie_disagree    = opposite decisive verdicts (direction contradiction)
    resolved_one_E  = one-sided E resolved to the decisive side (NOT a tie)
    n_calls         = 1 per unidirectional record, 2 per bidirectional one
    """
    n_pairs = len(m._data)
    und = mut = dis = one_e = decisive = calls = uni = bi = 0
    for rec in m._data.values():
        conf = rec.get("confidence")
        single = conf == "single"
        calls += 1 if single else 2
        uni += single
        bi += not single
        w = rec.get("winner")
        if w is None:
            und += 1
            if conf == "disagreement":
                dis += 1
            else:
                mut += 1
        else:
            decisive += 1
            if not single and "E" in (rec.get("raw_ab"), rec.get("raw_ba")):
                one_e += 1
    out = {
        "label": m.label,
        "n_items": m.n_items,
        "n_pairs": n_pairs,
        "coverage": n_pairs / m.n_pairs_complete if m.n_items > 1 else 0.0,
        "n_calls": calls,
        "mode": ("unidirectional" if bi == 0 else
                 "bidirectional" if uni == 0 else "mixed"),
        "tie_rate": und / n_pairs if n_pairs else 0.0,
        "tie_mutual_E": mut / n_pairs if n_pairs else 0.0,
        "tie_disagree": dis / n_pairs if n_pairs else 0.0,
        "resolved_one_E": one_e / n_pairs if n_pairs else 0.0,
        "decisive_rate": decisive / n_pairs if n_pairs else 0.0,
    }
    return out


# --------- views of the verdicts, ported from the authors' collector --------

def directional_verdicts(cache, which="both_as_games"):
    """Cache-VIEW exposing the single-direction verdicts stored per
    BIDIRECTIONAL pair. collect_all_pairs compares canonical pair "i_j" (i<j)
    as compare(j, i): the LARGER id j is the forward call's "A" slot. So
    raw_ab: A->j, B->i, E->tie; raw_ba: A->i, B->j, E->tie.
    which="ab"|"ba" keeps one direction; "both_as_games" emits both as separate
    games. Unidirectional records (confidence=="single") are skipped.
    (Port of the collector's directional_verdicts.)"""
    fwd = {"A": "j", "B": "i", "E": None}
    rev = {"A": "i", "B": "j", "E": None}
    data = {}
    for key, rec in cache._data.items():
        if rec.get("confidence") == "single":
            continue
        i_s, j_s = rec["key"].split("_")
        i, j = int(i_s), int(j_s)
        ab, ba = rec.get("raw_ab"), rec.get("raw_ba")
        if which in ("ab", "both_as_games") and ab in fwd:
            side = fwd[ab]
            data[f"{rec['key']}#ab"] = {
                "key": rec["key"],
                "winner": None if side is None else (i if side == "i" else j)}
        if which in ("ba", "both_as_games") and ba in rev:
            side = rev[ba]
            data[f"{rec['key']}#ba"] = {
                "key": rec["key"],
                "winner": None if side is None else (i if side == "i" else j)}
    return types.SimpleNamespace(_data=data)


def position_bias_rate(cache):
    """Among bidirectional pairs, the fraction with opposite decisive verdicts
    (confidence=="disagreement"). Returns (rate, n_bidirectional).
    (Port of pairwise_core.position_bias_rate.)"""
    bi = [r for r in cache._data.values() if r.get("confidence") != "single"]
    if not bi:
        return 0.0, 0
    dis = sum(1 for r in bi if r.get("confidence") == "disagreement")
    return dis / len(bi), len(bi)
