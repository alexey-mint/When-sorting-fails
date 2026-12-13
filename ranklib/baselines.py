# -*- coding: utf-8 -*-
"""Further baselines and implementation variants. ZERO LLM calls.

  davidson_theta_pairs   Bradley-Terry with an explicit tie parameter
                         (Davidson 1970): P(i>j) = pi_i / D, P(tie) =
                         nu*sqrt(pi_i pi_j) / D, D = pi_i + pi_j +
                         nu*sqrt(pi_i pi_j). Fitted by the classical
                         fixed-point iteration, with the same weak prior as
                         our BT (2*alpha anchor games at strength 1, alpha
                         won) and geometric-mean normalization.
  coin_flip_matrix       the "coin-flip" tie rule on cached verdicts: every
                         tied pair receives ONE random decisive verdict
                         (fixed per pair, so a sort that revisits the pair
                         sees the same outcome, as with a cache).
  repeated_quicksort_pairs
                         pairs collected by repeated randomized quicksort runs
                         (Maystre and Grossglauser 2017) until a budget of
                         unique pairs is reached; the last run is truncated in
                         request order.

All functions work on index arrays / win functions, so they serve both the
real matrices (via Matrix.winner_fn) and the dense simulation matrices.
"""
import random

import numpy as np

from .sorts import run_sort


def davidson_theta_pairs(n, a, b, out, alpha=1.0, max_iter=2000, tol=1e-9,
                         nu0=None):
    """Davidson tie model on a list of compared pairs (a[k], b[k]) with
    out[k] = +1 (a wins), -1 (b wins), 0 (tie). Returns (log_pi, nu).

    Fixed-point updates (Davidson 1970, eq. 3.3):
        pi_i <- (2 W_i + T_i) / sum_j n_ij (2 + nu sqrt(pi_j / pi_i)) / D_ij
        nu   <- T / sum_{pairs} sqrt(pi_i pi_j) / D_ij
    W_i wins, T_i ties of i, T all ties. The anchor prior adds to object i
    2*alpha games against strength 1 with alpha wins and no ties."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    out = np.asarray(out)
    w = (np.bincount(a, weights=(out > 0), minlength=n)
         + np.bincount(b, weights=(out < 0), minlength=n))
    t_i = (np.bincount(a, weights=(out == 0), minlength=n)
           + np.bincount(b, weights=(out == 0), minlength=n))
    t_all = float((out == 0).sum())
    nu = (t_all / max(len(out) - t_all, 1.0)) if nu0 is None else nu0
    nu = max(nu, 1e-9)
    pi = np.ones(n)
    logpi = np.zeros(n)
    for _ in range(max_iter):
        sq = np.sqrt(pi[a] * pi[b])
        D = pi[a] + pi[b] + nu * sq
        ga = (2.0 + nu * np.sqrt(pi[b] / pi[a])) / D
        gb = (2.0 + nu * np.sqrt(pi[a] / pi[b])) / D
        denom = (np.bincount(a, weights=ga, minlength=n)
                 + np.bincount(b, weights=gb, minlength=n)
                 + 4.0 * alpha / (pi + 1.0))            # 2*alpha games, x2
        num = 2.0 * w + t_i + 2.0 * alpha
        lognew = np.log(num / denom)
        lognew -= lognew.mean()
        pi_new = np.exp(lognew)
        if t_all > 0:
            sq = np.sqrt(pi_new[a] * pi_new[b])
            D = pi_new[a] + pi_new[b] + nu * sq
            nu = t_all / float((sq / D).sum())
        else:
            nu = 0.0
        delta = float(np.abs(lognew - logpi).max())
        logpi = lognew
        pi = pi_new
        if delta < tol:
            break
    return logpi, nu


def coin_flip_matrix(V, seed):
    """Dense verdict matrix with every tie replaced by one random decisive
    verdict (antisymmetric, fixed per pair)."""
    n = len(V)
    iu, ju = np.triu_indices(n, 1)
    v = V[iu, ju].copy()
    tie = v == 0
    coin = np.random.default_rng(seed).random(int(tie.sum())) < 0.5
    v[tie] = np.where(coin, 1, -1)
    W = np.zeros_like(V)
    W[iu, ju] = v
    W[ju, iu] = -v
    return W


def coin_flip_win(win, seed):
    """Win function with the coin-flip rule for a sparse/real matrix: a tied
    pair gets one random decisive outcome, a deterministic function of
    (seed, pair) — independent of the order in which pairs are requested, so
    every sort sees the same coins for the same seed, and revisits are
    consistent, as with a cache."""
    memo = {}

    def w(i, j):
        v = win(i, j)
        if v != 0:
            return v
        key = (min(i, j), max(i, j))
        if key not in memo:                               # +1: smaller id wins
            memo[key] = (1 if random.Random(f"{seed}_{key[0]}_{key[1]}")
                         .random() < 0.5 else -1)
        return memo[key] if i < j else -memo[key]
    return w


def repeated_quicksort_pairs(win, ids, budget, seed0=0, order_seed0=None,
                             max_runs=1000):
    """Unique pairs requested by repeated randomized quicksort runs (pivot
    seed seed0 + r; input order shuffled by random.Random(order_seed0 + r)
    when order_seed0 is given), accumulated in request order until `budget`
    unique pairs; the last run is truncated. Returns (keys, n_runs)."""
    seen = dict()
    r = 0
    while len(seen) < budget and r < max_runs:
        order = list(ids)
        if order_seed0 is not None:
            random.Random(order_seed0 + r).shuffle(order)
        _o, _c, keys = run_sort("quicksort", win, order, seed=seed0 + r,
                                record_pairs=True)
        for k in keys:
            if len(seen) >= budget:
                break
            seen[k] = None
        r += 1
    return list(seen.keys()), r


# ---------------------- implementation variants ----------------------

def quicksort_desc(win, ids, seed=0):
    """Quicksort that partitions strongest-first (more | equal | less) and
    returns the array as is — our quicksort without the final reversal. Same
    pivot RNG random.Random(seed + 1) and the same 'do not swap' tie rule:
    a tie goes to the middle part, which keeps segment order."""
    a = list(ids)
    qrng = random.Random(seed + 1)

    def sort(lo, hi):
        if hi - lo <= 1:
            return
        pivot_pos = qrng.randrange(lo, hi)
        pivot = a[pivot_pos]
        more, eq, less = [], [pivot], []
        for k in range(lo, hi):
            if k == pivot_pos:
                continue
            cid = a[k]
            v = win(cid, pivot)
            if v > 0:
                more.append(cid)
            elif v < 0:
                less.append(cid)
            else:
                eq.append(cid)
        a[lo:hi] = more + eq + less
        sort(lo, lo + len(more))
        sort(lo + len(more) + len(eq), hi)

    sort(0, len(a))
    return a


def heapsort_min(win, ids, seed=None):
    """Min-heap heapsort: the weakest element is moved to the end at each
    step, so the array ends strongest-first without a final reversal. Ties:
    the left child is taken, and no exchange happens on a tie."""
    a = list(ids)
    n = len(a)

    def siftdown(root, end):
        while True:
            l = 2 * root + 1
            r = 2 * root + 2
            if l >= end:
                return
            if r < end:
                weaker = l if win(a[l], a[r]) <= 0 else r   # tie -> left
            else:
                weaker = l
            if win(a[weaker], a[root]) < 0:                 # strictly weaker
                a[root], a[weaker] = a[weaker], a[root]
                root = weaker
            else:
                return

    for i in range(n // 2 - 1, -1, -1):
        siftdown(i, n)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        siftdown(0, end)
    return a


def prp_heapsort_topk(win, ids, k):
    """Heapsort as in the PRP implementation of llm-rankers
    (llmrankers/pairwise.py, heapify / heapSort / rerank): max-heap, a child
    replaces its parent only if strictly greater (ties: no exchange, left
    child preferred), the root is moved to the end k times; the output is the
    k extracted elements strongest-first followed by the remaining elements
    in their input order. It differs from our heapsort (ranklib.sorts) in
    the sift-down on ties: ours first picks the larger child (left on a tie)
    and stops if that child does not beat the parent, whereas this version
    compares the parent with the left child and then with the right one, so
    a right child that beats a tied parent still moves up."""
    a = list(ids)
    n = len(a)

    def heapify(end, root):
        while True:
            largest = root
            l, r = 2 * root + 1, 2 * root + 2
            if l < end and win(a[l], a[largest]) > 0:
                largest = l
            if r < end and win(a[r], a[largest]) > 0:
                largest = r
            if largest == root:
                return
            a[root], a[largest] = a[largest], a[root]
            root = largest

    for i in range(n // 2 - 1, -1, -1):
        heapify(n, i)
    ranked = 0
    for i in range(n - 1, 0, -1):
        a[i], a[0] = a[0], a[i]
        ranked += 1
        if ranked == k:
            break
        heapify(i, 0)
    top = a[::-1][:k]
    rest = [x for x in ids if x not in set(top)]
    return top + rest


def prp_winner_fn(matrix):
    """PRP comparator on a bidirectional cache: i beats j only if i wins in
    BOTH presentation orders; everything else (mutual E, one-sided E,
    conflicting verdicts) is a tie. Orientation as in
    matrix.directional_verdicts: for key i_j (i < j) raw_ab A -> j, B -> i;
    raw_ba A -> i, B -> j. Unidirectional records fall back to 'winner'."""
    def win(i, j):
        lo, hi = (i, j) if i < j else (j, i)
        rec = matrix._data.get(f"{lo}_{hi}")
        if rec is None:
            return 0
        if rec.get("confidence") == "single":
            w = rec.get("winner")
            v = 0 if w is None else (1 if w == lo else -1)
        else:
            ab, ba = rec.get("raw_ab"), rec.get("raw_ba")
            if ab == "B" and ba == "A":
                v = 1                                   # lo wins both
            elif ab == "A" and ba == "B":
                v = -1                                  # hi wins both
            else:
                v = 0
        return v if i == lo else -v
    return win
