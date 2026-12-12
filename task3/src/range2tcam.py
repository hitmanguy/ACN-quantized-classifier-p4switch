"""Work item 2 — range-to-ternary conversion.

Two converters for one feature table (a partition of [0, 2^w) into ranges):

``naive_partition``  — the textbook method: every range is expanded into its own
    minimal set of disjoint prefixes. One range over w bits needs at most
    2w - 2 prefixes (e.g. [1, 2^w - 2]). No priorities needed.

``optimal_partition`` — what the compiler uses. Ternary tables have priorities,
    so prefixes may overlap and the longest (highest-priority) one wins. A
    dynamic programme over the binary trie of the value space finds the
    *minimum* number of prefix rules that reproduce the partition exactly
    (same idea as ORTC, Draves et al., INFOCOM 1999, for longest-prefix-match
    tables). With r ranges it never needs more entries than ``naive`` and in
    practice needs about one entry per range boundary.

Rules are (value, mask, prefix_len, range_index). Priority = prefix_len + 1, so a
longer prefix always beats a shorter one it is nested in; prefixes of equal
length are disjoint, so no two overlapping rules ever share a priority.
"""
from __future__ import annotations

import bisect
from functools import lru_cache


def prefix_mask(w: int, plen: int) -> int:
    return ((1 << w) - 1) ^ ((1 << (w - plen)) - 1)


def range_to_prefixes(lo: int, hi: int, w: int) -> list[tuple[int, int]]:
    """Minimal disjoint prefix cover of [lo, hi] over w bits -> [(value, mask)]."""
    if not 0 <= lo <= hi < (1 << w):
        raise ValueError(f"bad range [{lo}, {hi}] for {w} bits")
    out = []
    while lo <= hi:
        size = (lo & -lo) if lo else (1 << w)      # largest aligned block at lo
        while size > hi - lo + 1:
            size >>= 1
        out.append((lo, ((1 << w) - 1) ^ (size - 1)))
        lo += size
    return out


def naive_partition(thresholds, w: int) -> list[tuple[int, int, int, int]]:
    """Disjoint prefix expansion of every range. Returns (value, mask, plen, range)."""
    ts = list(thresholds)
    bounds = [0] + ts + [1 << w]
    rules = []
    for j in range(len(bounds) - 1):
        for v, m in range_to_prefixes(bounds[j], bounds[j + 1] - 1, w):
            rules.append((v, m, bin(m).count("1"), j))
    return rules


def optimal_partition(thresholds, w: int) -> list[tuple[int, int, int, int]]:
    """Minimum prefix-rule set (with priorities) that maps v -> range_index(v)."""
    ts = tuple(thresholds)
    K = len(ts) + 1          # colours 0..K-1; K is "no background yet" (bottom)

    def colour(v):
        return bisect.bisect_right(ts, v)

    @lru_cache(maxsize=None)
    def cost(base: int, h: int) -> tuple:
        """cost[c] = min rules inside block [base, base+2^h) given background c."""
        c0, c1 = colour(base), colour(base + (1 << h) - 1)
        if c0 == c1:                        # colours are monotone -> uniform block
            return tuple(0 if c == c0 else 1 for c in range(K + 1))
        L = cost(base, h - 1)
        R = cost(base + (1 << (h - 1)), h - 1)
        s = [L[c] + R[c] for c in range(K + 1)]
        place = 1 + min(s[:K])              # put one rule on this block, colour d
        return tuple(min(s[c], place) for c in range(K + 1))

    rules = []

    def build(base: int, h: int, bg: int):
        c0, c1 = colour(base), colour(base + (1 << h) - 1)
        if c0 == c1:
            if c0 != bg:
                rules.append((base, prefix_mask(w, w - h), w - h, c0))
            return
        L = cost(base, h - 1)
        R = cost(base + (1 << (h - 1)), h - 1)
        s = [L[c] + R[c] for c in range(K + 1)]
        d = min(range(K), key=lambda c: s[c])
        if s[bg] <= 1 + s[d]:
            nbg = bg
        else:
            rules.append((base, prefix_mask(w, w - h), w - h, d))
            nbg = d
        build(base, h - 1, nbg)
        build(base + (1 << (h - 1)), h - 1, nbg)

    build(0, w, K)
    assert len(rules) == cost(0, w)[K]
    return rules


def rules_lookup(rules, v: int, w: int):
    """Reference matcher: highest priority (= longest prefix) match wins."""
    best = None
    for val, m, plen, c in rules:
        if v & m == val and (best is None or plen > best[0]):
            best = (plen, c)
    return None if best is None else best[1]
