"""Work item 3 — decision-table generation.

The feature tables write an 8-bit code (``code_<feat>``, p4_switch/SEAM.md) and
tbl_decision matches all seven codes with ternary masks.

Code encoding — the design choice that keeps the decision table at about one
entry per leaf:

* ``thermo`` (thermometer), used when a feature has k <= 8 thresholds:
  range j is encoded as code = 2^j - 1, i.e. bit i is set iff value >= t_{i+1}.
  Any contiguous run of ranges [lo, hi] (which is exactly what one tree path
  constrains a feature to) is then a single ternary pattern with at most two
  cared bits: bit (lo-1) == 1 and bit hi == 0. So **every leaf is exactly one
  entry**, whatever the bit-width.
* ``binary``, the fallback for features with more than 8 thresholds (codes do not
  fit a thermometer word): code = j, and a run [lo, hi] is expanded into
  prefixes (the top run is widened to 255 since codes > k never occur).
  A leaf may then need several entries (product over features).

Minimisation steps (all exact):
* pruning in tree_parse merges same-class sibling leaves and removes dead splits;
* the class with the most leaves becomes a single lowest-priority catch-all
  entry and its leaves are dropped. The remaining leaves are disjoint, so any
  input not matching them belongs to a leaf of the default class.
"""
from __future__ import annotations

import itertools
from collections import Counter

from .range2tcam import range_to_prefixes
from .tree_parse import FEATURE_ORDER, FeatureRanges

CODE_WIDTH = 8


def choose_encoding(fr: FeatureRanges, force: str | None = None) -> str:
    k = len(fr.thresholds)
    if k + 1 > (1 << CODE_WIDTH):
        raise ValueError(f"{fr.name}: {k + 1} ranges do not fit an {CODE_WIDTH}-bit code")
    if force == "binary" or k > CODE_WIDTH:
        return "binary"
    return "thermo"


def encode(j: int, enc: str) -> int:
    return (1 << j) - 1 if enc == "thermo" else j


def run_patterns(lo: int, hi: int, k: int, enc: str) -> list[tuple[int, int]]:
    """Ternary (value, mask) patterns over the code that match ranges lo..hi."""
    if enc == "thermo":
        value = mask = 0
        if lo > 0:
            mask |= 1 << (lo - 1)
            value |= 1 << (lo - 1)
        if hi < k:
            mask |= 1 << hi
        return [(value, mask)]
    if hi == k:          # codes above k never appear: any end in [k, 255] is correct
        return min((range_to_prefixes(lo, h, CODE_WIDTH) for h in range(k, 1 << CODE_WIDTH)),
                   key=len)
    return range_to_prefixes(lo, hi, CODE_WIDTH)


def build_decision(leaf_list, ranges: dict[str, FeatureRanges], encodings: dict[str, str],
                   class_ids: dict, use_default: bool = True) -> list[dict]:
    """Return tbl_decision entries (highest priority first)."""
    leaf_list = list(leaf_list)
    default_cls = None
    if use_default and leaf_list:
        counts = Counter(c for _, c in leaf_list)
        # most leaves; ties broken by class id for determinism
        default_cls = min(counts, key=lambda c: (-counts[c], class_ids[c]))

    rows = []
    for box, cls in leaf_list:
        if cls == default_cls:
            continue
        per_feat = []
        for f in FEATURE_ORDER:
            if f in box:
                lo, hi = box[f]
                k = len(ranges[f].thresholds)
                per_feat.append([(f, v, m) for v, m in run_patterns(lo, hi, k, encodings[f])])
            else:
                per_feat.append([(f, 0, 0)])
        for combo in itertools.product(*per_feat):
            rows.append((cls, {f"meta.code_{f}": {"value": v, "mask": m} for f, v, m in combo}))

    entries = []
    prio = len(rows) + (1 if default_cls is not None else 0)
    for cls, match in rows:
        entries.append({"match": match, "action": "set_class",
                        "params": {"class_id": class_ids[cls]}, "priority": prio,
                        "class": cls})
        prio -= 1
    if default_cls is not None:
        entries.append({"match": {f"meta.code_{f}": {"value": 0, "mask": 0} for f in FEATURE_ORDER},
                        "action": "set_class", "params": {"class_id": class_ids[default_cls]},
                        "priority": 1, "class": default_cls})
    return entries
