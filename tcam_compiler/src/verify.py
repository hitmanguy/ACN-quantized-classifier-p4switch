"""Work item 4b — correctness proof: tables.json behaves exactly like model.json.

The pipeline is a composition  input -> (per-feature tables) -> codes -> decision.
That gives an exhaustive proof that works at every bit-width, 16-bit included,
without enumerating 2^(sum of bits) inputs:

  P1  static: no two overlapping ternary entries share a priority (so lookups
      are deterministic on real hardware too);
  P2  every feature table, for EVERY value v in [0, 2^b), outputs
      encode(range_index(v)). Unused features are only ever matched with
      mask 0 in tbl_decision;
  P3  for EVERY leaf of the ORIGINAL (unpruned) tree, tbl_decision returns
      that leaf's class on EVERY code combination the leaf's input region can
      produce (codes of the pruned ranges that intersect the region).

  P1, P2 and P3 together imply that for every possible input the tables and the
  tree agree. P4 independently brute-forces the whole input space when it is
  small (<= 2^20 points) as a sanity check on the argument itself.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .decision import encode
from .emulator import AmbiguityError, Emulator, TableMiss
from .tree_parse import FEATURE_ORDER, eval_tree_np, parse

MAX_DECISION_CELLS = 20_000_000
MAX_BRUTE_FORCE = 1 << 20


def _overlap(a: dict, b: dict) -> bool:
    for k, ma in a["match"].items():
        mb = b["match"][k]
        common = ma["mask"] & mb["mask"]
        if (ma["value"] ^ mb["value"]) & common:
            return False
    return True


def _clip_thresholds(node, bits):
    """Drop splits whose threshold is outside (0, 2^b): they are constant."""
    if "class" in node:
        return node
    f, t = node["feature"], node["threshold"]
    if t <= 0:
        return _clip_thresholds(node["right"], bits)
    if t >= 1 << bits[f]:
        return _clip_thresholds(node["left"], bits)
    return {**node, "left": _clip_thresholds(node["left"], bits),
            "right": _clip_thresholds(node["right"], bits)}


def _leaf_boxes(node, bits, box=None):
    """(value box, class) for every leaf; box maps feature -> (lo, hi)."""
    box = box or {}
    if "class" in node:
        yield box, node["class"]
        return
    f, t = node["feature"], node["threshold"]
    lo, hi = box.get(f, (0, (1 << bits[f]) - 1))
    if lo <= t - 1:
        yield from _leaf_boxes(node["left"], bits, {**box, f: (lo, min(hi, t - 1))})
    if max(lo, t) <= hi:
        yield from _leaf_boxes(node["right"], bits, {**box, f: (max(lo, t), hi)})


def _grid(axes: dict, n: int) -> dict:
    """Cartesian product of per-feature value arrays; other features = 0."""
    used = list(axes)
    grids = np.meshgrid(*[axes[f] for f in used], indexing="ij") if used else []
    X = {f: g.ravel().astype(np.int64) for f, g in zip(used, grids)}
    for f in FEATURE_ORDER:
        X.setdefault(f, np.zeros(n, np.int64))
    return X


def check_static(tables: dict) -> list[str]:
    errs = []
    for t in tables["tables"]:
        if t["match_type"] != "ternary":
            seen = set()
            for e in t["entries"]:
                key = tuple(sorted((k, m["value"]) for k, m in e["match"].items()))
                if key in seen:
                    errs.append(f"{t['name']}: duplicate exact key {key}")
                seen.add(key)
            continue
        widths = {k["field"]: k["width"] for k in t["key"]}
        by_prio: dict[int, list] = {}
        for e in t["entries"]:
            if e["priority"] < 1:
                errs.append(f"{t['name']}: priority {e['priority']} < 1")
            for k, m in e["match"].items():
                lim = (1 << widths[k]) - 1
                if m["mask"] & ~lim or m["value"] & ~lim:
                    errs.append(f"{t['name']}: {k} value/mask wider than {widths[k]} bits")
                if m["value"] & ~m["mask"]:
                    errs.append(f"{t['name']}: {k} value has bits outside mask")
            by_prio.setdefault(e["priority"], []).append(e)
        for p, es in by_prio.items():
            for a, b in itertools.combinations(es, 2):
                if _overlap(a, b):
                    errs.append(f"{t['name']}: overlapping entries share priority {p}")
    return errs


def prove(model, tables, features=None, *, brute_force: bool = True) -> dict:
    model, features, bits, original, pruned, ranges = parse(model, features)
    emu = Emulator(tables)
    enc = {f: r["encoding"] for f, r in tables["ranges"].items()}
    res = {"passed": False, "checks": {}}

    # P1
    errs = check_static(tables)
    res["checks"]["P1_static_priorities"] = {"ok": not errs, "errors": errs[:10]}

    # P2
    p2 = {}
    for f in FEATURE_ORDER:
        b = bits[f]
        v = np.arange(1 << b, dtype=np.int64)
        try:
            got = emu.feature_codes_np(f, v)
        except (AmbiguityError, TableMiss) as e:
            p2[f] = {"error": str(e), "mismatches": -1}
            continue
        if f in ranges:
            ts = np.array(ranges[f].thresholds, dtype=np.int64)
            idx = np.searchsorted(ts, v, side="right")
            want = np.array([encode(j, enc[f]) for j in range(ranges[f].n_ranges)])[idx]
            bad = int((got != want).sum())
            p2[f] = {"values_checked": int(v.size), "mismatches": bad}
        else:
            used = any(e["match"][f"meta.code_{f}"]["mask"]
                       for e in emu.tables["tbl_decision"]["entries"])
            p2[f] = {"unused": True, "decision_ignores_it": not used}
    p2_ok = all(d.get("mismatches", 0) == 0 and d.get("decision_ignores_it", True)
                for d in p2.values())
    res["checks"]["P2_feature_tables_all_values"] = {"ok": p2_ok, "per_feature": p2}

    # P3 — every leaf of the ORIGINAL tree, against every code combination its
    # region can produce. For an input x in leaf L's box, P2 says feature table
    # f emits encode(r_f(x)), where r_f(x) is a pruned range intersecting L's
    # interval on f. So if tbl_decision returns L's class for every such
    # combination, the tables agree with the tree on every x. This also checks
    # the pruning, because the reference is the unpruned tree.
    combos_total, bad, err = 0, 0, None
    code_lut = {f: np.array([encode(j, enc[f]) for j in range(ranges[f].n_ranges)])
                for f in ranges}
    try:
        for box, cls in _leaf_boxes(_clip_thresholds(original, bits), bits):
            axes = {}
            for f in ranges:
                lo, hi = box.get(f, (0, (1 << bits[f]) - 1))
                r0, r1 = ranges[f].range_index(lo), ranges[f].range_index(hi)
                axes[f] = code_lut[f][r0:r1 + 1]
            n = math.prod(len(v) for v in axes.values()) if axes else 1
            combos_total += n
            if combos_total > MAX_DECISION_CELLS:
                err = "too many code combinations to enumerate"
                break
            codes = _grid(axes, n)
            cid = emu.decision_np(codes)
            bad += int((cid != emu.doc["class_ids"][cls]).sum())
    except (AmbiguityError, TableMiss) as e:
        err = str(e)
    res["checks"]["P3_all_leaves_all_codes"] = {"ok": err is None and bad == 0,
                                                "combinations": combos_total, "mismatches": bad,
                                                **({"error": err} if err else {})}
    used = [f for f in FEATURE_ORDER if f in ranges]

    # P4 (independent sanity check of the argument, small spaces only)
    space = 1 << sum(bits[f] for f in used) if used else 1
    if brute_force and space <= MAX_BRUTE_FORCE:
        X = _grid({f: np.arange(1 << bits[f]) for f in used}, space)
        want = eval_tree_np(original, X, space)
        try:
            got = emu.classify_np(X, space)
            bad, err = int((got != want).sum()), None
        except (AmbiguityError, TableMiss) as e:
            bad, err = -1, str(e)
        res["checks"]["P4_brute_force_all_inputs"] = {"ok": bad == 0, "inputs": space,
                                                      "mismatches": bad,
                                                      **({"error": err} if err else {})}
    else:
        res["checks"]["P4_brute_force_all_inputs"] = {"ok": True, "skipped": True,
                                                      "inputs": space}

    res["passed"] = all(c["ok"] for c in res["checks"].values())
    res["exhaustive"] = "error" not in res["checks"]["P3_all_leaves_all_codes"]
    return res
