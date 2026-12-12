"""Work item 6 — TCAM savings of prefix-aligned trees.

    python -m task3.src.savings normal_model.json aligned_model.json
    python -m task3.src.savings --toy           # proxy demo on synthetic data

``compare(normal, aligned)`` compiles both trees and reports entries / TCAM bits
and the saving. Accuracy is not Task 3's to compute; pass it in (from Task 1's
oracle / results.csv) if you want it in the row.

Until Task 1's prefix-aligned trainer exists, ``--toy`` uses a *proxy*:
train a normal tree, then snap every threshold to the nearest multiple of 2^k
(train-then-round, the baseline Task 1 compares against) and re-measure
accuracy with the reference tree evaluator. Proxy numbers are not final results.
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np

from .compile import compile_model
from .cost import entry_cost
from .tree_parse import eval_tree_np


def compare(normal, aligned, features=None, acc_normal=None, acc_aligned=None) -> dict:
    a = entry_cost(compile_model(normal, features))["totals"]
    b = entry_cost(compile_model(aligned, features))["totals"]
    out = {"normal": a, "aligned": b,
           "entries_saved": a["ternary_entries"] - b["ternary_entries"],
           "tcam_bits_saved": a["tcam_bits"] - b["tcam_bits"],
           "tcam_bits_ratio": (b["tcam_bits"] / a["tcam_bits"]) if a["tcam_bits"] else None}
    if acc_normal is not None:
        out["acc_normal"], out["acc_aligned"] = acc_normal, acc_aligned
    return out


def snap_thresholds(model: dict, k: int) -> dict:
    """Proxy for prefix alignment: round every threshold to a multiple of 2^k."""
    m = copy.deepcopy(model)
    step = 1 << k

    def walk(n):
        if "class" in n:
            return
        b = m["bit_config"].get(n["feature"])
        t = int(round(n["threshold"] / step)) * step
        if b is not None:
            t = min(max(t, 0), 1 << b)
        n["threshold"] = t
        walk(n["left"])
        walk(n["right"])

    walk(m["tree"])
    return m


def toy_table(bits=(16, 8), depth=6, ks=(0, 2, 4, 6)) -> list[dict]:
    from .toy import train
    rows = []
    for b in bits:
        clf, model, Xtr, Xte, ytr, yte, names = train("synthetic", b, depth)
        X = {f: Xte[:, i] for i, f in enumerate(names)}
        for k in ks:
            if k >= b:
                continue
            m = snap_thresholds(model, k)
            acc = float((eval_tree_np(m["tree"], X, len(yte)) == yte).mean())
            c = entry_cost(compile_model(m))["totals"]
            rows.append({"bits": b, "depth": depth, "align_k": k, "accuracy": round(acc, 4),
                         "ternary_entries": c["ternary_entries"],
                         "feature_entries": c["feature_entries"], "tcam_bits": c["tcam_bits"]})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="*", help="normal.json aligned.json")
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args(argv)
    if args.toy:
        rows = toy_table()
        print(f"{'bits':>4} {'k':>2} {'acc':>7} {'entries':>8} {'feat_ent':>8} {'tcam_bits':>9}")
        for r in rows:
            print(f"{r['bits']:>4} {r['align_k']:>2} {r['accuracy']:>7.4f} {r['ternary_entries']:>8}"
                  f" {r['feature_entries']:>8} {r['tcam_bits']:>9}")
        return 0
    if len(args.models) != 2:
        ap.error("give two model.json files, or --toy")
    print(json.dumps(compare(*args.models), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
