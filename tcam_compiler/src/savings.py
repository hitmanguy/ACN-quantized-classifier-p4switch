"""Work item 7: TCAM entries saved by prefix-aligned trees.

Three trees per (bits, k), all compiled with the same compiler:
  normal   sklearn tree, thresholds anywhere
  rounded  the normal tree with every threshold snapped to a multiple of 2^k afterwards
  aligned  trained with thresholds restricted to multiples of 2^k (aligned_tree.py)

    python -m tcam_compiler.src.savings --synthetic                 # tool check on stand-in data
    python -m tcam_compiler.src.savings --cache ml_training/output/oracle_cache.npz --drop ttl,sport --depth 8
    python -m tcam_compiler.src.savings normal.json aligned.json    # two model files: entries only

Accuracy comes from the held-out set of the dataset; the two-file mode has no data,
so it reports entries and TCAM bits only (pass --acc-normal/--acc-aligned to add them).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from .aligned_tree import predict
from .compile import compile_model
from .cost import entry_cost


def compare(normal, aligned, features=None, acc_normal=None, acc_aligned=None) -> dict:
    a = entry_cost(compile_model(normal, features))["totals"]
    b = entry_cost(compile_model(aligned, features))["totals"]
    out = {"normal": a, "aligned": b,
           "entries_saved": a["ternary_entries"] - b["ternary_entries"],
           "entries_saved_pct": round(100 * (1 - b["ternary_entries"] / a["ternary_entries"]), 1) if a["ternary_entries"] else None,
           "tcam_bits_saved": a["tcam_bits"] - b["tcam_bits"],
           "tcam_bits_ratio": (b["tcam_bits"] / a["tcam_bits"]) if a["tcam_bits"] else None}
    if acc_normal is not None:
        out["acc_normal"], out["acc_aligned"] = acc_normal, acc_aligned
    return out


def snap_thresholds(model: dict, k: int) -> dict:
    """Train-then-round: move every threshold to the nearest multiple of 2^k."""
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


def _score(model, Xt, names, yte_names):
    pred = predict(model, Xt, names)
    return float((pred == yte_names).mean()), float(f1_score(yte_names, pred, average="macro"))


def savings_table(ds, *, drop=("ttl", "sport"), depth=8, bits=(16, 8), ks=(0, 2, 4, 6), class_names=("benign", "dos")):
    """One row per (bits, k, method)."""
    from .experiment_data import make_trainer, quantize
    t_norm = make_trainer(ds, drop=drop, depth=depth)
    names, rows = t_norm.names, []
    yte = np.array(class_names, dtype=object)[ds.yte]
    for b in bits:
        cfg = {f: b for f in t_norm.sweep}
        base = t_norm(cfg)
        full = base["bit_config"]
        Xt = quantize(ds.Xte, names, full, ds.widths)
        for k in ks:
            if k >= b:
                continue
            al = make_trainer(ds, drop=drop, depth=depth, tree="aligned", k=k)(cfg)
            rd = snap_thresholds(base["model"], k)
            for method, model in (("normal", base["model"]), ("rounded", rd), ("aligned", al["model"])):
                acc, f1 = _score(model, Xt, names, yte)
                c = entry_cost(compile_model(model))["totals"]
                rows.append({"bits": b, "k": k, "method": method, "accuracy": round(acc, 5), "macro_f1": round(f1, 5),
                             "ternary_entries": c["ternary_entries"], "feature_entries": c["feature_entries"],
                             "decision_entries": c["decision_entries"], "tcam_bits": c["tcam_bits"]})
    return rows


def format_rows(rows) -> str:
    out = [f"{'bits':>4} {'k':>2} {'method':<8} {'acc':>7} {'macroF1':>8} {'entries':>8} {'feat':>6} {'dec':>5} {'tcam_bits':>9}"]
    for r in rows:
        out.append(f"{r['bits']:>4} {r['k']:>2} {r['method']:<8} {r['accuracy']:>7.4f} {r['macro_f1']:>8.4f} "
                   f"{r['ternary_entries']:>8} {r['feature_entries']:>6} {r['decision_entries']:>5} {r['tcam_bits']:>9}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="*", help="normal.json aligned.json")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true")
    src.add_argument("--cache", help="Task 1 oracle cache (.npz)")
    ap.add_argument("--drop", default="ttl,sport")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--bits", default="16,8")
    ap.add_argument("--ks", default="0,2,4,6")
    ap.add_argument("--acc-normal", type=float)
    ap.add_argument("--acc-aligned", type=float)
    ap.add_argument("-o", "--out", help="write the rows as CSV")
    a = ap.parse_args(argv)

    if a.synthetic or a.cache:
        from .experiment_data import hard_synthetic, load_cache
        ds = hard_synthetic() if a.synthetic else load_cache(a.cache)
        ints = lambda s: tuple(int(x) for x in s.split(",") if x)
        rows = savings_table(ds, drop=tuple(x for x in a.drop.split(",") if x), depth=a.depth,
                             bits=ints(a.bits), ks=ints(a.ks))
        print(format_rows(rows))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            with open(a.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print("wrote", a.out)
        return 0
    if len(a.models) != 2:
        ap.error("give two model.json files, --synthetic, or --cache")
    print(json.dumps(compare(*a.models, acc_normal=a.acc_normal, acc_aligned=a.acc_aligned), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
