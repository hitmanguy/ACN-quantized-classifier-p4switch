"""Toy sweep: compile toy trees at every bit-width/depth, prove, and log costs.

    python -m tcam_compiler.src.sweep -o tcam_compiler/output/toy_sweep.csv

For each (dataset, bits, depth): sklearn accuracy, emulator-vs-sklearn match on
the test set, proof result, and entries/TCAM bits for the optimised compiler
vs the naive baseline. Toy data only; real rows come once Task 1 ships models.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from .compile import compile_model
from .cost import entry_cost
from .emulator import Emulator
from .toy import train
from .verify import prove

COLUMNS = ["dataset", "bits", "depth", "leaves", "accuracy", "emu_match_sklearn", "proof",
           "feature_entries", "decision_entries", "ternary_entries", "tcam_bits",
           "naive_ternary_entries", "naive_tcam_bits", "tcam_bits_saved_pct", "compile_ms"]


def run(datasets=("iris", "synthetic"), bits=(16, 8, 6, 4), depths=(2, 3, 4, 5, 6, 7, 8)):
    rows = []
    for ds in datasets:
        for b in bits:
            for d in depths:
                clf, model, Xtr, Xte, ytr, yte, names = train(ds, b, d)
                t0 = time.perf_counter()
                tables = compile_model(model)
                ms = (time.perf_counter() - t0) * 1e3
                emu = Emulator(tables)
                pred = emu.classify_np({f: Xte[:, i] for i, f in enumerate(names)}, len(yte))
                sk = clf.predict(Xte)
                c = entry_cost(tables)["totals"]
                nv = entry_cost(compile_model(model, optimize=False))["totals"]
                rows.append({
                    "dataset": ds, "bits": b, "depth": d, "leaves": clf.get_n_leaves(),
                    "accuracy": round(float((sk == yte).mean()), 4),
                    "emu_match_sklearn": round(float((pred == sk.astype(object)).mean()), 4),
                    "proof": "pass" if prove(model, tables)["passed"] else "FAIL",
                    "feature_entries": c["feature_entries"], "decision_entries": c["decision_entries"],
                    "ternary_entries": c["ternary_entries"], "tcam_bits": c["tcam_bits"],
                    "naive_ternary_entries": nv["ternary_entries"], "naive_tcam_bits": nv["tcam_bits"],
                    "tcam_bits_saved_pct": round(100 * (1 - c["tcam_bits"] / nv["tcam_bits"]), 1),
                    "compile_ms": round(ms, 1),
                })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="tcam_compiler/output/toy_sweep.csv")
    args = ap.parse_args(argv)
    rows = run()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    fails = [r for r in rows if r["proof"] != "pass" or r["emu_match_sklearn"] != 1.0]
    print(f"{len(rows)} configs, {len(fails)} failures, "
          f"mean TCAM-bit saving vs naive {np.mean([r['tcam_bits_saved_pct'] for r in rows]):.1f}%")
    print(f"wrote {out}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
