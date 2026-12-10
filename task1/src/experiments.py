"""experiments.py -- Task 1 experiment grid -> task1/output/task1_results.csv

Runs, for BOTH feature sets (all features, and without ttl+sport):
  (a)+(b) uniform bits 16 / 8 / 6 / 4 at the tuned depth     (16 = native = full precision)
  (d)     depth 3..8 at full precision
  (e')    "randomized TTL" test: the all-features model scored on a test set whose ttl is shuffled

Needs the oracle cache:  python3 task1/src/oracle.py build task1/output/wed_labelled.parquet
Run:                     python3 task1/src/experiments.py
"""
import csv
import json
import time
from pathlib import Path

try:
    from .oracle import FEATS, evaluate_full
except ImportError:
    from oracle import FEATS, evaluate_full

OUT = Path(__file__).resolve().parents[1] / "output" / "task1_results.csv"
# feature set name -> (dropped features, depth chosen on the validation set in tree.py)
SETS = {"all_features": ((), 5), "no_ttl_sport": (("ttl", "sport"), 8)}
COLUMNS = ["experiment", "feature_set", "depth", "uniform_bits", "bit_config", "accuracy",
           "macro_f1", "leaves", "ttl_shuffled_in_test"]


def main():
    rows = []

    def run(experiment, name, drop, depth, bits, shuffle=()):
        t0 = time.time()
        r = evaluate_full({f: bits for f in FEATS}, drop=drop, depth=depth, shuffle_test=shuffle)
        rows.append({"experiment": experiment, "feature_set": name, "depth": depth,
                     "uniform_bits": bits, "bit_config": json.dumps(r["bits"]),
                     "accuracy": round(r["accuracy"], 5), "macro_f1": round(r["macro_f1"], 5),
                     "leaves": r["leaves"], "ttl_shuffled_in_test": bool(shuffle)})
        print(f"{experiment:14s} {name:13s} depth {depth} bits {bits:2d} "
              f"acc {r['accuracy']:.4f} F1 {r['macro_f1']:.4f} leaves {r['leaves']:3d} "
              f"{'[ttl shuffled]' if shuffle else ''} ({time.time() - t0:.0f}s)", flush=True)

    for name, (drop, depth) in SETS.items():
        for bits in (16, 8, 6, 4):
            run("uniform_bits", name, drop, depth, bits)
        for d in range(3, 9):
            run("depth_sweep", name, drop, d, 16)
    run("ttl_randomized", "all_features", (), SETS["all_features"][1], 16, shuffle=("ttl",))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()