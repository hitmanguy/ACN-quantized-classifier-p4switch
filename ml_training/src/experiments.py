# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""experiments.py -- Task 1 experiment grid -> ml_training/output/task1_results.csv

Runs, for THREE feature sets (all features; without ttl+sport; without ttl+sport+tcp_win):
  (a)+(b) uniform bits 16 / 8 / 6 / 4 at the tuned depth     (16 = native = full precision)
  (d)     depth 3..8 at full precision
  (e')    "randomized" tests: the all-features model with ttl shuffled in the test set, and the
          no-ttl/sport model with tcp_win shuffled (experiment names ttl_randomized / tcpwin_randomized;
          the ttl_shuffled_in_test column is True only for the ttl test)

Needs the oracle cache:  python3 ml_training/src/oracle.py build ml_training/output/wed_labelled.parquet
Run:                     python3 ml_training/src/experiments.py
Pooled days:             build the cache from several day files, re-tune the depths with tree.py, then
  ORACLE_CACHE=ml_training/output/oracle_cache_clean.npz python3 ml_training/src/experiments.py \\
      --dataset cic-ids2017-wednesday-friday-clean --depth-all 8 --depth-no-ttl 14 --depth-no-win 8 \\
      --depths 3,5,8,10,12,14 --out ml_training/output/task1_results_wed-fri-clean.csv
"""
import argparse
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
SETS = {"all_features": ((), 5), "no_ttl_sport": (("ttl", "sport"), 8),
        "no_ttl_sport_win": (("ttl", "sport", "tcp_win"), 8)}
COLUMNS = ["dataset", "experiment", "feature_set", "depth", "uniform_bits", "bit_config", "accuracy",
           "macro_f1", "leaves", "ttl_shuffled_in_test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cic-ids2017-wednesday")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--depth-all", type=int, default=SETS["all_features"][1])
    ap.add_argument("--depth-no-ttl", type=int, default=SETS["no_ttl_sport"][1])
    ap.add_argument("--depth-no-win", type=int, default=SETS["no_ttl_sport_win"][1])
    ap.add_argument("--depths", default="3,4,5,6,7,8", help="depth sweep at full precision")
    args = ap.parse_args()
    sets = {"all_features": ((), args.depth_all), "no_ttl_sport": (("ttl", "sport"), args.depth_no_ttl),
            "no_ttl_sport_win": (("ttl", "sport", "tcp_win"), args.depth_no_win)}
    rows = []

    def run(experiment, name, drop, depth, bits, shuffle=()):
        t0 = time.time()
        r = evaluate_full({f: bits for f in FEATS}, drop=drop, depth=depth, shuffle_test=shuffle)
        rows.append({"dataset": args.dataset, "experiment": experiment, "feature_set": name, "depth": depth,
                     "uniform_bits": bits, "bit_config": json.dumps(r["bits"]),
                     "accuracy": round(r["accuracy"], 5), "macro_f1": round(r["macro_f1"], 5),
                     "leaves": r["leaves"], "ttl_shuffled_in_test": "ttl" in shuffle})
        print(f"{experiment:14s} {name:13s} depth {depth} bits {bits:2d} "
              f"acc {r['accuracy']:.4f} F1 {r['macro_f1']:.4f} leaves {r['leaves']:3d} "
              f"{'[shuffled ' + ','.join(shuffle) + ']' if shuffle else ''} ({time.time() - t0:.0f}s)", flush=True)

    for name, (drop, depth) in sets.items():
        for bits in (16, 8, 6, 4):
            run("uniform_bits", name, drop, depth, bits)
        for d in [int(x) for x in args.depths.split(",")]:
            run("depth_sweep", name, drop, d, 16)
    run("ttl_randomized", "all_features", (), sets["all_features"][1], 16, shuffle=("ttl",))
    run("tcpwin_randomized", "no_ttl_sport", ("ttl", "sport"), sets["no_ttl_sport"][1], 16, shuffle=("tcp_win",))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()