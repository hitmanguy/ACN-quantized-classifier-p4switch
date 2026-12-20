# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""sensitivity.py -- how much does ONE feature suffer when only it is quantized?

For each feature set and each swept feature, truncate just that feature to b bits (all the
others stay at full width) and score the tree. The result shows which features tolerate few
bits and which do not: the input Task 4's bit-width optimizer needs, and the reason a uniform
"same bits everywhere" setting is a poor choice.

Run (after building the oracle cache and tuning depths, same flags as experiments.py):
  python3 ml_training/src/sensitivity.py --dataset cic-ids2017-wednesday-friday \
      --depth-all 8 --depth-no-ttl 14 --depth-no-win 8
Writes ml_training/output/task1_sensitivity.csv (separate from results.csv: one feature at a time is
not a full bit_config grid).
"""
import argparse
import csv
import time
from pathlib import Path

try:
    from .oracle import FEATS, _spec, evaluate_full
except ImportError:
    from oracle import FEATS, _spec, evaluate_full

OUT = Path(__file__).resolve().parents[1] / "output" / "task1_sensitivity.csv"
BITS = (12, 8, 6, 4, 2)
COLUMNS = ["dataset", "feature_set", "depth", "feature", "bits", "accuracy", "macro_f1", "leaves"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cic-ids2017-wednesday-friday")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--depth-all", type=int, default=8)
    ap.add_argument("--depth-no-ttl", type=int, default=14)
    ap.add_argument("--depth-no-win", type=int, default=8)
    args = ap.parse_args()
    sets = {"all_features": ((), args.depth_all), "no_ttl_sport": (("ttl", "sport"), args.depth_no_ttl),
            "no_ttl_sport_win": (("ttl", "sport", "tcp_win"), args.depth_no_win)}
    spec, rows = _spec(), []
    for name, (drop, depth) in sets.items():
        base = evaluate_full({}, drop=drop, depth=depth)
        print(f"{name}: full precision macro-F1 {base['macro_f1']:.4f} ({base['leaves']} leaves)", flush=True)
        for f in FEATS:
            if f in drop or not spec[f]["sweep"]:
                continue
            w = spec[f]["width"]
            for b in (w,) + tuple(x for x in BITS if x < w):
                t0 = time.time()
                r = base if b == w else evaluate_full({f: b}, drop=drop, depth=depth)
                rows.append({"dataset": args.dataset, "feature_set": name, "depth": depth, "feature": f,
                             "bits": b, "accuracy": round(r["accuracy"], 5),
                             "macro_f1": round(r["macro_f1"], 5), "leaves": r["leaves"]})
                print(f"  {f:8s} {b:2d} bits  F1 {r['macro_f1']:.4f}  leaves {r['leaves']:4d}  ({time.time() - t0:.0f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=COLUMNS)
        w_.writeheader()
        w_.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()