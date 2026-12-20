# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""crossday.py -- leave-one-day-out test: train on some capture days, test on the day left out.

    python3 ml_training/src/crossday.py ml_training/output/wed_labelled.parquet ml_training/output/fri_labelled.parquet \
        ml_training/output/tue_labelled.parquet

Why: a random flow split (tree.py) tests unseen flows from the SAME days. A held-out day also
has different attacks (Wed DoS, Fri DDoS/port scan/bot, Tue brute force) and different benign
traffic, so it asks the harder question: does the model work on traffic it was not built for?
This is the spec's "train on one dataset or capture day, test on the other" (UNSW-NB15 is not
used). No flow split is needed: days never share a flow.

Per held-out day it trains on up to --cap rows per class from each of the other days (balanced),
tests on up to --test-rows random packets of the held-out day (natural class mix), for the three
feature sets, at 16 and 8 bits. Writes ml_training/output/task1_crossday.csv.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

try:
    from .data import load_labelled
    from .oracle import FEATS, _bits, _spec
    from .quantizer import truncate
except ImportError:
    from data import load_labelled
    from oracle import FEATS, _bits, _spec
    from quantizer import truncate

OUT = Path(__file__).resolve().parents[1] / "output" / "task1_crossday.csv"
# feature set -> (dropped features, depth), the depths tuned on the pooled data
SETS = {"all_features": ((), 8), "no_ttl_sport": (("ttl", "sport"), 14),
        "no_ttl_sport_win": (("ttl", "sport", "tcp_win"), 8)}
COLUMNS = ["heldout", "train_days", "feature_set", "depth", "bits", "accuracy", "macro_f1",
           "attack_recall", "benign_false_positive_rate", "recall_by_type", "leaves"]


def sample_day(path, seed, cap, test_rows):
    """Read one labelled day; return a balanced training sample and a natural-mix test sample."""
    t, y = load_labelled(path)
    rng = np.random.default_rng(seed)
    X = np.column_stack([t[f].to_numpy(np.int32) for f in FEATS])
    kind = t["label"].astype(str).to_numpy()
    tr = np.concatenate([rng.choice(np.flatnonzero(y == c), size=min(cap, int((y == c).sum())), replace=False)
                         for c in (0, 1) if (y == c).any()])
    te = rng.choice(len(y), size=min(test_rows, len(y)), replace=False)
    return {"Xtr": X[tr], "ytr": y[tr], "Xte": X[te], "yte": y[te], "kte": kind[te]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="+", help="labelled day files (at least 2)")
    ap.add_argument("--cap", type=int, default=150_000, help="training rows per class per day")
    ap.add_argument("--test-rows", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    names = [Path(p).stem.split("_")[0] for p in args.days]
    data = {n: sample_day(p, args.seed + i, args.cap, args.test_rows)
            for i, (n, p) in enumerate(zip(names, args.days))}
    spec, rows = _spec(), []
    for held in names:
        train = [n for n in names if n != held]
        Xtr = np.concatenate([data[n]["Xtr"] for n in train])
        ytr = np.concatenate([data[n]["ytr"] for n in train])
        d = data[held]
        for fs, (drop, depth) in SETS.items():
            for b in (16, 8):
                bits = _bits({f: b for f in FEATS})
                idx = [i for i, f in enumerate(FEATS) if f not in drop]
                q = lambda X: np.column_stack([truncate(X[:, i], spec[FEATS[i]]["width"], bits[FEATS[i]]) for i in idx])
                clf = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=0)
                clf.fit(q(Xtr), ytr)
                pred = clf.predict(q(d["Xte"]))
                yte = d["yte"]
                by = {k: round(float((pred[d["kte"] == k] == 1).mean()), 4)
                      for k in sorted(set(d["kte"]) - {"benign"})}
                rows.append({"heldout": held, "train_days": "+".join(train), "feature_set": fs, "depth": depth,
                             "bits": b, "accuracy": round(float((pred == yte).mean()), 5),
                             "macro_f1": round(float(f1_score(yte, pred, average="macro")), 5),
                             "attack_recall": round(float((pred[yte == 1] == 1).mean()), 4),
                             "benign_false_positive_rate": round(float((pred[yte == 0] == 1).mean()), 4),
                             "recall_by_type": json.dumps(by), "leaves": int(clf.get_n_leaves())})
                r = rows[-1]
                print(f"test {held} (train {r['train_days']}) {fs:17s} {b:2d} bit: F1 {r['macro_f1']:.3f} "
                      f"attack recall {r['attack_recall']:.3f} benign FPR {r['benign_false_positive_rate']:.3f} {by}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()