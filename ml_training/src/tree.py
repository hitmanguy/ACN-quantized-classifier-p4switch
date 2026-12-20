# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""tree.py -- the whole ML pipeline for Task 1

PIPELINE
  Stage 1  Load          read the labelled Parquet file(s), keep benign + attacks (data.py)
  Stage 2  EDA           look at the data BEFORE modelling (class balance, per-class values)
  Stage 3  Preprocess    quantize each feature to b bits by truncation (keep the top b bits)
  Stage 4  Split         train / validation / test, split BY FLOW so no flow is on both sides
  Stage 5  Baselines     "always benign" and a one-split tree: the bar a real model must beat
  Stage 6  Tuning        try tree depths, pick one on the VALIDATION set
  Stage 7  Final model   refit with the chosen depth, score ONCE on the untouched TEST set
  Stage 8  Export        write model.json

USAGE
  python3 ml_training/src/tree.py ml_training/output/wed_labelled.parquet --eda            # look first
  python3 ml_training/src/tree.py ml_training/output/wed_labelled.parquet --bits 16        # tune depth
  python3 ml_training/src/tree.py ml_training/output/wed_labelled.parquet --bits 16 --depth 4   # fixed depth
  python3 ml_training/src/tree.py ml_training/output/wed_labelled.parquet --drop ttl,sport  # ablation
  python3 ml_training/src/tree.py ml_training/output/wed_labelled.parquet ml_training/output/fri_labelled.parquet --eda
  (several day files = one pooled dataset; the model is binary: benign vs any attack)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier

from data import FEATS, dataset_name, load_labelled
from quantizer import truncate

CLASSES = ["benign", "dos"]          # label 0 = benign, 1 = attack (named "dos" in model.json)


# ---------------------------------------------------------------- Stage 1: load
def load(paths, frac=1.0, seed=0, clean=False):
    """Read only the columns we need; keep benign and the attack types we model.

    Dropped on purpose: 'ambiguous' (same flow key, conflicting labels), 'heartbleed'
    (one long connection: nothing to split by flow) and 'unmatched' (no flow in the CSV).
    Timestamps and IP addresses are NOT features: they only identify who/when, which a
    switch rule should not memorise. Every attack type (dos, ddos, portscan, bot) is class 1;
    the real type stays in t["label"] so we can report recall per attack type.
    """
    return load_labelled(paths, frac=frac, seed=seed, clean=clean)


# ---------------------------------------------------------------- Stage 2: EDA
def eda(t, y, seed):
    """Exploratory data analysis on a 1M-row sample (enough to see the shape of the data).

    Checking for Class Imbalance
    """
    print(f"\n== EDA ==\nrows: {len(y):,}   benign: {(y == 0).sum():,}   attack: {(y == 1).sum():,}"
          f"   (attack share {y.mean():.1%})")
    print("rows by type:", t["label"].value_counts().to_dict())
    s = t.sample(min(len(t), 1_000_000), random_state=seed)
    ys = y[s.index.to_numpy()]
    for f in ("ttl", "proto", "tcp_flags"):          # few distinct values: show shares
        ct = pd.crosstab(s[f], ys, normalize="columns")
        ct.columns = [CLASSES[c] for c in ct.columns]
        top = ct.max(axis=1).sort_values(ascending=False).head(5).index
        print(f"\n{f}: share of each class's packets with this value (top 5 values)")
        print(ct.loc[top].round(3))
    tt = pd.crosstab(s["ttl"], s["label"].astype(str), normalize="columns")
    print("\nttl: share of each attack TYPE's packets (top 4 values per type)")
    print(tt.loc[tt.max(axis=1).sort_values(ascending=False).head(8).index].round(3))
    for f in ("pkt_len", "sport", "dport", "tcp_win"):   # many values: show quantiles
        q = s.groupby(ys)[f].quantile([.05, .5, .95]).unstack()
        q.index = [CLASSES[c] for c in q.index]
        print(f"\n{f}: 5% / median / 95% by class")
        print(q)


# ---------------------------------------------------------------- Stage 3: preprocessing
def bit_config(features_yaml, bits):
    """Per-feature bit-widths. Swept features get min(bits, native width); others stay native."""
    spec = yaml.safe_load(open(features_yaml))["features"]
    widths = {n: spec[n]["width"] for n in FEATS}
    cfg = {n: min(bits, widths[n]) if spec[n]["sweep"] else widths[n] for n in FEATS}
    return widths, cfg


def quantize(t, widths, cfg, feats):
    """Truncation: keep the top b bits of each w-bit value (value >> (w - b)).

    This is exactly what the switch will do (bit-slicing), so the tree is trained on what
    the switch sees. No scaling or encoding is needed: all features are already integers
    and a decision tree only compares values to thresholds, so it is scale-invariant.
    """
    return np.column_stack([truncate(t[n].to_numpy(np.int32), widths[n], cfg[n]) for n in feats])


# ---------------------------------------------------------------- Stage 4: split
def split_by_flow(flow, val_frac, test_frac, seed):
    """Assign every FLOW (not packet) to train / val / test.

    Packets of one flow are near-copies of each other (same ports, TTL, flags). A random
    packet split would put siblings on both sides and the test score would be inflated.
    """
    rng = np.random.default_rng(seed)
    bucket = rng.random(int(flow.max()) + 1)[flow]      # one random number per flow
    te = bucket >= 1 - test_frac
    va = (bucket >= 1 - test_frac - val_frac) & ~te
    tr = ~(va | te)
    return np.flatnonzero(tr), np.flatnonzero(va), np.flatnonzero(te)


def balanced_sample(idx, y, cap, rng):
    """Up to `cap` random rows per class: 13M rows is overkill and benign outnumbers dos 5:1."""
    parts = []
    for c in (0, 1):
        pool = idx[y[idx] == c]
        parts.append(rng.choice(pool, size=min(cap, len(pool)), replace=False))
    return np.concatenate(parts)


# ---------------------------------------------------------------- helpers: fit / score
def fit_tree(X, y, idx, depth, cap, rng):
    s = balanced_sample(idx, y, cap, rng)
    # class_weight="balanced" corrects any remaining imbalance; random_state makes it repeatable
    return DecisionTreeClassifier(max_depth=depth, class_weight="balanced",
                                  random_state=42).fit(X[s], y[s])


def score(pred, y_true):
    """Macro-F1 = average of the per-class F1 scores."""
    return f1_score(y_true, pred, average="macro", zero_division=0), (pred == y_true).mean()


# ---------------------------------------------------------------- Stage 8: export
def export(tree, feats, i=0):
    """sklearn tree -> model.json node.

    sklearn tests `x <= thr` (thr is a half-integer such as 15.5); the team's format is
    `x < threshold` on integers, so threshold = floor(thr) + 1  (15.5 -> 16).
    """
    if tree.children_left[i] == -1:
        return {"class": CLASSES[int(np.argmax(tree.value[i]))]}
    return {"feature": feats[tree.feature[i]],
            "threshold": int(np.floor(tree.threshold[i])) + 1,
            "left": export(tree, feats, tree.children_left[i]),
            "right": export(tree, feats, tree.children_right[i])}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", nargs="+", help="one or more labelled day files (pooled)")
    ap.add_argument("--features", default="shared/interfaces/features.yaml")
    ap.add_argument("--bits", type=int, default=16, help="cap on bits for swept features")
    ap.add_argument("--depth", type=int, default=None, help="fixed depth (skips tuning)")
    ap.add_argument("--depths", default="2,3,4,5,6,7,8", help="depths to try when tuning")
    ap.add_argument("--tol", type=float, default=0.002,
                    help="pick the smallest depth within this macro-F1 of the best")
    ap.add_argument("--cap", type=int, default=300_000, help="max train rows per class")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--drop", default="", help="comma-separated features to leave out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true",
                    help="drop 'benign' packets of the attacker address 172.16.0.1 (suspect labels)")
    ap.add_argument("--frac", type=float, default=1.0,
                    help="keep this random share of flows per day (e.g. 0.1 for a fast demo run)")
    ap.add_argument("--eda", action="store_true", help="print the EDA and stop")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # Stage 1 + 2
    t, y = load(args.data, args.frac, args.seed, args.clean)
    dataset = dataset_name(args.data) + ("-clean" if args.clean else "")
    if args.eda:
        eda(t, y, args.seed)
        return

    # Stage 3
    widths, cfg = bit_config(args.features, args.bits)
    drop = [f for f in args.drop.split(",") if f]
    feats = [f for f in FEATS if f not in drop]
    print("bit_config:", cfg, "| features used:", feats)
    X = quantize(t, widths, cfg, feats)

    # Stage 4
    tr, va, te = split_by_flow(t["flow_row"].to_numpy(), args.val_frac, args.test_frac, args.seed)
    print(f"rows: {len(y):,}   train {len(tr):,}  val {len(va):,}  test {len(te):,}")

    # Stage 5: baselines
    print("\n== Baselines (validation set) ==")
    f1, acc = score(np.zeros(len(va), dtype=np.int8), y[va])
    print(f"always 'benign':  macro-F1 {f1:.4f}  accuracy {acc:.4f}")
    stump = fit_tree(X, y, tr, 1, args.cap, rng)
    f1, acc = score(stump.predict(X[va]), y[va])
    print(f"one split (depth 1): macro-F1 {f1:.4f}  accuracy {acc:.4f}")

    # Stage 6: tuning -- the only hyperparameter that matters for the switch is depth,
    # because tree size (leaves) becomes table entries. We choose the SMALLEST depth that is
    # within --tol of the best validation macro-F1: a simpler tree = fewer table entries.
    if args.depth:
        chosen = args.depth
    else:
        print("\n== Tuning depth (validation set) ==\ndepth  leaves  macro-F1  accuracy")
        rows = []
        for d in [int(v) for v in args.depths.split(",")]:
            clf = fit_tree(X, y, tr, d, args.cap, rng)
            f1, acc = score(clf.predict(X[va]), y[va])
            rows.append((d, f1))
            print(f"{d:5d}  {clf.get_n_leaves():6d}  {f1:8.4f}  {acc:8.4f}")
        best = max(f for _, f in rows)
        chosen = min(d for d, f in rows if f >= best - args.tol)
        print(f"chosen depth: {chosen}  (smallest within {args.tol} of best {best:.4f})")

    # Stage 7: final model -- refit on train + validation, then touch the TEST set once.
    final = fit_tree(X, y, np.concatenate([tr, va]), chosen, args.cap, rng)
    pred = final.predict(X[te])
    f1, acc = score(pred, y[te])
    print(f"\n== Final model, depth {chosen}, TEST set ==\naccuracy {acc:.4f}   macro-F1 {f1:.4f}")
    print(classification_report(y[te], pred, target_names=CLASSES, digits=4))
    print("confusion matrix [rows=true, cols=pred]:\n", confusion_matrix(y[te], pred))
    kind = t["label"].to_numpy()[te]
    print("recall per attack type (share of that type's test packets flagged as attack):")
    for a in sorted(set(kind) - {"benign"}):
        m = kind == a
        print(f"  {a:10s} {(pred[m] == 1).mean():.4f}   ({m.sum():,} test packets)")
    imp = {n: round(float(v), 3) for n, v in zip(feats, final.feature_importances_) if v > 0}
    print("feature importances:", imp)
    if imp and max(imp.values()) > 0.7:
        print("WARNING: one feature carries most of the decision. Check it is not a shortcut "
              "(see EDA); re-run with --drop to measure how much accuracy it explains.")

    # Stage 8
    model = {"version": 1, "dataset": dataset, "depth": chosen,
             "threshold_rule": "left if value < threshold (quantized integer space)",
             "bit_config": cfg, "tree": export(final.tree_, feats)}
    suffix = (f"_drop-{'-'.join(drop)}" if drop else "") + ("_clean" if args.clean else "")
    days = "" if len(args.data) == 1 else "_" + "-".join(Path(p).stem.split("_")[0] for p in args.data)
    out = args.out or f"ml_training/output/model_b{args.bits}_d{chosen}{suffix}{days}.json"
    json.dump(model, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()