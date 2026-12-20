# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""oracle.py -- the accuracy oracle Task 4 calls.

    evaluate(bit_config) -> macro-F1   (accuracy is available with metric="accuracy")

Trains a depth-limited decision tree on features truncated to the given per-feature
bit-widths and scores it on held-out FLOWS (same flow-level split as tree.py).

ONE-TIME SETUP (reads the big labelled Parquet, takes a couple of minutes):
    python3 ml_training/src/oracle.py build ml_training/output/wed_labelled.parquet [ml_training/output/fri_labelled.parquet ...] [--frac 0.1] [--clean] [--out file.npz]
Several day files are pooled (see data.py); the split is the same flow-level split as tree.py.
This writes a small cache (ml_training/output/oracle_cache.npz: ~600k balanced training packets and
1M test packets, raw un-quantized values). After that every call takes a few seconds.

Use another cache without editing code:  ORACLE_CACHE=ml_training/output/oracle_cache_clean.npz python3 ...

USE FROM ANOTHER FOLDER (repo root on the path):
    from ml_training.src.oracle import evaluate, evaluate_full
    evaluate({"pkt_len": 8, "dport": 16})          # macro-F1; features not listed keep their native width
    evaluate({"pkt_len": 8}, metric="accuracy")    # plain accuracy: misleading on imbalanced traffic
    evaluate_full({"pkt_len": 8}, drop=(), depth=5)  # accuracy, macro_f1, leaves, ...

DEFAULTS reflect the team decision: the main model leaves out ttl and sport (they fingerprint the
attacker machine), depth 8 (chosen on the validation set). Change DEFAULT_DROP / DEFAULT_DEPTH
or pass drop= / depth= per call.
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

try:                                    # imported as ml_training.src.oracle from another folder
    from .data import load_labelled
    from .quantizer import truncate
except ImportError:                     # run as a script from ml_training/src
    from data import load_labelled
    from quantizer import truncate

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("ORACLE_CACHE") or ROOT / "ml_training" / "output" / "oracle_cache.npz")
FEATURES_YAML = ROOT / "shared" / "interfaces" / "features.yaml"
FEATS = ["pkt_len", "proto", "sport", "dport", "tcp_flags", "ttl", "tcp_win"]
CLASSES = ["benign", "dos"]
DEFAULT_DROP = ("ttl", "sport")
DEFAULT_DEPTH = 8


# ------------------------------------------------------------------ one-time cache build
def build(parquet, out=None, seed=0, cap=300_000, test_rows=1_000_000, test_frac=0.2, frac=1.0, clean=False):
    """Same data and flow split as tree.py (same seed, same rule), saved as a small .npz.
    `parquet` is one labelled day file or a list of them."""
    out = Path(out or CACHE)
    t, y = load_labelled(parquet, frac=frac, seed=seed, clean=clean)
    X = np.column_stack([t[n].to_numpy(np.int32) for n in FEATS])
    flow = t["flow_row"].to_numpy()
    # identical to tree.split_by_flow: one random number per flow, top test_frac goes to test
    bucket = np.random.default_rng(seed).random(int(flow.max()) + 1)[flow]
    is_test = bucket >= 1 - test_frac
    rng = np.random.default_rng(seed + 1)
    train = np.flatnonzero(~is_test)               # train + validation flows (as tree.py's final fit)
    tr = np.concatenate([rng.choice(train[y[train] == c], size=min(cap, int((y[train] == c).sum())),
                                    replace=False) for c in (0, 1)])
    te = np.flatnonzero(is_test)
    te = rng.choice(te, size=min(test_rows, len(te)), replace=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    kind = t["label"].astype(str).to_numpy()
    np.savez_compressed(out, Xtr=X[tr], ytr=y[tr], Xte=X[te], yte=y[te], tte=kind[te].astype("U10"))
    print(f"wrote {out}: train {len(tr):,} rows, test {len(te):,} rows (attack {int(y[te].sum()):,})")
    print("test rows by type:", dict(zip(*np.unique(kind[te], return_counts=True))))


# ------------------------------------------------------------------ helpers
@lru_cache(maxsize=1)
def _cache():
    if not CACHE.exists():
        sys.exit(f"{CACHE} not found. Build it once: python3 ml_training/src/oracle.py build <labelled.parquet>")
    return dict(np.load(CACHE))


@lru_cache(maxsize=1)
def _spec():
    return yaml.safe_load(open(FEATURES_YAML))["features"]


def _bits(bit_config):
    """Per-feature bits: unlisted features keep native width; capped at native width;
    features with sweep: false (tcp_flags) always stay at native width."""
    spec, out = _spec(), {}
    for n in FEATS:
        w = spec[n]["width"]
        b = (bit_config or {}).get(n, w)
        out[n] = min(max(int(b), 0), w) if spec[n]["sweep"] else w
    return out


# ------------------------------------------------------------------ the oracle
def evaluate_full(bit_config=None, drop=DEFAULT_DROP, depth=DEFAULT_DEPTH, shuffle_test=()):
    """Train on the cached training packets, score on the cached test packets.

    bit_config   {feature: bits}; missing features keep native width (0 bits = feature useless)
    drop         features left out of the model
    depth        max tree depth
    shuffle_test features whose values are randomly permuted in the TEST set only. This breaks
                 the link between the feature and the label (e.g. a randomized TTL) while keeping
                 its value distribution: a model that relied on that feature collapses.
    """
    c, spec, bits = _cache(), _spec(), _bits(bit_config)
    idx = [i for i, n in enumerate(FEATS) if n not in drop]

    def quantize(X):
        return np.column_stack([truncate(X[:, i], spec[FEATS[i]]["width"], bits[FEATS[i]]) for i in idx])

    Xte = c["Xte"]
    if shuffle_test:
        Xte, rng = Xte.copy(), np.random.default_rng(123)
        for n in shuffle_test:
            j = FEATS.index(n)
            Xte[:, j] = rng.permutation(Xte[:, j])
    clf = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=0)
    clf.fit(quantize(c["Xtr"]), c["ytr"])
    pred, yte = clf.predict(quantize(Xte)), c["yte"]
    recall = {}
    if "tte" in c:                      # per attack type: share of its test packets flagged as attack
        for a in sorted(set(c["tte"].tolist()) - {"benign"}):
            recall[a] = round(float((pred[c["tte"] == a] == 1).mean()), 5)
    return {"accuracy": float((pred == yte).mean()), "recall": recall,
            "macro_f1": float(f1_score(yte, pred, average="macro")),
            "leaves": int(clf.get_n_leaves()), "depth": depth, "bits": bits, "drop": list(drop)}


def evaluate(bit_config=None, metric="macro_f1", **kwargs):
    """The function Task 4 calls: bit_config -> macro-F1 (the default).

    Macro-F1 is the headline because benign traffic is about 88% of the test packets: a model that
    always says "benign" already has about 0.88 accuracy but only about 0.45 macro-F1.
    Pass metric="accuracy" if you really want accuracy."""
    return evaluate_full(bit_config, **kwargs)[metric]


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        args = sys.argv[2:]
        frac, clean, out = 1.0, False, None
        if "--frac" in args:                       # e.g. build a.parquet b.parquet --frac 0.1
            i = args.index("--frac")
            frac = float(args[i + 1])
            args = args[:i] + args[i + 2:]
        if "--out" in args:                        # e.g. --out ml_training/output/oracle_cache_clean.npz
            i = args.index("--out")
            out = args[i + 1]
            args = args[:i] + args[i + 2:]
        if "--clean" in args:                      # drop suspect 'benign' packets of 172.16.0.1
            clean = True
            args.remove("--clean")
        build(args if len(args) > 1 else args[0], out=out, frac=frac, clean=clean)
    else:
        for cfg in ({}, {"pkt_len": 8}, {f: 4 for f in FEATS}):
            r = evaluate_full(cfg)
            print(cfg, "->", {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()
                              if k in ("accuracy", "macro_f1", "leaves")})