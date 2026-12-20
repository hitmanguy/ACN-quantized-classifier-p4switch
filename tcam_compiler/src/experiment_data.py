"""Datasets and trainers for Task 3 experiments (allocator, savings).

Task 1's ``oracle.evaluate(bit_config)`` returns accuracy only. Task 3 also needs
the *tree* behind each accuracy (to count table entries), so the trainer here
returns both. It reads the same cache file as Task 1's oracle
(``ml_training/output/oracle_cache.npz``: Xtr, ytr, Xte, yte, raw un-quantized values,
columns in features.yaml order) and trains the same way: truncate to b bits,
balanced depth-limited tree, score on held-out flows.

    ds = load_cache("ml_training/output/oracle_cache.npz")
    trainer = make_trainer(ds, drop=("ttl", "sport"), depth=8)
    r = trainer({"pkt_len": 8, "dport": 8, "tcp_win": 12, "proto": 8, "tcp_flags": 8})
    r["model"], r["accuracy"], r["macro_f1"], r["leaves"]

``hard_synthetic`` is a stand-in with overlapping classes so accuracy actually
depends on bits. Numbers from it are for testing the tools, not for the report.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import f1_score

from ml_training.src.quantizer import truncate

from .aligned_tree import fit_aligned_tree, predict
from .toy import export_sklearn
from .tree_parse import FEATURE_ORDER, load_features

CLASS_NAMES = ("benign", "dos")


@dataclass
class Dataset:
    Xtr: np.ndarray                 # raw values, columns in FEATURE_ORDER
    ytr: np.ndarray                 # 0 = benign, 1 = attack
    Xte: np.ndarray
    yte: np.ndarray
    widths: dict = field(default_factory=dict)
    name: str = "dataset"


def feature_specs(features=None) -> dict:
    return load_features(features)["features"]


def native_widths(features=None) -> dict:
    return {f: s["width"] for f, s in feature_specs(features).items()}


def sweepable(features=None) -> list[str]:
    return [f for f in FEATURE_ORDER if feature_specs(features)[f].get("sweep", True)]


def load_cache(path, name=None) -> Dataset:
    c = np.load(path)
    return Dataset(c["Xtr"].astype(np.int64), c["ytr"].astype(int), c["Xte"].astype(np.int64),
                   c["yte"].astype(int), native_widths(), name or f"cache:{path}")


def hard_synthetic(n: int = 60000, seed: int = 0, attack_share: float = 0.35,
                   test_share: float = 0.3) -> Dataset:
    """Header-only packets where benign and attack overlap in every feature."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < attack_share).astype(int)
    a = y == 1
    nb, na = int((~a).sum()), int(a.sum())
    F = {f: np.zeros(n, dtype=np.int64) for f in FEATURE_ORDER}

    def put(f, mask, vals):
        F[f][mask] = vals

    put("proto", ~a, rng.choice([6, 17, 1], nb, p=[.78, .19, .03]))
    put("proto", a, rng.choice([6, 17, 1], na, p=[.90, .07, .03]))
    # packet length: acks are tiny in both classes, bulk differs
    small = rng.normal(52, 8, nb)
    big = rng.lognormal(6.4, .6, nb)
    put("pkt_len", ~a, np.where(rng.random(nb) < .40, small, big))
    small = rng.normal(60, 10, na)
    big = rng.uniform(100, 1400, na)
    put("pkt_len", a, np.where(rng.random(na) < .65, small, big))
    # window
    put("tcp_win", ~a, np.where(rng.random(nb) < .7, rng.uniform(8192, 65535, nb), rng.normal(4096, 1500, nb)))
    put("tcp_win", a, np.where(rng.random(na) < .75, rng.normal(1024, 600, na), rng.uniform(0, 65535, na)))
    # ports
    common = np.array([80, 443, 53, 22, 8080, 3306, 25, 110])
    put("dport", ~a, np.where(rng.random(nb) < .75, rng.choice(common, nb), rng.uniform(1024, 65535, nb)))
    put("dport", a, np.where(rng.random(na) < .55, rng.choice([80, 443], na), rng.uniform(1, 10000, na)))
    put("sport", ~a, rng.uniform(32768, 61000, nb))
    put("sport", a, rng.uniform(1024, 65535, na))
    # ttl, flags
    put("ttl", ~a, rng.choice([64, 128, 63, 127, 255], nb, p=[.4, .3, .1, .1, .1]))
    put("ttl", a, np.where(rng.random(na) < .5, rng.choice([64, 128], na), rng.uniform(30, 255, na)))
    put("tcp_flags", ~a, rng.choice([0x10, 0x18, 0x11, 0x02], nb, p=[.5, .35, .1, .05]))
    put("tcp_flags", a, rng.choice([0x02, 0x10, 0x04], na, p=[.6, .3, .1]))

    udp, icmp = F["proto"] == 17, F["proto"] == 1
    for f in ("tcp_flags", "tcp_win"):
        F[f][udp | icmp] = 0
    for f in ("sport", "dport"):
        F[f][icmp] = 0
    w = native_widths()
    X = np.stack([np.clip(F[f].astype(np.int64), 0, (1 << w[f]) - 1) for f in FEATURE_ORDER], axis=1)
    cut = int((1 - test_share) * n)
    return Dataset(X[:cut], y[:cut], X[cut:], y[cut:], w, f"hard-synthetic(seed={seed})")


def quantize(X, names, bit_config, widths) -> np.ndarray:
    """Keep the top b bits of each column (what the switch does)."""
    cols = [truncate(X[:, FEATURE_ORDER.index(f)], widths[f], int(bit_config[f])) for f in names]
    return np.column_stack(cols)


def make_trainer(ds: Dataset, *, drop=(), depth: int = 8, tree: str = "sklearn", k=0,
                 class_names=CLASS_NAMES, min_samples_leaf: int = 1):
    """Return ``trainer(bit_config) -> dict(model, accuracy, macro_f1, leaves)``.

    Features in ``drop`` are left out of the model. Features missing from
    ``bit_config`` keep their native width; ``sweep: false`` features always do.
    ``tree="aligned"`` trains the prefix-aligned tree with alignment ``k``.
    """
    from sklearn.tree import DecisionTreeClassifier
    specs = feature_specs()
    names = [f for f in FEATURE_ORDER if f not in set(drop)]
    cn = np.array(class_names, dtype=object)
    yte_names = cn[ds.yte]

    def trainer(bit_config=None) -> dict:
        cfg = {}
        for f in names:
            b = (bit_config or {}).get(f, ds.widths[f])
            cfg[f] = ds.widths[f] if not specs[f].get("sweep", True) else int(min(max(b, 1), ds.widths[f]))
        Xq = quantize(ds.Xtr, names, cfg, ds.widths)
        Xt = quantize(ds.Xte, names, cfg, ds.widths)
        if tree == "aligned":
            model = fit_aligned_tree(Xq, ds.ytr, names, cfg, depth, k=k, class_names=list(class_names),
                                     min_samples_leaf=min_samples_leaf, dataset=ds.name)
        else:
            clf = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=0,
                                         min_samples_leaf=min_samples_leaf).fit(Xq, ds.ytr)
            model = export_sklearn(clf, names, cfg, ds.name, depth)
            model["tree"] = _relabel(model["tree"], class_names)
        pred = predict(model, Xt, names)
        return {"model": model, "bit_config": cfg,
                "accuracy": float((pred == yte_names).mean()),
                "macro_f1": float(f1_score(yte_names, pred, average="macro")),
                "leaves": _leaves(model["tree"])}

    trainer.names, trainer.widths, trainer.sweep = names, ds.widths, [f for f in names if specs[f].get("sweep", True)]
    return trainer


def _relabel(node, class_names):
    """export_sklearn names leaves by the integer label; swap in the class names."""
    if "class" in node:
        return {"class": class_names[int(node["class"])]}
    return {"feature": node["feature"], "threshold": node["threshold"],
            "left": _relabel(node["left"], class_names), "right": _relabel(node["right"], class_names)}


def _leaves(node) -> int:
    return 1 if "class" in node else _leaves(node["left"]) + _leaves(node["right"])
