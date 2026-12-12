"""Toy trees for building and testing before Task 1's real models exist.

* ``export_sklearn`` — converts a fitted sklearn DecisionTreeClassifier, trained
  on quantized integer features, into model.json v1. sklearn tests
  ``x <= t`` with float t; on integers that is ``x < floor(t) + 1``.
* ``iris_dataset(bits)`` — Iris, its 4 columns renamed to 4 header features
  (pkt_len, sport, dport, tcp_win: all 16 bits wide in features.yaml) and
  quantized with Task 1's ``clip_scale``.
* ``synthetic_packets(bits)`` — rule-generated header-only packets for the four
  SEAM classes over all seven features, quantized with Task 1's ``truncate``
  (top b bits, which is what the switch does).

These are stand-ins only; no number from them belongs in the final report.
"""
from __future__ import annotations

import math

import numpy as np

from task1.src import quantizer as _q

# task1/src/quantizer.py uses np in clip_scale but never imports numpy.
# Patch the module namespace here instead of editing Task 1's file.
if not hasattr(_q, "np"):
    _q.np = np

from .tree_parse import FEATURE_ORDER, load_features

IRIS_NAMES = ["pkt_len", "sport", "dport", "tcp_win"]


def export_sklearn(clf, feature_names, bit_config: dict, dataset: str, depth=None) -> dict:
    t = clf.tree_
    classes = [c.item() if hasattr(c, "item") else c for c in clf.classes_]

    def node(i):
        if t.children_left[i] == -1:
            return {"class": classes[int(np.argmax(t.value[i][0]))]}
        return {"feature": feature_names[t.feature[i]],
                "threshold": int(math.floor(t.threshold[i])) + 1,
                "left": node(t.children_left[i]), "right": node(t.children_right[i])}

    return {"version": 1, "dataset": dataset,
            "depth": int(depth if depth is not None else clf.get_depth()),
            "threshold_rule": "left if value < threshold (quantized integer space)",
            "bit_config": dict(bit_config), "tree": node(0)}


def sweep_bits(b: int, features=None) -> dict:
    """Uniform b-bit config: sweep features get min(b, width); others stay at width."""
    specs = load_features(features)["features"]
    return {f: (min(b, s["width"]) if s.get("sweep", True) else s["width"])
            for f, s in specs.items()}


def iris_dataset(b: int, seed: int = 0):
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    d = load_iris()
    y = np.array([d.target_names[i] for i in d.target])
    Xtr, Xte, ytr, yte = train_test_split(d.data, y, test_size=0.3, random_state=seed, stratify=y)
    lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
    q = lambda X: np.stack([_q.clip_scale(X[:, i], lo[i], hi[i], b) for i in range(4)], axis=1)
    return q(Xtr), q(Xte), ytr, yte, IRIS_NAMES, {f: b for f in IRIS_NAMES}


def _raw_packets(n: int, rng):
    cls = rng.choice(["benign", "dos", "portscan", "bruteforce"], size=n, p=[.55, .2, .15, .1])
    F = {f: np.zeros(n, dtype=np.int64) for f in FEATURE_ORDER}
    for c in np.unique(cls):
        m = cls == c
        k = int(m.sum())
        if c == "benign":
            proto = rng.choice([6, 17, 1], size=k, p=[.75, .2, .05])
            F["pkt_len"][m] = rng.integers(40, 1500, k)
            F["sport"][m] = rng.integers(1024, 65536, k)
            F["dport"][m] = rng.choice([443, 80, 53, 8080, 3306], size=k)
            F["tcp_flags"][m] = rng.choice([0x10, 0x18, 0x11], size=k)
            F["ttl"][m] = rng.choice([64, 128, 63, 127, 255], size=k)
            F["tcp_win"][m] = rng.integers(8000, 65536, k)
        elif c == "dos":           # SYN flood
            proto = np.full(k, 6)
            F["pkt_len"][m] = rng.integers(40, 64, k)
            F["sport"][m] = rng.integers(0, 65536, k)
            F["dport"][m] = rng.choice([80, 443], size=k)
            F["tcp_flags"][m] = np.where(rng.random(k) < .9, 0x02, 0x10)
            F["ttl"][m] = rng.integers(30, 255, k)
            F["tcp_win"][m] = rng.integers(0, 4096, k)
        elif c == "portscan":
            proto = np.full(k, 6)
            F["pkt_len"][m] = rng.integers(40, 60, k)
            F["sport"][m] = rng.integers(30000, 60000, k)
            F["dport"][m] = rng.integers(1, 10000, k)
            F["tcp_flags"][m] = rng.choice([0x02, 0x29, 0x01, 0x00], size=k)
            F["ttl"][m] = rng.integers(37, 65, k)
            F["tcp_win"][m] = rng.choice([1024, 2048, 3072, 4096], size=k)
        else:                      # ssh / ftp brute force
            proto = np.full(k, 6)
            F["pkt_len"][m] = rng.integers(60, 400, k)
            F["sport"][m] = rng.integers(32768, 61000, k)
            F["dport"][m] = rng.choice([22, 21], size=k)
            F["tcp_flags"][m] = rng.choice([0x18, 0x10], size=k)
            F["ttl"][m] = rng.choice([64, 63, 62], size=k)
            F["tcp_win"][m] = rng.integers(200, 3000, k)
        F["proto"][m] = proto
    # absent fields -> features.yaml defaults (0)
    udp, icmp = F["proto"] == 17, F["proto"] == 1
    for f in ("tcp_flags", "tcp_win"):
        F[f][udp | icmp] = 0
    for f in ("sport", "dport"):
        F[f][icmp] = 0
    return F, cls


def synthetic_packets(b: int, n: int = 6000, seed: int = 0, features=None):
    specs = load_features(features)["features"]
    cfg = sweep_bits(b, features)
    rng = np.random.default_rng(seed)
    F, y = _raw_packets(n, rng)
    X = np.stack([_q.truncate(F[f], specs[f]["width"], cfg[f]) for f in FEATURE_ORDER], axis=1)
    cut = int(0.7 * n)
    return X[:cut], X[cut:], y[:cut], y[cut:], list(FEATURE_ORDER), cfg


def train(dataset: str, b: int, depth: int, seed: int = 0):
    """Train one toy tree. Returns (clf, model_json, Xtr, Xte, ytr, yte, names)."""
    from sklearn.tree import DecisionTreeClassifier
    Xtr, Xte, ytr, yte, names, cfg = (iris_dataset if dataset == "iris" else synthetic_packets)(b, seed=seed)
    clf = DecisionTreeClassifier(max_depth=depth, random_state=seed, class_weight="balanced")
    clf.fit(Xtr, ytr)
    model = export_sklearn(clf, names, cfg, f"toy-{dataset}", depth)
    return clf, model, Xtr, Xte, ytr, yte, names
