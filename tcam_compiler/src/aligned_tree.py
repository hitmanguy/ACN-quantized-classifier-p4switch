"""Prefix-aligned decision-tree trainer.

A normal tree may split at any value, e.g. ``pkt_len < 1337``. In a TCAM that
threshold costs several prefix entries. If every threshold is a multiple of
2^k, the low k bits of every feature-table entry are wildcards and one range
costs at most (b - k) prefixes.

This is a CART trainer whose split search only considers thresholds that are
multiples of 2^k. ``k`` is a single int or a per-feature dict, so a feature that
needs fine thresholds (k=0) and one that does not (k=6) can live in one tree.

    model = fit_aligned_tree(X, y, names, bit_config, depth=8, k={"dport": 4})

``X`` is an (n, f) integer array that is already quantized to ``bit_config``
bits (same as what the switch sees); column i is feature ``names[i]``. The
result is a model.json dict (version 1) that ``tcam_compiler.src.compile`` takes as is.

Split rule matches the rest of the repo: left if ``value < threshold``.

Note: with the same k on every feature this is the same search as training a
normal tree on ``x >> k`` and scaling the thresholds back, so uniform alignment
is equivalent to truncating k more bits. The extra freedom here is per-feature k.
"""
from __future__ import annotations

import numpy as np

from .tree_parse import eval_tree_np


def resolve_k(k, names, bit_config) -> dict:
    """Per-feature alignment, capped at b-1 so every feature keeps one split point."""
    out = {}
    for f in names:
        kf = k.get(f, 0) if isinstance(k, dict) else k
        out[f] = max(0, min(int(kf), max(int(bit_config[f]) - 1, 0)))
    return out


def _label_names(classes, class_names):
    names = []
    for c in classes:
        if class_names is not None:
            names.append(class_names[int(c)])
        else:
            names.append(c.item() if hasattr(c, "item") else c)
    return names


def _collapse(node):
    """Merge a split whose two children are leaves of the same class."""
    if "class" in node:
        return node
    node["left"], node["right"] = _collapse(node["left"]), _collapse(node["right"])
    if "class" in node["left"] and "class" in node["right"] \
            and node["left"]["class"] == node["right"]["class"]:
        return {"class": node["left"]["class"]}
    return node


def _depth(node):
    return 0 if "class" in node else 1 + max(_depth(node["left"]), _depth(node["right"]))


def fit_aligned_tree(X, y, names, bit_config, depth, k=0, *, class_weight="balanced",
                     class_names=None, min_samples_leaf=1, min_gain=1e-12,
                     sample_weight=None, dataset="aligned") -> dict:
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise ValueError("X must be (n_samples, len(names))")
    X = X.astype(np.int64, copy=False)
    n = X.shape[0]
    kmap = resolve_k(k, names, bit_config)

    for j, f in enumerate(names):
        b = int(bit_config[f])
        if n and (X[:, j].min() < 0 or X[:, j].max() >= (1 << b)):
            raise ValueError(f"feature {f}: values outside [0, 2^{b})")

    classes, yi = np.unique(np.asarray(y), return_inverse=True)
    K = len(classes)
    labels = _label_names(classes, class_names)

    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float).copy()
    if class_weight == "balanced":
        cnt = np.bincount(yi, minlength=K).astype(float)
        w = w * (n / (K * np.maximum(cnt, 1)))[yi]

    # a threshold at t * 2^k is the boundary between bin t-1 and bin t of x >> k
    G = [X[:, j] >> kmap[f] for j, f in enumerate(names)]
    nbins = [1 << (int(bit_config[f]) - kmap[f]) for f in names]

    def build(idx, d):
        ysub, wsub = yi[idx], w[idx]
        yw = np.bincount(ysub, weights=wsub, minlength=K)
        total = yw.sum()
        leaf = {"class": labels[int(np.argmax(yw))]}
        if d >= depth or (yw > 0).sum() <= 1 or len(idx) < 2 * min_samples_leaf or total <= 0:
            return leaf
        parent = total - (yw ** 2).sum() / total

        best_gain, best = 0.0, None
        for j, f in enumerate(names):
            nb = nbins[j]
            if nb < 2:
                continue
            g = G[j][idx]
            H = np.bincount(ysub * nb + g, weights=wsub, minlength=K * nb).reshape(K, nb)
            L = np.cumsum(H, axis=1)[:, :-1]            # class weight left of threshold t = col + 1
            R = np.maximum(yw[:, None] - L, 0.0)
            nL, nR = L.sum(axis=0), R.sum(axis=0)
            cL = np.cumsum(np.bincount(g, minlength=nb))[:-1]
            ok = (nL > 0) & (nR > 0) & (cL >= min_samples_leaf) & (len(idx) - cL >= min_samples_leaf)
            if not ok.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                imp = (nL - (L ** 2).sum(axis=0) / nL) + (nR - (R ** 2).sum(axis=0) / nR)
            imp = np.where(ok, imp, np.inf)
            c = int(np.argmin(imp))
            gain = parent - imp[c]
            if gain > best_gain + 1e-12:
                best_gain, best = gain, (j, c + 1)
        if best is None or best_gain <= min_gain * total:
            return leaf
        j, tb = best
        left = G[j][idx] < tb
        return {"feature": names[j], "threshold": int(tb) << kmap[names[j]],
                "left": build(idx[left], d + 1), "right": build(idx[~left], d + 1)}

    tree = _collapse(build(np.arange(n), 0))
    return {"version": 1, "dataset": dataset, "depth": _depth(tree),
            "threshold_rule": "left if value < threshold (quantized integer space)",
            "bit_config": {f: int(bit_config[f]) for f in names},
            "alignment": dict(kmap), "tree": tree}


def predict(model: dict, X, names):
    """Class names for each row of X, evaluated straight on the tree."""
    X = np.asarray(X)
    return eval_tree_np(model["tree"], {f: X[:, i] for i, f in enumerate(names)}, len(X))


def thresholds(model: dict) -> dict[str, list[int]]:
    """Every threshold used per feature (for alignment checks)."""
    out: dict[str, list[int]] = {}

    def walk(n):
        if "class" in n:
            return
        out.setdefault(n["feature"], []).append(n["threshold"])
        walk(n["left"])
        walk(n["right"])

    walk(model["tree"])
    return out
