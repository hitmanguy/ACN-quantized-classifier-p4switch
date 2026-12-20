"""Work item 1 — tree parsing.

Reads model.json (Task 1's format, see shared/README.md), validates it against
features.yaml, prunes provably-dead structure, and turns the split thresholds of
every feature into contiguous *ranges* with a short integer index.

Conventions (frozen in shared/README.md, v1):
  * thresholds are integers in the feature's quantized b-bit space;
  * a node goes LEFT if ``value < threshold``, otherwise RIGHT.

So for one feature with sorted distinct thresholds t_1 < ... < t_k the b-bit value
space [0, 2^b - 1] splits into k+1 ranges

    range 0 = [0, t_1 - 1],  range j = [t_j, t_{j+1} - 1],  range k = [t_k, 2^b - 1]

and ``range_index(v) = #{ t_j <= v }``. Every root-to-leaf path constrains each
feature to a contiguous run of these ranges, which is what the decision table
matches on.
"""
from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURES_YAML = REPO_ROOT / "shared" / "interfaces" / "features.yaml"

# Order of the code_<feat> fields in tbl_decision's key (p4_switch/SEAM.md).
FEATURE_ORDER = ["pkt_len", "proto", "sport", "dport", "tcp_flags", "ttl", "tcp_win"]


class ModelError(ValueError):
    """model.json is malformed or inconsistent with features.yaml."""


# --------------------------------------------------------------------------- I/O
def load_features(path=None) -> dict:
    if isinstance(path, dict):
        return path
    with open(path or FEATURES_YAML) as f:
        return yaml.safe_load(f)


def load_model(path_or_dict) -> dict:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    with open(path_or_dict) as f:
        return json.load(f)


def feature_bits(model: dict, features: dict) -> dict[str, int]:
    """Bits per feature: ``bit_config`` overrides features.yaml ``width``."""
    specs = features["features"]
    cfg = model.get("bit_config", {}) or {}
    unknown = set(cfg) - set(specs)
    if unknown:
        raise ModelError(f"bit_config names unknown features: {sorted(unknown)}")
    bits = {}
    for name, spec in specs.items():
        w = int(spec["width"])
        b = int(cfg.get(name, w))
        if not 1 <= b <= w:
            raise ModelError(f"{name}: {b} bits outside 1..{w}")
        if not spec.get("sweep", True) and b != w:
            raise ModelError(f"{name} has sweep:false, must stay at {w} bits (got {b})")
        bits[name] = b
    return bits


# ---------------------------------------------------------------- validation
def _as_int_threshold(t, where):
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise ModelError(f"{where}: threshold {t!r} is not a number")
    if isinstance(t, float):
        if not t.is_integer():
            raise ModelError(f"{where}: threshold {t} is not an integer "
                             "(model.json v1 uses quantized integer thresholds)")
        t = int(t)
    return t


def validate_tree(node, specs: dict, path="tree") -> dict:
    """Return a normalised deep copy (int thresholds); raise ModelError if bad."""
    if not isinstance(node, dict):
        raise ModelError(f"{path}: node is not an object")
    if "class" in node:
        extra = {"feature", "threshold", "left", "right"} & set(node)
        if extra:
            raise ModelError(f"{path}: leaf also has {sorted(extra)}")
        return {"class": node["class"]}
    for k in ("feature", "threshold", "left", "right"):
        if k not in node:
            raise ModelError(f"{path}: internal node missing '{k}'")
    f = node["feature"]
    if f not in specs:
        raise ModelError(f"{path}: unknown feature {f!r}")
    return {
        "feature": f,
        "threshold": _as_int_threshold(node["threshold"], path),
        "left": validate_tree(node["left"], specs, path + ".left"),
        "right": validate_tree(node["right"], specs, path + ".right"),
    }


# ------------------------------------------------------------------- pruning
def prune(node: dict, bits: dict, box: dict | None = None) -> dict:
    """Remove structure that cannot change any decision. Exact, never lossy.

    * a split whose threshold lies outside the values that can reach it
      (incl. thresholds <= 0 or >= 2^b) is replaced by its only live child;
    * two sibling leaves with the same class are merged into one leaf.
    """
    box = box or {}
    if "class" in node:
        return {"class": node["class"]}
    f, t = node["feature"], node["threshold"]
    lo, hi = box.get(f, (0, (1 << bits[f]) - 1))
    if hi < t:                       # every reachable value goes left
        return prune(node["left"], bits, box)
    if lo >= t:                      # every reachable value goes right
        return prune(node["right"], bits, box)
    L = prune(node["left"], bits, {**box, f: (lo, t - 1)})
    R = prune(node["right"], bits, {**box, f: (t, hi)})
    if "class" in L and "class" in R and L["class"] == R["class"]:
        return L
    return {"feature": f, "threshold": t, "left": L, "right": R}


# -------------------------------------------------------------------- ranges
@dataclass(frozen=True)
class FeatureRanges:
    name: str
    bits: int
    thresholds: tuple[int, ...]          # sorted, distinct, all in (0, 2^b)

    @property
    def n_ranges(self) -> int:
        return len(self.thresholds) + 1

    def range_index(self, v: int) -> int:
        return bisect.bisect_right(self.thresholds, v)

    def bounds(self, j: int) -> tuple[int, int]:
        lo = 0 if j == 0 else self.thresholds[j - 1]
        hi = (1 << self.bits) - 1 if j == len(self.thresholds) else self.thresholds[j] - 1
        return lo, hi


def collect_ranges(tree: dict, bits: dict) -> dict[str, FeatureRanges]:
    """Per *used* feature, the ranges induced by its thresholds (pruned tree)."""
    ts: dict[str, set] = {}

    def walk(n):
        if "class" in n:
            return
        ts.setdefault(n["feature"], set()).add(n["threshold"])
        walk(n["left"])
        walk(n["right"])

    walk(tree)
    return {f: FeatureRanges(f, bits[f], tuple(sorted(s))) for f, s in ts.items()}


def leaves(tree: dict, ranges: dict[str, FeatureRanges], bits: dict):
    """Yield (box, class) per leaf; box maps feature -> (first_range, last_range)."""
    def walk(n, vbox):
        if "class" in n:
            rbox = {f: (ranges[f].range_index(lo), ranges[f].range_index(hi))
                    for f, (lo, hi) in vbox.items()}
            yield rbox, n["class"]
            return
        f, t = n["feature"], n["threshold"]
        lo, hi = vbox.get(f, (0, (1 << bits[f]) - 1))
        yield from walk(n["left"], {**vbox, f: (lo, t - 1)})
        yield from walk(n["right"], {**vbox, f: (t, hi)})

    yield from walk(tree, {})


# ------------------------------------------------------------ reference model
def eval_tree(node: dict, x: dict) -> object:
    """Reference semantics of model.json for one quantized sample."""
    while "class" not in node:
        node = node["left"] if x[node["feature"]] < node["threshold"] else node["right"]
    return node["class"]


def eval_tree_np(node: dict, X: dict, n: int):
    """Vectorised eval_tree. X maps feature -> int array of length n."""
    import numpy as np
    out = np.empty(n, dtype=object)

    def walk(nd, idx):
        if idx.size == 0:
            return
        if "class" in nd:
            out[idx] = nd["class"]
            return
        go_left = X[nd["feature"]][idx] < nd["threshold"]
        walk(nd["left"], idx[go_left])
        walk(nd["right"], idx[~go_left])

    walk(node, np.arange(n))
    return out


def tree_classes(tree: dict) -> list:
    out = []

    def walk(n):
        if "class" in n:
            if n["class"] not in out:
                out.append(n["class"])
            return
        walk(n["left"])
        walk(n["right"])

    walk(tree)
    return out


def count_nodes(tree: dict) -> tuple[int, int]:
    """(internal nodes, leaves)."""
    if "class" in tree:
        return 0, 1
    a = count_nodes(tree["left"])
    b = count_nodes(tree["right"])
    return a[0] + b[0] + 1, a[1] + b[1]


def parse(model, features=None):
    """Load + validate + prune. Returns (model, features, bits, original, pruned, ranges)."""
    model = load_model(model)
    features = load_features(features)
    if "tree" not in model:
        raise ModelError("model.json has no 'tree'")
    bits = feature_bits(model, features)
    original = validate_tree(model["tree"], features["features"])
    pruned = prune(original, bits)
    ranges = collect_ranges(pruned, bits)
    return model, features, bits, original, pruned, ranges
