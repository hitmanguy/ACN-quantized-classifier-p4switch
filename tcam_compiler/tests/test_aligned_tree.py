"""Prefix-aligned trainer: alignment, optimality, equivalence, and the compiler proof."""
import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from tcam_compiler.src.aligned_tree import fit_aligned_tree, predict, resolve_k, thresholds
from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.experiment_data import hard_synthetic, make_trainer, quantize
from tcam_compiler.src.verify import prove

NAMES = ["pkt_len", "dport", "tcp_win"]
CFG = {"pkt_len": 16, "dport": 16, "tcp_win": 16}


@pytest.fixture(scope="module")
def data():
    ds = hard_synthetic(n=12000, seed=3)
    cols = [["pkt_len", "proto", "sport", "dport", "tcp_flags", "ttl", "tcp_win"].index(f) for f in NAMES]
    return ds.Xtr[:, cols], ds.ytr, ds.Xte[:, cols], ds.yte


def test_resolve_k_caps_at_bits_minus_one():
    assert resolve_k(20, ["a"], {"a": 4}) == {"a": 3}
    assert resolve_k({"a": 2}, ["a", "b"], {"a": 8, "b": 8}) == {"a": 2, "b": 0}


@pytest.mark.parametrize("k", [0, 1, 3, 6])
def test_every_threshold_is_a_multiple_of_2k(data, k):
    Xtr, ytr, _, _ = data
    m = fit_aligned_tree(Xtr, ytr, NAMES, CFG, 7, k=k)
    ts = thresholds(m)
    assert ts, "tree should split"
    assert all(t % (1 << k) == 0 and 0 < t < 65536 for v in ts.values() for t in v)


def test_per_feature_alignment(data):
    Xtr, ytr, _, _ = data
    kmap = {"pkt_len": 0, "dport": 5, "tcp_win": 9}
    m = fit_aligned_tree(Xtr, ytr, NAMES, CFG, 7, k=kmap)
    for f, v in thresholds(m).items():
        assert all(t % (1 << kmap[f]) == 0 for t in v), f
    assert m["alignment"] == kmap


def _weighted_gini(y, w, mask):
    out = 0.0
    for part in (mask, ~mask):
        tot = w[part].sum()
        if tot > 0:
            cw = np.array([w[part & (y == c)].sum() for c in (0, 1)])
            out += tot - (cw ** 2).sum() / tot
    return out


@pytest.mark.parametrize("k", [0, 3])
def test_root_split_is_the_best_allowed_split(k):
    rng = np.random.default_rng(k)
    X = rng.integers(0, 256, size=(400, 2))
    y = ((X[:, 0] > 100) ^ (rng.random(400) < .15)).astype(int)
    m = fit_aligned_tree(X, y, ["a", "b"], {"a": 8, "b": 8}, 1, k=k, class_weight=None)
    w = np.ones(400)
    best = min(((_weighted_gini(y, w, X[:, j] < t), j, t) for j in range(2) for t in range(1 << k, 256, 1 << k)))
    got = _weighted_gini(y, w, X[:, ["a", "b"].index(m["tree"]["feature"])] < m["tree"]["threshold"])
    assert got == pytest.approx(best[0])


@pytest.mark.parametrize("k", [0, 2, 4])
def test_matches_sklearn_trained_on_truncated_features(data, k):
    Xtr, ytr, Xte, yte = data
    names_cn = ["benign", "dos"]
    m = fit_aligned_tree(Xtr, ytr, NAMES, CFG, 6, k=k, class_names=names_cn)
    acc = (predict(m, Xte, NAMES) == np.array(names_cn, dtype=object)[yte]).mean()
    clf = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=0).fit(Xtr >> k, ytr)
    assert abs(acc - (clf.predict(Xte >> k) == yte).mean()) < 0.01


@pytest.mark.parametrize("k", [0, 4])
def test_aligned_tree_compiles_and_proves(data, k):
    Xtr, ytr, _, _ = data
    m = fit_aligned_tree(Xtr, ytr, NAMES, CFG, 5, k=k, class_names=["benign", "dos"])
    tables = compile_model(m)
    assert prove(m, tables)["passed"]


def test_depth_limit_and_labels(data):
    Xtr, ytr, Xte, _ = data
    m = fit_aligned_tree(Xtr, ytr, NAMES, CFG, 3, class_names=["benign", "dos"])
    assert m["depth"] <= 3
    assert set(predict(m, Xte, NAMES)) <= {"benign", "dos"}


def test_rejects_values_outside_bit_range():
    with pytest.raises(ValueError):
        fit_aligned_tree(np.array([[300], [1]]), np.array([0, 1]), ["a"], {"a": 8}, 2)


def test_trainer_aligned_vs_normal_both_compile():
    ds = hard_synthetic(n=8000, seed=5)
    for tree in ("sklearn", "aligned"):
        tr = make_trainer(ds, drop=("ttl", "sport"), depth=5, tree=tree, k=2)
        r = tr({f: 8 for f in tr.sweep})
        assert 0.5 < r["accuracy"] <= 1 and prove(r["model"], compile_model(r["model"]))["passed"]


def test_quantize_keeps_top_bits():
    ds = hard_synthetic(n=500, seed=1)
    q = quantize(ds.Xtr, ["pkt_len"], {"pkt_len": 4}, ds.widths)
    assert (q[:, 0] == ds.Xtr[:, 0] >> 12).all()
