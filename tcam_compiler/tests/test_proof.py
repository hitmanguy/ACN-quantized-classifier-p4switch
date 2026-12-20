"""Correctness proof (P1-P4 in tcam_compiler/src/verify.py) on many trees, plus checks
that the proof actually fails when the tables are wrong."""
import copy
import json
from pathlib import Path

import pytest

from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.emulator import AmbiguityError, Emulator
from tcam_compiler.src.tree_parse import ModelError, eval_tree, parse
from tcam_compiler.src.verify import prove

from helpers import random_model

ROOT = Path(__file__).resolve().parents[2]
STUB = ROOT / "shared" / "interfaces" / "model.json"


def test_stub_model_compiles_and_proves():
    t = compile_model(STUB)
    p = prove(STUB, t)
    assert p["passed"], p
    assert p["checks"]["P4_brute_force_all_inputs"]["inputs"] == 1 << 16


@pytest.mark.parametrize("b", [16, 8, 6, 4])
@pytest.mark.parametrize("depth", [1, 3, 5, 8])
@pytest.mark.parametrize("optimize", [True, False])
def test_random_trees_prove(b, depth, optimize):
    for seed in range(12):
        m = random_model(seed * 31 + depth, b, depth)
        t = compile_model(m, optimize=optimize)
        p = prove(m, t)
        assert p["passed"], (seed, json.dumps(p)[:800])
        assert p["exhaustive"]


@pytest.mark.parametrize("b", [4, 6])
def test_small_widths_brute_force_every_input(b):
    """For small bit-widths the whole input space is enumerated (P4 not skipped)."""
    ran = 0
    for seed in range(20):
        m = random_model(seed, b, 6, n_feats=2 if b == 6 else 3)
        p = prove(m, compile_model(m))
        assert p["passed"]
        ran += not p["checks"]["P4_brute_force_all_inputs"].get("skipped", False)
    assert ran == 20


def test_binary_encoding_fallback_many_thresholds():
    # 15 distinct thresholds on one feature -> more than 8 -> binary codes
    def chain(i):
        if i == 15:
            return {"class": "dos"}
        return {"feature": "pkt_len", "threshold": 100 * (i + 1),
                "left": {"class": ["benign", "portscan"][i % 2]}, "right": chain(i + 1)}
    m = {"version": 1, "bit_config": {"pkt_len": 16}, "tree": chain(0)}
    t = compile_model(m)
    assert t["ranges"]["pkt_len"]["encoding"] == "binary"
    assert prove(m, t)["passed"]
    t2 = compile_model(m, force_encoding="binary")
    assert prove(m, t2)["passed"]


def test_single_leaf_tree():
    m = {"version": 1, "bit_config": {}, "tree": {"class": "benign"}}
    t = compile_model(m)
    assert prove(m, t)["passed"]
    assert Emulator(t).classify({"pkt_len": 1234}) == "benign"


def test_scalar_and_vector_emulator_agree():
    m = random_model(7, 8, 6)
    t = compile_model(m)
    emu = Emulator(t)
    import numpy as np
    rng = np.random.default_rng(0)
    _, _, bits, original, _, _ = parse(m)
    X = {f: rng.integers(0, 1 << bits[f], 500) for f in bits}
    vec = emu.classify_np(X, 500)
    for i in range(500):
        x = {f: int(X[f][i]) for f in X}
        assert emu.classify(x) == vec[i] == eval_tree(original, x)


# ---------------------------------------------------- the proof must be able to fail
def _model():
    from tcam_compiler.src.toy import train
    return train("synthetic", 8, 6)[1]


def test_proof_detects_wrong_feature_code():
    m = _model()
    t = compile_model(m)
    t2 = copy.deepcopy(t)
    tbl = next(x for x in t2["tables"] if x["entries"] and x["name"] != "tbl_decision"
               and x["match_type"] == "ternary" and len(x["entries"]) > 1)
    tbl["entries"][0]["params"]["code"] ^= 1
    p = prove(m, t2)
    assert not p["passed"]
    assert not p["checks"]["P2_feature_tables_all_values"]["ok"]


def test_proof_detects_wrong_decision_class():
    m = _model()
    t = compile_model(m)
    t2 = copy.deepcopy(t)
    dec = next(x for x in t2["tables"] if x["name"] == "tbl_decision")
    e = dec["entries"][0]
    others = [v for v in t2["class_ids"].values() if v != e["params"]["class_id"]]
    e["params"]["class_id"] = others[0]
    assert not prove(m, t2)["passed"]


def test_proof_detects_dropped_entry():
    m = _model()
    t = compile_model(m)
    t2 = copy.deepcopy(t)
    dec = next(x for x in t2["tables"] if x["name"] == "tbl_decision")
    dec["entries"].pop(0)
    p = prove(m, t2)
    assert not p["passed"]
    assert not p["checks"]["P3_all_leaves_all_codes"]["ok"]


def test_proof_detects_priority_collision():
    m = _model()
    t2 = copy.deepcopy(compile_model(m))
    dec = next(x for x in t2["tables"] if x["name"] == "tbl_decision")
    dec["entries"][-1]["priority"] = dec["entries"][0]["priority"]   # catch-all now ties
    p = prove(m, t2)
    assert not p["passed"]
    assert not p["checks"]["P1_static_priorities"]["ok"]
    with pytest.raises(AmbiguityError):
        _scan_all(t2)


def _scan_all(t):
    """Feed every code combination the decision table can see; must hit the tie."""
    import math
    import numpy as np
    from tcam_compiler.src.verify import _grid
    codes = {f: np.array(r["codes"]) for f, r in t["ranges"].items()}
    Emulator(t).decision_np(_grid(codes, math.prod(len(v) for v in codes.values())))


# ------------------------------------------------------------------ input checks
def test_rejects_bad_models():
    with pytest.raises(ModelError):
        compile_model({"bit_config": {"nope": 4}, "tree": {"class": "a"}})
    with pytest.raises(ModelError):
        compile_model({"bit_config": {"tcp_flags": 4}, "tree": {"class": "a"}})   # sweep:false
    with pytest.raises(ModelError):
        compile_model({"bit_config": {"ttl": 9}, "tree": {"class": "a"}})         # > width
    with pytest.raises(ModelError):
        compile_model({"tree": {"feature": "ttl", "threshold": 2.5,
                                "left": {"class": "a"}, "right": {"class": "b"}}})
    with pytest.raises(ModelError):
        compile_model({"tree": {"feature": "ttl", "threshold": 2, "left": {"class": "a"}}})


def test_pruning_removes_dead_and_merges_same_class():
    m = {"bit_config": {"ttl": 4}, "tree": {
        "feature": "ttl", "threshold": 8,
        "left": {"feature": "ttl", "threshold": 12,          # always left here (ttl < 8)
                 "left": {"class": "benign"}, "right": {"class": "dos"}},
        "right": {"feature": "pkt_len", "threshold": 99,
                  "left": {"class": "dos"}, "right": {"class": "dos"}}}}
    _, _, _, _, pruned, ranges = parse(m)
    assert pruned == {"feature": "ttl", "threshold": 8,
                      "left": {"class": "benign"}, "right": {"class": "dos"}}
    assert set(ranges) == {"ttl"}
    t = compile_model(m)
    assert prove(m, t)["passed"]
