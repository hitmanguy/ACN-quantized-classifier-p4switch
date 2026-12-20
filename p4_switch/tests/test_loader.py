"""Offline checks for Task 3's exported tables, without a switch or P4Runtime."""
import json
from pathlib import Path

import pytest

from p4_switch.loader import validate
from tcam_compiler.src.compile import compile_model

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def tables():
    return json.loads((ROOT / "shared/interfaces/tables.json").read_text())


def test_shared_mixed_precision_tables(tables):
    validate(tables)
    assert tables["bit_config"]["dport"] == 8
    assert tables["bit_config"]["sport"] == 16


@pytest.mark.parametrize("mode", ["verify", "mitigate"])
@pytest.mark.parametrize("model", sorted((ROOT / "ml_training/models").glob("*.json")), ids=lambda p: p.stem)
def test_real_models(model, mode):
    validate(compile_model(model, mode=mode))


@pytest.mark.parametrize("field, bits", [("tcp_flags", 4), ("proto", 9), ("dport", 0), ("ttl", True)])
def test_invalid_feature_width(tables, field, bits):
    tables["bit_config"][field] = bits
    with pytest.raises(ValueError):
        validate(tables)


def test_unused_feature_still_requires_the_right_key(tables):
    sport = next(t for t in tables["tables"] if t["name"] == "tbl_sport")
    assert not sport["entries"]
    sport["key"][0]["width"] = 8
    with pytest.raises(ValueError, match="tbl_sport"):
        validate(tables)


@pytest.mark.parametrize("change", [
    {"priority": 0}, {"priority": 1 << 31}, {"params": {"code": 256}},
    {"action": "set_code_ttl"}, {"match": {}},
    {"match": {"meta.q_pkt_len": {"value": 0, "mask": 256}}},
    {"match": {"meta.q_pkt_len": {"value": 1, "mask": 240}}},
])
def test_reject_malformed_feature_entry(tables, change):
    tables["tables"][0]["entries"][0].update(change)
    with pytest.raises(ValueError):
        validate(tables)


def test_priority_ties_must_be_disjoint(tables):
    first, other = tables["tables"][0]["entries"]
    other["priority"] = first["priority"]
    with pytest.raises(ValueError, match="overlap"):
        validate(tables)
    other["match"]["meta.q_pkt_len"] = {"value": 16, "mask": 240}
    validate(tables)


@pytest.mark.parametrize("change", [
    {"priority": 1}, {"params": {"dscp": 64}}, {"params": {"dscp": 9}},
    {"match": {"meta.class_id": {"value": 0}}},
])
def test_reject_invalid_policy(tables, change):
    tables["tables"][-1]["entries"][1].update(change)
    with pytest.raises(ValueError):
        validate(tables)
