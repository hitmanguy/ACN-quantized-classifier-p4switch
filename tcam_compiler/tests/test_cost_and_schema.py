"""tables.json contract (p4_switch/SEAM.md) and the entry_cost() report Task 4 imports."""
import json
import subprocess
import sys
from pathlib import Path

from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.cost import entry_cost, results_columns
from tcam_compiler.src.toy import train
from tcam_compiler.src.tree_parse import FEATURE_ORDER

from helpers import random_model

ROOT = Path(__file__).resolve().parents[2]
SEAM_TABLES = [f"tbl_{f}" for f in FEATURE_ORDER] + ["tbl_decision", "tbl_policy"]


def test_table_names_and_keys_follow_seam():
    t = compile_model(random_model(1, 8, 6))
    assert [x["name"] for x in t["tables"]] == SEAM_TABLES
    for x in t["tables"][:7]:
        f = x["name"][4:]
        assert x["match_type"] == "ternary"
        assert x["key"] == [{"field": f"meta.q_{f}", "width": t["bit_config"][f]}]
        for e in x["entries"]:
            assert e["action"] == f"set_code_{f}" and 0 <= e["params"]["code"] < 256
    dec = t["tables"][7]
    assert [k["field"] for k in dec["key"]] == [f"meta.code_{f}" for f in FEATURE_ORDER]
    assert all(e["action"] == "set_class" for e in dec["entries"])
    pol = t["tables"][8]
    assert pol["match_type"] == "exact"
    assert {e["action"] for e in pol["entries"]} <= {"act_mark"}


def test_seam_class_ids_and_dscp():
    t = compile_model({"tree": {"feature": "ttl", "threshold": 5,
                                "left": {"class": "portscan"}, "right": {"feature": "ttl", "threshold": 9,
                                "left": {"class": "benign"}, "right": {"class": "bruteforce"}}}})
    assert t["class_ids"] == {"portscan": 2, "benign": 0, "bruteforce": 3}
    assert t["dscp"] == {"portscan": 16, "benign": 0, "bruteforce": 24}
    m = compile_model({"tree": {"feature": "ttl", "threshold": 5,
                                "left": {"class": "dos"}, "right": {"class": "benign"}}}, mode="mitigate")
    acts = {e["class"]: e["action"] for e in m["tables"][8]["entries"]}
    assert acts == {"dos": "act_drop", "benign": "act_forward"}


def test_entry_cost_numbers_are_consistent():
    _, model, *_ = train("synthetic", 8, 6)
    t = compile_model(model)
    r = entry_cost(t)
    per = r["per_table"]
    assert r["totals"]["ternary_entries"] == sum(len(x["entries"]) for x in t["tables"][:8])
    assert r["totals"]["tcam_bits"] == sum(per[n]["entries"] * per[n]["key_width"]
                                           for n in SEAM_TABLES[:8])
    assert per["tbl_decision"]["key_width"] == 56
    assert r["stages"]["estimate"] == 3 and r["stages"]["merged"] == 2
    cols = results_columns(r)
    assert cols["tcam_bits"] == r["totals"]["tcam_bits"]


def test_optimized_never_worse_than_naive():
    for seed in range(30):
        m = random_model(seed, [16, 8, 6, 4][seed % 4], 6)
        a = entry_cost(compile_model(m))["totals"]
        b = entry_cost(compile_model(m, optimize=False))["totals"]
        assert a["feature_entries"] <= b["feature_entries"]


def test_thermo_decision_is_one_entry_per_non_default_leaf():
    from tcam_compiler.src.tree_parse import count_nodes, parse
    for seed in range(20):
        m = random_model(seed, 8, 5)
        t = compile_model(m)
        if any(r["encoding"] != "thermo" for r in t["ranges"].values()):
            continue
        _, leaves = count_nodes(parse(m)[4])
        assert len(t["tables"][7]["entries"]) <= leaves


def test_cli_end_to_end(tmp_path):
    out = tmp_path / "tables.json"
    r = subprocess.run([sys.executable, "-m", "tcam_compiler.src.compile",
                        str(ROOT / "shared/interfaces/model.json"), "-o", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "PASSED" in r.stdout
    rep = json.loads((tmp_path / "tables.cost.json").read_text())
    assert rep["proof"]["passed"] and "naive_baseline" in rep
