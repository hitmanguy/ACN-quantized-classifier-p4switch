"""Bit allocator: Pareto logic, greedy vs exhaustive, budget, and the results.csv filler."""
import csv
import json
import random

import numpy as np
import pytest

from tcam_compiler.src import allocator as al
from tcam_compiler.src.experiment_data import hard_synthetic, make_trainer
from tcam_compiler.src.fill_costs import fill
from tcam_compiler.src.savings import compare, savings_table, snap_thresholds

DROP = ("ttl", "sport", "proto")            # leaves pkt_len, dport, tcp_win to sweep


@pytest.fixture(scope="module")
def setup():
    ds = hard_synthetic(n=9000, seed=7)
    tr = make_trainer(ds, drop=DROP, depth=6)
    ev = al.Evaluator(tr)
    levels = al.make_levels(tr, [2, 4, 8, 16])
    return ds, tr, ev, levels


def P(acc, entries):
    return al.Point((), acc, acc, entries, entries * 10, 1)


def test_pareto_matches_the_definition():
    rng = random.Random(0)
    pts = [P(round(rng.random(), 2), rng.randint(1, 30)) for _ in range(60)]
    front = al.pareto(pts)
    dominated = lambda p: any(q.entries <= p.entries and q.accuracy >= p.accuracy
                              and (q.entries < p.entries or q.accuracy > p.accuracy) for q in pts)
    brute = {(p.entries, p.accuracy) for p in set(pts) if not dominated(p)}
    assert {(p.entries, p.accuracy) for p in front} == brute


def test_levels_are_capped_at_native_width(setup):
    _, tr, _, levels = setup
    assert levels["pkt_len"] == [2, 4, 8, 16] and levels["dport"][-1] == 16


def test_greedy_starts_native_and_only_removes_bits(setup):
    _, _, ev, levels = setup
    path = al.greedy(ev, levels)
    assert path[0].cfg() == {f: 16 for f in ev.sweep}
    assert path[-1].cfg() == {f: 2 for f in ev.sweep}
    for a, b in zip(path, path[1:]):
        d = [dict(b.bits)[f] - dict(a.bits)[f] for f in ev.sweep]
        assert sum(1 for x in d if x) == 1 and all(x <= 0 for x in d)


def test_greedy_never_beats_exhaustive_and_is_close(setup):
    _, _, ev, levels = setup
    path = al.greedy(ev, levels)
    allp = al.exhaustive(ev, levels)
    assert len(allp) == 4 ** 3
    efront = al.pareto(allp)
    gfront = al.pareto(path)
    for g in gfront:                        # exhaustive is optimal on the same grid: nothing may dominate it
        assert not any(g.entries <= e.entries and g.accuracy > e.accuracy for e in efront)
        assert any(e.entries <= g.entries and e.accuracy >= g.accuracy - 1e-12 for e in efront)
    gap = al.front_gap(ev, gfront, efront)
    assert gap["max_acc_gap"] <= 0.03, gap


def test_allocate_respects_budget(setup):
    _, _, ev, levels = setup
    al.greedy(ev, levels)
    costs = sorted(p.entries for p in ev.visited())
    budget = costs[len(costs) // 2]
    p = al.allocate(ev, budget)
    assert p.entries <= budget
    assert all(q.accuracy <= p.accuracy + 1e-12 for q in ev.visited() if q.entries <= budget)
    assert al.allocate(ev, 0) is None


def test_mixed_front_is_never_worse_than_uniform(setup):
    _, _, ev, levels = setup
    al.greedy(ev, levels)
    uni = al.uniform_points(ev, (16, 8, 4))
    rows = al.compare_uniform(ev, al.pareto(ev.visited()), uni)
    for r in rows:
        assert r["accuracy_gain"] >= -1e-9 and r["cost_saving_pct"] >= -1e-9


def test_run_writes_outputs(tmp_path):
    ds = hard_synthetic(n=6000, seed=2)
    tr = make_trainer(ds, drop=DROP, depth=5)
    s = al.run(tr, grid=[4, 8, 16], do_exhaustive=True, ex_grid=[4, 8, 16], out_dir=tmp_path, tag="t")
    assert (tmp_path / "t_pareto.png").stat().st_size > 1000
    rows = list(csv.DictReader(open(tmp_path / "t_points.csv")))
    assert {r["method"] for r in rows} >= {"uniform", "greedy_path", "exhaustive"}
    assert json.load(open(tmp_path / "t_summary.json"))["exhaustive"]["configs"] == 27
    x = s["exhaustive"]
    assert x["greedy"]["coverage"] is not None
    # refinement only adds points to the search, so it can never cover fewer front points
    assert x["greedy_plus_refine"]["covered"] >= x["greedy"]["covered"]
    assert x["greedy_plus_refine"]["max_acc_gap"] <= x["greedy"]["max_acc_gap"] + 1e-12


# ---------------------------------------------------------------- savings
def test_snap_keeps_thresholds_in_range_and_multiples():
    ds = hard_synthetic(n=6000, seed=4)
    tr = make_trainer(ds, drop=DROP, depth=5)
    m = tr({f: 16 for f in tr.sweep})["model"]
    from tcam_compiler.src.aligned_tree import thresholds
    s = snap_thresholds(m, 4)
    assert all(t % 16 == 0 for v in thresholds(s).values() for t in v)
    assert compare(m, s)["normal"]["ternary_entries"] > 0


def test_aligned_beats_rounding_on_accuracy():
    ds = hard_synthetic(n=9000, seed=6)
    rows = savings_table(ds, drop=DROP, depth=6, bits=(16,), ks=(2, 4))
    for k in (2, 4):
        acc = {r["method"]: r["accuracy"] for r in rows if r["k"] == k}
        assert acc["aligned"] > acc["rounded"]


# ---------------------------------------------------------------- results.csv filler
def _rows(tr, ds, n=3):
    out = []
    for b in (16, 8, 4)[:n]:
        cfg = {f: b for f in tr.sweep}
        r = tr(cfg)
        full = {f: ds.widths[f] for f in ds.widths}
        full.update(r["bit_config"])
        out.append({"run_id": f"x-b{b}", "dataset": "toy", "experiment": "uniform_bits", "feature_set": "no_ttl_sport",
                    "depth": "6", "bit_config": json.dumps(full), "accuracy": f"{r['accuracy']:.5f}",
                    "leaves": str(r["leaves"]), "entries_per_table": "", "total_tcam_bits": "", "pipeline_stages": ""})
    return out


def test_fill_costs_reproduces_rows_and_fills_columns():
    ds = hard_synthetic(n=7000, seed=9)
    tr = make_trainer(ds, drop=("ttl", "sport"), depth=6)
    rows = _rows(tr, ds)
    st = fill(rows, ds, "toy")
    assert st["filled"] == 3 and not st["mismatch"]
    for r in rows:
        per = json.loads(r["entries_per_table"])
        assert "tbl_decision" in per and int(r["total_tcam_bits"]) > 0 and int(r["pipeline_stages"]) >= 1


def test_fill_costs_refuses_a_different_tree():
    ds = hard_synthetic(n=7000, seed=9)
    tr = make_trainer(ds, drop=("ttl", "sport"), depth=6)
    rows = _rows(tr, ds, n=1)
    rows[0]["leaves"] = str(int(rows[0]["leaves"]) + 1)
    st = fill(rows, ds, "toy")
    assert st["filled"] == 0 and len(st["mismatch"]) == 1 and rows[0]["entries_per_table"] == ""
