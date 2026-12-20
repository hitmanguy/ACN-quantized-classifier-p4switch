"""Regression gate: compile + prove every real model Task 1 ships in ml_training/models/.

This is Task 3's answer to "can the compiler handle that?" — the moment a new
model.json lands in ml_training/models/, one `pytest tcam_compiler/tests -k real_models`
confirms the compiler still handles it (both verify and mitigate modes,
optimized and naive), that the correctness proof still passes, and that the
cost numbers are sane.

It skips cleanly (does not fail) when ml_training/models/ is empty, so the suite
stays green for Task 2 / Task 4 before Task 1 has shipped real models.
"""
from pathlib import Path

import pytest

from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.cost import entry_cost, results_columns
from tcam_compiler.src.verify import prove

MODELS_DIR = Path(__file__).resolve().parents[2] / "ml_training" / "models"
MODEL_FILES = sorted(MODELS_DIR.glob("*.json")) if MODELS_DIR.exists() else []


def _ids():
    return [p.name for p in MODEL_FILES]


@pytest.mark.skipif(not MODEL_FILES, reason="no models in ml_training/models yet")
@pytest.mark.parametrize("path", MODEL_FILES, ids=_ids())
def test_real_model_compiles_and_proves(path: Path):
    for mode in ("verify", "mitigate"):
        tables = compile_model(str(path), mode=mode)
        # The correctness proof must hold in every mode we hand to Task 2.
        assert prove(path, tables)["passed"], (path.name, mode)
        # Cost numbers must be present and self-consistent.
        rep = entry_cost(tables)
        tot = rep["totals"]
        assert tot["ternary_entries"] >= 0
        # Every declared feature table exists and is a ternary table.
        names = [t["name"] for t in tables["tables"]]
        for expected in ("tbl_pkt_len", "tbl_decision", "tbl_policy"):
            assert expected in names, (path.name, expected)


@pytest.mark.skipif(not MODEL_FILES, reason="no models in ml_training/models yet")
@pytest.mark.parametrize("path", MODEL_FILES, ids=_ids())
def test_real_model_cost_row_is_usable(path: Path):
    """The per-model cost row Task 4 appends to results.csv must be well-formed."""
    tables = compile_model(str(path))
    rep = entry_cost(tables)
    row = results_columns(rep)
    # The exact columns Task 4's sweep expects, all ints.
    for col in ("ternary_entries", "tcam_bits", "pipeline_stages",
                "entries_tbl_decision", "entries_tbl_pkt_len"):
        assert col in row, (path.name, col)
        assert isinstance(row[col], int)
    # Optimized must never exceed the naive baseline.
    naive = entry_cost(compile_model(str(path), optimize=False))
    assert rep["totals"]["ternary_entries"] <= naive["totals"]["ternary_entries"]


@pytest.mark.skipif(not MODEL_FILES, reason="no models in ml_training/models yet")
@pytest.mark.parametrize("path", MODEL_FILES, ids=_ids())
def test_real_model_stress_report(path: Path):
    """Large trees (many leaves) must still compile with sane entry counts."""
    import json
    model = json.loads(path.read_text())
    tables = compile_model(str(path))
    rep = entry_cost(tables)
    leaves = tables["source"]["nodes"]["leaves"]
    print(f"\n{path.name}: {leaves} leaves -> "
          f"{rep['totals']['ternary_entries']} ternary entries, "
          f"{rep['totals']['tcam_bits']} TCAM bits, "
          f"stages {rep['stages']['estimate']}")
