"""Check the wire representation against real p4c output when available."""
import json

import pytest

from p4_switch.build import BUILD, SHARED
from p4_switch.loader import Encoder


@pytest.fixture
def encoder():
    if not (BUILD / "classifier.p4info.txtpb").exists():
        pytest.skip("Build the shared pipeline with python -m p4_switch.build")
    pytest.importorskip("p4")
    from p4_switch.runtime import read_pipeline
    return Encoder(read_pipeline(BUILD).p4info)


def test_wildcard_insert_is_not_a_default(encoder):
    tables = json.loads((SHARED / "tables.json").read_text())
    entries = encoder.entries(tables)
    table = encoder.tables["tbl_dport"]
    rows = [e for e in entries if e.table_id == table.preamble.id and not e.match]
    assert len(rows) == 2
    default, wildcard = sorted(rows, key=lambda e: e.priority)
    assert default.is_default_action and default.priority == 0
    assert not wildcard.is_default_action and wildcard.priority == 1
    assert default.action.action.params[0].value == b"\x00"
    assert wildcard.action.action.params[0].value == b"\x01"


def test_p4info_mismatch_on_unused_table(encoder):
    tables = json.loads((SHARED / "tables.json").read_text())
    encoder.tables["tbl_sport"].match_fields[0].bitwidth = 8
    with pytest.raises(ValueError, match="key mismatch"):
        encoder.entries(tables)
