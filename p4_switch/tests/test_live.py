"""Opt-in BMv2 replays. Run serially after both p4_switch.build commands."""
import csv
import json
import os
import subprocess
import sys

import pytest

from p4_switch.build import BUILD, REPO_ROOT, sweep_configs
from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.tree_parse import load_model

pytestmark = pytest.mark.skipif(os.environ.get("ACN_BMV2") != "1",
                                reason="requires a root Mininet lab and the compiled pipelines")


def replay(model, build, tmp_path):
    tables = compile_model(model)
    src = tmp_path / "model.json"
    out = tmp_path / "tables.json"
    results = tmp_path / "results.csv"
    src.write_text(json.dumps(model))
    out.write_text(json.dumps(tables))
    subprocess.run([sys.executable, "-m", "p4_switch.run", "verify", "--model", src,
                    "--tables", out, "--build", build, "--results", results], cwd=REPO_ROOT, check=True)
    with results.open() as src:
        row, = csv.DictReader(src)
    assert row["experiment"] == "verify_generated_pass"
    assert row["accuracy"] == ""


@pytest.mark.parametrize("width,bits", list(sweep_configs()))
def test_quantization_on_switch(width, bits, tmp_path):
    # These synthetic splits use the quantized domain, never re-use a 16-bit tree.
    def split(name, threshold, left, right):
        return dict(feature=name, threshold=threshold, left=left, right=right)

    benign, dos = {"class": "benign"}, {"class": "dos"}
    tcp = split("tcp_flags", 16, benign, split("tcp_win", 1, dos, benign))
    low = split("proto", 1, tcp, split("sport", 1, benign, tcp))
    high = split("ttl", 1 << (bits["ttl"] - 2), {"class": "portscan"}, dos)
    tree = split("pkt_len", 1, split("dport", 1, low, high),
                 split("dport", 1, tcp, high))
    model = dict(version=1, dataset="synthetic", depth=6, bit_config=bits, tree=tree)
    replay(model, BUILD / f"b{width}", tmp_path)


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "ml_training/models").glob("model_b16_*.json")),
                         ids=lambda p: p.stem)
def test_full_precision_on_switch(path, tmp_path):
    replay(load_model(path), BUILD / "b16", tmp_path)
