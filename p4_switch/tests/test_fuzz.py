# AI-assisted (Claude); reviewed by Amitaash-Rao-R.
"""Offline checks for the fuzzer, using a fake switch that follows the reference."""
import json
import socket

import pytest

from p4_switch.build import SHARED
from p4_switch.harness.fuzz import frames, fuzz, reference
from p4_switch.harness.replay import set_mark


class FakeLab:
    """tx and rx in one object: send() queues what a correct switch would emit."""

    def __init__(self, model, marks, bug=None):
        self.model, self.marks, self.bug, self.queue = model, marks, bug, []

    def send(self, probe):
        expected = reference(self.model, probe)
        if expected is None:
            return  # a correct switch drops what the reference calls malformed
        mark = self.marks[expected]
        if self.bug == "wrong_mark":
            mark = 63
        out = set_mark(probe, mark)
        if self.bug == "mangle" and len(out) > 40:
            out = out[:38] + b"\x00" + out[39:]
        if self.bug != "lose":
            self.queue.append(out)

    def settimeout(self, _):
        pass

    def recv(self, _):
        if not self.queue:
            raise socket.timeout
        return self.queue.pop(0)


@pytest.fixture
def lab_files():
    model = json.loads((SHARED / "model.json").read_text())
    tables = json.loads((SHARED / "tables.json").read_text())
    return model, tables


def test_generation_is_deterministic_and_mixed(lab_files):
    model, _ = lab_files
    a, b = list(frames(200, 7)), list(frames(200, 7))
    assert a == b and a != list(frames(200, 8))
    assert all(14 <= len(f) <= 1514 for _, f in a)
    valid = sum(reference(model, f) is not None for _, f in a)
    assert 60 <= valid <= 180  # both accepted and malformed frames occur
    assert len({k for k, _ in a}) >= 5


def test_correct_switch_has_no_disagreements(lab_files, tmp_path, capsys):
    model, tables = lab_files
    lab = FakeLab(model, tables["dscp"])
    fuzz(lab, lab, model, tables, 150, 3, tmp_path)
    assert "agree with the switch" in capsys.readouterr().out


@pytest.mark.parametrize("bug", ["wrong_mark", "mangle", "lose"])
def test_buggy_switch_is_caught(lab_files, tmp_path, bug):
    model, tables = lab_files
    lab = FakeLab(model, tables["dscp"], bug)
    with pytest.raises(RuntimeError, match="fuzz disagreement"):
        fuzz(lab, lab, model, tables, 150, 3, tmp_path)
    assert list(tmp_path.glob("fuzz-*.pcap"))


def test_frames_fit_the_lab_mtu():
    assert all(len(f) <= 1514 for seed in range(30) for _, f in frames(200, seed))
