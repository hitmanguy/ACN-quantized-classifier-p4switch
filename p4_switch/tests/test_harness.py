"""Offline checks for controller caching, measurements and replay."""
import csv
from functools import partial
import io
import json
from unittest.mock import Mock, call

import pytest

from p4_switch.build import SHARED, sweep_configs
from p4_switch.controller.baseline import Controller
from p4_switch.packets import flow_match, predict


def test_sweeps_respect_native_and_fixed_widths():
    configs = dict(sweep_configs())
    assert list(configs) == [16, 8, 6, 4]
    for width, bits in configs.items():
        assert bits["proto"] == bits["ttl"] == min(width, 8)
        assert bits["sport"] == bits["tcp_win"] == width
        assert bits["tcp_flags"] == 8


@pytest.mark.parametrize("flags", [[], ["--skip-proof"]])
def test_proof_flag_keeps_static_validation(monkeypatch, flags):
    pytest.importorskip("mininet")
    from p4_switch import loader, run
    static = Mock(wraps=loader.check_static)
    proof = Mock(return_value={"passed": True})
    monkeypatch.setattr(loader, "check_static", static)
    monkeypatch.setattr(run, "prove", proof)
    monkeypatch.setattr("sys.argv", ["p4_switch.run", "verify", *flags])
    # Stop as soon as preflight is complete, before creating a network.
    monkeypatch.setattr(run, "read_pipeline", Mock(side_effect=FileNotFoundError("test build")))
    with pytest.raises(FileNotFoundError, match="test build"):
        run.main()
    static.assert_called_once()
    if flags:
        proof.assert_not_called()
    else:
        proof.assert_called_once()


@pytest.fixture
def lab():
    pytest.importorskip("scapy")
    from p4_switch.harness.compare import probes
    model = json.loads((SHARED / "model.json").read_text())
    tables = json.loads((SHARED / "tables.json").read_text())
    benign, trials = probes(model, 2)
    return model, tables, benign, trials


def test_controller_reuses_first_decision(lab):
    model, _, benign, trials = lab
    switch = Mock()
    controller = Controller(switch, model)
    blocked = trials[0][1]
    for frame in [b"bad", benign, benign, blocked, blocked]:
        controller.handle(frame)
    assert switch.write.call_count == 2
    assert switch.packet_out.call_count == 2
    switch.packet_out.assert_called_with(benign)
    assert [c.args[2] for c in switch.encoder.entry.call_args_list] == ["act_forward", "act_drop"]
    assert switch.encoder.entry.call_args.args[1] == flow_match(blocked)


def test_measurement_ids_and_keys(lab):
    from p4_switch.harness.compare import probes
    model, _, _, direct = lab
    _, control = probes(model, 2, offset=2048)
    assert flow_match(direct[0][1]) != flow_match(direct[1][1])
    for (i, a), (j, b) in zip(direct, control):
        assert i != j
        assert int.from_bytes(a[18:20], "big") == i
        assert int.from_bytes(b[18:20], "big") == j
        assert flow_match(a) == flow_match(b)
        assert predict(model, a) == predict(model, b) == "dos"


@pytest.mark.parametrize("resend, sends", [(False, 1), (True, 3)])
def test_delayed_counter_read(lab, resend, sends):
    from p4_switch.harness.compare import measure
    _, _, benign, trials = lab
    tx, rx, switch = Mock(), Mock(), Mock()
    rx.recv.return_value = benign
    switch.drops.side_effect = [0, 0, 0, 1]  # baseline, two polls, confirmed drop
    samples = measure(switch, tx, rx, benign, trials[:1], resend=resend)
    assert len(samples) == 1
    assert tx.send.call_args_list == [call(benign)] * 2 + [call(trials[0][1])] * sends


def test_replay_mtu_and_label_alignment(lab, tmp_path):
    from scapy.all import Ether, IP, UDP, wrpcap
    from p4_switch.harness.replay import pcap_frames
    from p4_switch.packets import LAB_MTU
    path = tmp_path / "sizes.pcap"
    packet = Ether() / IP(dst="127.0.0.1") / UDP()
    wrpcap(str(path), [packet / bytes(n - 28) for n in (LAB_MTU, LAB_MTU + 1)])
    frames = pcap_frames(path)
    assert len(next(frames)) == LAB_MTU + 14
    with pytest.raises(ValueError, match="frame 2: .*exceeds lab MTU"):
        next(frames)


def test_record_appends_medians_with_shared_header(lab, tmp_path):
    from p4_switch.harness.results import record
    model, tables, _, _ = lab
    path = tmp_path / "test.csv"
    for _ in range(2):
        record(path, model, tables, tmp_path, "", "mitigation_ms",
               samples_ms={"switch": [2, 1, 3], "controller": [8, 4]})
    with path.open() as f:
        first, second = list(csv.DictReader(f))
    assert first["run_id"] != second["run_id"]
    assert float(first["time_to_mitigation_switch"]) == 2
    assert float(first["time_to_mitigation_controller"]) == 6
    assert first["accuracy"] == ""


def test_replay_distinguishes_labels_and_missing_marks(lab, capsys):
    from p4_switch.harness.replay import set_mark, verify
    model, tables, benign, _ = lab
    tx, rx = Mock(), Mock()
    rx.recv.return_value = set_mark(benign, 0)
    verify(tx, rx, model, tables, [benign], io.StringIO("label\ndos\n"))
    assert "Switch vs labels: 0/1" in capsys.readouterr().out
    rx.recv.return_value = tx.send.call_args.args[0]
    with pytest.raises(RuntimeError, match="verification failure"):
        verify(tx, rx, model, tables, [benign])
    with pytest.raises(ValueError, match="one label"):
        verify(tx, rx, model, tables, [benign], io.StringIO("label\n"))


def test_pooled_binary_replay_preserves_attack_types(lab, capsys):
    from p4_switch.harness.replay import set_mark, verify
    model, tables, benign, trials = lab
    model["dataset"] = "cic-ids2017-wednesday-friday"
    blocked = trials[0][1]
    frames = [blocked] * 4 + [benign, benign]
    rx = Mock()
    rx.recv.side_effect = [set_mark(f, tables["dscp"][predict(model, f)]) for f in frames]
    labels = io.StringIO("label\ndos\nddos\nbot\nportscan\nbenign\nportscan\n")
    verify(Mock(), rx, model, tables, frames, labels)
    report = capsys.readouterr().out
    assert "Switch vs labels: 5/6" in report
    assert "Recall for portscan: 1/2" in report
    assert "Recall for ddos: 1/1" in report


def test_record_replay_separates_label_accuracy_from_switch_errors(lab, tmp_path):
    from p4_switch.harness.replay import set_mark, verify
    from p4_switch.harness.results import record
    model, tables, benign, _ = lab
    path = tmp_path / "results.csv"
    save = partial(record, path, model, tables, tmp_path, "", "verify_pcap")
    rx = Mock()
    rx.recv.return_value = set_mark(benign, 0)
    verify(Mock(), rx, model, tables, [benign] * 2, io.StringIO("label\nbenign\ndos\n"),
           on_result=save)
    rx.recv.return_value = set_mark(benign, 8)
    with pytest.raises(RuntimeError, match="verification failure"):
        verify(Mock(), rx, model, tables, [benign], on_result=save)
    with path.open() as src:
        passed, failed = csv.DictReader(src)
    assert passed["experiment"] == "verify_pcap_pass" and float(passed["accuracy"]) == 0.5
    assert passed["macro_f1"] == "0.333333"  # benign F1 = 2/3, dos F1 = 0
    assert failed["experiment"] == "verify_pcap_fail" and failed["accuracy"] == ""
    assert failed["macro_f1"] == ""
    details = json.loads((tmp_path / (failed["run_id"] + ".json")).read_text())
    assert details["mismatches"] == details["packets"] == 1


@pytest.mark.parametrize("csv_text", ["class\nbenign\n", "label\nunmatched\n", "label\nambiguous\n"])
def test_invalid_replay_labels_are_not_scored(lab, csv_text):
    from p4_switch.harness.replay import verify
    model, tables, benign, _ = lab
    tx, save = Mock(), Mock()
    with pytest.raises(ValueError, match="label"):
        verify(tx, Mock(), model, tables, [benign], io.StringIO(csv_text), on_result=save)
    tx.send.assert_not_called()
    save.assert_not_called()


def test_multiclass_portscan_still_needs_its_own_mark(lab, capsys):
    from p4_switch.harness.replay import set_mark, verify
    model, tables, _, trials = lab
    model["dataset"] = "cic-ids2017-wednesday-friday"
    tables["dscp"]["portscan"] = 16
    frame = trials[0][1]
    rx = Mock()
    rx.recv.return_value = set_mark(frame, 8)
    verify(Mock(), rx, model, tables, [frame], io.StringIO("label\nportscan\n"))
    assert "Switch vs labels: 0/1" in capsys.readouterr().out
