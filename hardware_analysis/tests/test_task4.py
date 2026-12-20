"""Tests for Task 4 hardware model, analysis plots, and live viva demo."""
import csv
from pathlib import Path

from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.cost import entry_cost
from hardware_analysis import analyze, demo, hardware_model as hw


def test_crossover_monotone_and_hybrid_never_worse():
    c16 = hw.crossover_width(16)
    c256 = hw.crossover_width(256)
    assert c256["max_direct_bits"] >= c16["max_direct_bits"] >= 1
    assert c256["exact_crossover"] > c16["exact_crossover"]

    rep = entry_cost(compile_model("ml_training/models/model_b16_d8_drop-ttl-sport.json"))
    hyb = hw.hybrid_table_cost(rep)
    assert hyb["hybrid_area"] <= hyb["tcam_area"]
    assert hw.tcam_area(16, 0) == 0 and hw.direct_area(4) < hw.direct_area(8)


def test_analyze_on_repo_data(tmp_path):
    out = analyze.run(
        Path("shared/interfaces/results.csv"),
        Path("ml_training/models"),
        Path("ml_training/output/task1_savings.csv"),
        tmp_path,
    )
    for rel in (
        "model_costs.csv",
        "crossover.csv",
        "tradeoff_summary.md",
        "plots/fig1_compiler_savings.png",
        "plots/fig2_tcam_vs_direct_crossover.png",
        "plots/fig3_accuracy_vs_memory.png",
    ):
        assert (out / rel).stat().st_size > 500


def test_analyze_generates_latency_plot_and_skips_stub(tmp_path):
    csv_path = tmp_path / "results.csv"
    rows = [
        {"run_id": "wf-d8", "dataset": "cic-ids2017-wednesday-friday", "experiment": "depth_sweep",
         "feature_set": "no_ttl_sport", "depth": "8", "bit_config": "{}", "accuracy": "0.96",
         "macro_f1": "0.939", "leaves": "107", "ttl_shuffled_in_test": "False",
         "entries_per_table": "{}", "total_tcam_bits": "3200", "pipeline_stages": "3",
         "time_to_mitigation_switch": "", "time_to_mitigation_controller": ""},
        {"run_id": "wf-d14", "dataset": "cic-ids2017-wednesday-friday", "experiment": "depth_sweep",
         "feature_set": "no_ttl_sport", "depth": "14", "bit_config": "{}", "accuracy": "0.978",
         "macro_f1": "0.960", "leaves": "708", "ttl_shuffled_in_test": "False",
         "entries_per_table": "{}", "total_tcam_bits": "125864", "pipeline_stages": "3",
         "time_to_mitigation_switch": "", "time_to_mitigation_controller": ""},
        {"run_id": "s1", "dataset": "stub", "experiment": "mitigation_ms",
         "feature_set": "", "depth": "2", "bit_config": "{}", "accuracy": "", "macro_f1": "",
         "leaves": "3", "ttl_shuffled_in_test": "", "entries_per_table": "{}", "total_tcam_bits": "144",
         "pipeline_stages": "3", "time_to_mitigation_switch": "0.5", "time_to_mitigation_controller": "1.5"},
        {"run_id": "bmv2-1", "dataset": "cic-ids2017-wednesday-friday", "experiment": "mitigation_ms",
         "feature_set": "no_ttl_sport", "depth": "14", "bit_config": "{}", "accuracy": "", "macro_f1": "",
         "leaves": "491", "ttl_shuffled_in_test": "", "entries_per_table": "{}", "total_tcam_bits": "125864",
         "pipeline_stages": "3", "time_to_mitigation_switch": "0.69", "time_to_mitigation_controller": "1.34"},
    ]
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    out = analyze.run(csv_path, Path("ml_training/models"), Path("ml_training/output/task1_savings.csv"), tmp_path / "out")
    assert (out / "plots/fig4_switch_vs_controller.png").stat().st_size > 5000
    summary = (out / "tradeoff_summary.md").read_text()
    assert "stub" not in summary and "1.34" in summary


def test_demo_runs_fast_and_passes(capsys):
    rc = demo.main(["--model", "ml_training/models/model_b16_d5.json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[Proof] PASSED" in out and "[Emulate]" in out and "MISMATCH" not in out
