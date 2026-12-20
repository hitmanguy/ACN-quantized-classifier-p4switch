"""Live viva demo: compile, prove, emulate sample packets, and show Task 4 trade-offs."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.cost import entry_cost
from tcam_compiler.src.emulator import Emulator
from tcam_compiler.src.tree_parse import count_nodes, eval_tree, feature_bits, load_features, load_model
from tcam_compiler.src.verify import prove

from .hardware_model import crossover_width, hybrid_table_cost

SAMPLE_PACKETS = [
    ("benign HTTPS", {"pkt_len": 1460, "proto": 6, "sport": 51234, "dport": 443, "tcp_flags": 0x18, "ttl": 64, "tcp_win": 65535}),
    ("DoS SYN probe",{"pkt_len": 40,   "proto": 6, "sport": 12345, "dport": 80,  "tcp_flags": 0x02, "ttl": 62, "tcp_win": 200}),
    ("Port scan",    {"pkt_len": 44,   "proto": 6, "sport": 40000, "dport": 22,  "tcp_flags": 0x02, "ttl": 64, "tcp_win": 1024}),
    ("ICMP echo",    {"pkt_len": 84,   "proto": 1, "sport": 0,     "dport": 0,   "tcp_flags": 0,    "ttl": 64, "tcp_win": 0}),
]


def _quantize(pkt: dict, bits: dict, features: dict) -> dict:
    return {f: pkt.get(f, 0) >> (features["features"][f]["width"] - bits[f]) for f in bits}


def _print_results_highlights(results_path: Path) -> None:
    if not results_path.exists():
        return
    with results_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(f"\n[results.csv] {len(rows)} rows loaded from {results_path}")

    key_runs = [r for r in rows if r["run_id"] in {
        "wed-fri-all_features-depth_sweep-d8-b16",
        "wed-fri-all_features-ttl_randomized-d8-b16-ttlshuf",
        "wed-fri-no_ttl_sport-depth_sweep-d8-b16",
        "wed-fri-no_ttl_sport-uniform_bits-d14-b16",
        "wed-fri-no_ttl_sport-tcpwin_randomized-d14-b16",
        "wed-fri-no_ttl_sport_win-depth_sweep-d8-b16",
    }]
    if key_runs:
        print("  Honesty & quantization summary (Wed+Fri):")
        for r in key_runs:
            bits = r["total_tcam_bits"] or "-"
            print(f"    {r['run_id']:<48} F1={r['macro_f1']}  leaves={r['leaves']:>4}  tcam_bits={bits}")

    lat = [r for r in rows if r["experiment"] == "mitigation_ms" and r["dataset"] != "stub"]
    if lat:
        print("  BMv2 switch vs. reactive controller (mitigation_ms):")
        for r in lat:
            print(f"    {r['dataset']} d{r['depth']}: switch={r['time_to_mitigation_switch']} ms vs "
                  f"controller={r['time_to_mitigation_controller']} ms")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="ml_training/models/model_b16_d8_drop-ttl-sport.json")
    ap.add_argument("--results", default="shared/interfaces/results.csv")
    ap.add_argument("--skip-proof", action="store_true", help="skip verify.prove (helpful for slow d14 trees)")
    ap.add_argument("--run-analysis", action="store_true", help="also regenerate hardware_analysis/output plots and tables")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    features = load_features()
    model = load_model(args.model)
    bits = feature_bits(model, features)
    _, leaves = count_nodes(model["tree"])
    print(f"=== ACN Quantized P4 Classifier Demo ===")
    print(f"Model: {args.model}")
    print(f"  dataset={model.get('dataset')}  depth={model.get('depth')}  leaves={leaves}")

    tables = compile_model(model, features, mode="mitigate", optimize=True)
    naive = compile_model(model, features, mode="mitigate", optimize=False)
    rep = entry_cost(tables)
    nrep = entry_cost(naive)
    opt_e, opt_b = rep["totals"]["ternary_entries"], rep["totals"]["tcam_bits"]
    nai_e, nai_b = nrep["totals"]["ternary_entries"], nrep["totals"]["tcam_bits"]
    print(f"\n[Compile] Optimized: {opt_e} ternary entries, {opt_b} TCAM bits, {rep['stages']['estimate']} stages "
          f"({rep['stages']['merged']} merged)")
    print(f"          Naive:     {nai_e} ternary entries, {nai_b} TCAM bits  "
          f"(saved {100*(1 - opt_e/nai_e):.1f}% entries, {100*(1 - opt_b/nai_b):.1f}% TCAM bits)")
    for name, info in rep["per_table"].items():
        if info["entries"]:
            print(f"    {name:<14} entries={info['entries']:>4}  width={info['key_width']:>2}  {info['match_type']}")

    if not args.skip_proof:
        proof = prove(model, tables, brute_force=False)
        status = "PASSED" if proof["passed"] else "FAILED"
        p3 = proof["checks"]["P3_all_leaves_all_codes"]
        print(f"\n[Proof] {status} (P1 static, P2 exhaustive per-feature, P3 {p3['combinations']} leaf-code checks)")
        if not proof["passed"]:
            return 1

    emu = Emulator(tables)
    print("\n[Emulate] Tree vs. Switch Tables on sample packets:")
    for label, pkt in SAMPLE_PACKETS:
        q = _quantize(pkt, bits, features)
        tree_cls = eval_tree(model["tree"], q)
        sw = emu.run(q)
        match = "OK" if tree_cls == sw["class"] else "MISMATCH"
        print(f"  {label:<14} -> tree={tree_cls:<7} switch={sw['class']:<7} action={sw['action']:<11} [{match}]")

    hw = hybrid_table_cost(rep)
    used_feats = [v["entries"] for k, v in rep["per_table"].items()
                  if k != "tbl_decision" and v["match_type"] == "ternary" and v["entries"] > 0]
    if used_feats:
        cw = crossover_width(max(used_feats))
        print(f"\n[Hardware] Pure TCAM area={hw['tcam_area']:,} T-eq, Hybrid={hw['hybrid_area']:,} T-eq "
              f"(max feature N={cw['entries']} -> direct LUT wins at <= {cw['max_direct_bits']} bits)")
    else:
        print(f"\n[Hardware] Pure TCAM area={hw['tcam_area']:,} T-eq")

    _print_results_highlights(Path(args.results))
    if args.run_analysis:
        from .analyze import run
        out = run(Path(args.results), Path("ml_training/models"), Path("ml_training/output/task1_savings.csv"), Path("hardware_analysis/output"))
        print(f"\n[Analysis] Wrote {out}")

    print(f"\nDone in {time.monotonic() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
