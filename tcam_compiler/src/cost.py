"""Work item 5 — entry-cost report. Task 4 imports ``entry_cost``.

    from tcam_compiler.src.cost import entry_cost
    report = entry_cost(tables)          # tables.json dict or path

Report fields
  per_table[name]: entries, key_width (bits), tcam_bits (= entries x key_width,
                   ternary tables only), sram_bits (exact tables)
  totals: feature_entries, decision_entries, ternary_entries, tcam_bits,
          exact_entries, sram_bits, used_features
  stages: estimate (feature tables run in parallel in one stage, then
          decision, then policy) and merged (policy folded into the decision
          action, since the decision entry already knows the class)
  notes: human-readable remarks (e.g. tables that could be eliminated)
"""
from __future__ import annotations

import json


def entry_cost(tables) -> dict:
    if not isinstance(tables, dict):
        with open(tables) as f:
            tables = json.load(f)
    per, notes = {}, []
    feat_entries = dec_entries = tcam = exact_entries = sram = 0
    used = 0
    for t in tables["tables"]:
        kw = sum(k["width"] for k in t["key"])
        n = len(t["entries"])
        row = {"entries": n, "key_width": kw, "match_type": t["match_type"]}
        if t["match_type"] == "ternary":
            row["tcam_bits"] = n * kw
            tcam += n * kw
            if t["name"] == "tbl_decision":
                dec_entries += n
            else:
                feat_entries += n
                if n:
                    used += 1
                if n == 1:
                    notes.append(f"{t['name']} has a single catch-all entry; "
                                 "it could be replaced by its default action")
        else:
            row["sram_bits"] = n * kw
            exact_entries += n
            sram += n * kw
        per[t["name"]] = row

    stage_est = (1 if used else 0) + 2
    report = {
        "bit_config": tables.get("bit_config"),
        "optimized": tables.get("optimized"),
        "per_table": per,
        "totals": {"feature_entries": feat_entries, "decision_entries": dec_entries,
                   "ternary_entries": feat_entries + dec_entries, "tcam_bits": tcam,
                   "exact_entries": exact_entries, "sram_bits": sram,
                   "used_features": used},
        "stages": {"estimate": stage_est, "merged": stage_est - 1,
                   "assumption": "feature tables are independent and share one stage; "
                                 "decision depends on all codes; policy can be folded "
                                 "into the decision action"},
        "notes": notes,
    }
    return report


def results_columns(report: dict) -> dict:
    """The cost columns Task 4 needs for one results.csv row."""
    per = report["per_table"]
    row = {f"entries_{n}": per[n]["entries"] for n in per}
    row.update({"ternary_entries": report["totals"]["ternary_entries"],
                "tcam_bits": report["totals"]["tcam_bits"],
                "pipeline_stages": report["stages"]["estimate"]})
    return row


def format_report(report: dict) -> str:
    lines = [f"{'table':<14}{'entries':>8}{'key bits':>10}{'TCAM bits':>11}"]
    for name, r in report["per_table"].items():
        lines.append(f"{name:<14}{r['entries']:>8}{r['key_width']:>10}"
                     f"{r.get('tcam_bits', '-'):>11}")
    t = report["totals"]
    lines.append(f"total ternary entries {t['ternary_entries']}, TCAM bits {t['tcam_bits']}, "
                 f"stages {report['stages']['estimate']} (merged {report['stages']['merged']})")
    if "naive_baseline" in report:
        nb = report["naive_baseline"]
        lines.append(f"naive baseline: {nb['ternary_entries']} entries, {nb['tcam_bits']} TCAM bits")
    if "proof" in report:
        p = report["proof"]
        lines.append("proof: " + ("PASSED" if p["passed"] else "FAILED") + " — " +
                     ", ".join(f"{k}={'ok' if v['ok'] else 'FAIL'}" for k, v in p["checks"].items()))
    for n in report["notes"]:
        lines.append("note: " + n)
    return "\n".join(lines)


def model_cost_row(model, features=None, *, accuracy=None, macro_f1=None,
                   run_id=None, mode="verify", optimize=True) -> dict:
    """One complete results.csv cost row for a model.json (path or dict).

    Task 3 fills the model + cost columns here. Task 1's oracle fills
    accuracy/macro_f1 (pass them in), and Task 2/4 fill latency. This is the
    single call Task 4's 16/8/6/4 sweep needs to log every bit-width's cost.

    Returns a dict whose keys line up with results.csv columns:
      model metadata: dataset, depth, leaves, bit_config (compact), mode
      cost:           ternary_entries, tcam_bits, pipeline_stages,
                     entries per table (entries_tbl_*), optimized
      accuracy:       accuracy, macro_f1   (only when supplied)
    """
    from .compile import compile_model

    tables = compile_model(model, features, mode=mode, optimize=optimize)
    rep = entry_cost(tables)
    row = results_columns(rep)

    # compact bit config signature, e.g. "pkt_len:16,dport:8,..."
    bits = tables.get("bit_config") or {}
    row["bit_config"] = ",".join(f"{k}:{v}" for k, v in sorted(bits.items()))
    row["dataset"] = (tables.get("source") or {}).get("dataset")
    row["depth"] = (tables.get("source") or {}).get("depth")
    row["leaves"] = (tables.get("source") or {}).get("nodes", {}).get("leaves")
    row["mode"] = mode
    row["optimized"] = int(bool(tables.get("optimized")))
    if run_id is not None:
        row["run_id"] = run_id
    if accuracy is not None:
        row["accuracy"] = accuracy
    if macro_f1 is not None:
        row["macro_f1"] = macro_f1
    return row


def results_csv_costs(tables) -> dict:
    """The three cost columns of shared/interfaces/results.csv for one compiled model.

    entries_per_table is JSON {table: entries}; total_tcam_bits and pipeline_stages are numbers.
    (results_columns above uses Task 4's flat names; this one matches the shared header.)
    """
    rep = entry_cost(tables)
    return {"entries_per_table": json.dumps({n: r["entries"] for n, r in rep["per_table"].items()}),
            "total_tcam_bits": rep["totals"]["tcam_bits"],
            "pipeline_stages": rep["stages"]["estimate"]}
