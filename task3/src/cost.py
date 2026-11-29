"""Work item 5 — entry-cost report. Task 4 imports ``entry_cost``.

    from task3.src.cost import entry_cost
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
