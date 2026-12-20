"""Compiler CLI: model.json -> tables.json + entry-cost report.

    python -m tcam_compiler.src.compile shared/interfaces/model.json -o tcam_compiler/output/tables.json

Writes ``tables.json`` and ``<stem>.cost.json`` next to it, runs the correctness
proof (tcam_compiler.src.verify) on the result and exits non-zero if it fails.

Library use (Task 4):

    from tcam_compiler.src.compile import compile_model
    from tcam_compiler.src.cost import entry_cost
    tables = compile_model("model.json")        # or a dict
    report = entry_cost(tables)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .decision import CODE_WIDTH, build_decision, choose_encoding, encode
from .range2tcam import naive_partition, optimal_partition
from .tree_parse import FEATURE_ORDER, count_nodes, leaves, parse, tree_classes

TABLES_VERSION = 1

# p4_switch/SEAM.md (draft v0). Unknown classes (e.g. Iris toys) get the next free ids.
SEAM_CLASS_IDS = {"benign": 0, "dos": 1, "portscan": 2, "bruteforce": 3}
FORWARD_CLASSES = {"benign"}


def assign_class_ids(classes) -> dict:
    ids = {c: SEAM_CLASS_IDS[c] for c in classes if c in SEAM_CLASS_IDS}
    nxt = max(SEAM_CLASS_IDS.values()) + 1
    for c in sorted((c for c in classes if c not in ids), key=str):
        ids[c] = nxt
        nxt += 1
    if max(ids.values(), default=0) >= (1 << 8):
        raise ValueError("more than 256 classes")
    return ids


def dscp_of(class_id: int) -> int:
    d = class_id * 8                        # benign 0, dos 8, portscan 16, bruteforce 24
    if d >= 64:
        raise ValueError(f"class id {class_id} has no 6-bit DSCP (id*8 >= 64)")
    return d


def compile_model(model, features=None, *, mode: str = "verify", optimize: bool = True,
                  force_encoding: str | None = None) -> dict:
    """Compile a model.json (path or dict) into a tables.json dict.

    optimize=False gives the naive baseline (disjoint prefix expansion, binary
    codes, no catch-all) used to quantify what the optimisations save.
    """
    if mode not in ("verify", "mitigate"):
        raise ValueError("mode must be 'verify' or 'mitigate'")
    model, features, bits, original, pruned, ranges = parse(model, features)
    class_ids = assign_class_ids(tree_classes(original))
    if not optimize and force_encoding is None:
        force_encoding = "binary"
    encodings = {f: choose_encoding(fr, force_encoding) for f, fr in ranges.items()}
    to_tcam = optimal_partition if optimize else naive_partition

    tables = []
    for f in FEATURE_ORDER:
        b = bits[f]
        entries = []
        if f in ranges:
            rules = to_tcam(ranges[f].thresholds, b)
            for v, m, plen, j in sorted(rules, key=lambda r: (-r[2], r[0])):
                entries.append({"match": {f"meta.q_{f}": {"value": v, "mask": m}},
                                "action": f"set_code_{f}",
                                "params": {"code": encode(j, encodings[f])},
                                "priority": plen + 1})
        tables.append({
            "name": f"tbl_{f}", "match_type": "ternary",
            "key": [{"field": f"meta.q_{f}", "width": b}],
            "entries": entries,
            "default_action": {"action": f"set_code_{f}", "params": {"code": 0}},
            "size_hint": max(len(entries), 1),
        })

    dec = build_decision(leaves(pruned, ranges, bits), ranges, encodings, class_ids,
                         use_default=optimize)
    tables.append({
        "name": "tbl_decision", "match_type": "ternary",
        "key": [{"field": f"meta.code_{f}", "width": CODE_WIDTH} for f in FEATURE_ORDER],
        "entries": dec, "default_action": None, "size_hint": max(len(dec), 1),
    })

    pol = []
    for cls, cid in sorted(class_ids.items(), key=lambda kv: kv[1]):
        if mode == "verify":
            act, params = "act_mark", {"dscp": dscp_of(cid)}
        else:
            act, params = ("act_forward", {}) if cls in FORWARD_CLASSES else ("act_drop", {})
        pol.append({"match": {"meta.class_id": {"value": cid}}, "action": act,
                    "params": params, "priority": 0, "class": cls})
    tables.append({
        "name": "tbl_policy", "match_type": "exact",
        "key": [{"field": "meta.class_id", "width": 8}],
        "entries": pol, "default_action": {"action": "act_forward", "params": {}},
        "size_hint": max(len(pol), 1),
    })

    n_int, n_leaf = count_nodes(original)
    p_int, p_leaf = count_nodes(pruned)
    return {
        "version": TABLES_VERSION,
        "generator": "tcam_compiler.src.compile",
        "optimized": optimize,
        "mode": mode,
        "source": {"dataset": model.get("dataset"), "depth": model.get("depth"),
                   "model_version": model.get("version"),
                   "nodes": {"internal": n_int, "leaves": n_leaf},
                   "pruned_nodes": {"internal": p_int, "leaves": p_leaf}},
        "bit_config": bits,
        "code_width": CODE_WIDTH,
        "conventions": {
            "priority": "larger number wins (P4Runtime); overlapping entries never share a priority",
            "ternary": "entry matches iff (field & mask) == value; mask 0 = don't care",
            "exact": "match[field] = {value}",
            "feature_threshold_rule": "left if value < threshold (quantized integer space)",
            "unused_feature_tables": "no entries; default_action sets code 0, decision ignores it",
        },
        "class_ids": class_ids,
        "dscp": {c: dscp_of(i) for c, i in class_ids.items()},
        "ranges": {f: {"bits": fr.bits, "thresholds": list(fr.thresholds),
                       "encoding": encodings[f],
                       "codes": [encode(j, encodings[f]) for j in range(fr.n_ranges)]}
                   for f, fr in ranges.items()},
        "tables": tables,
    }


def main(argv=None) -> int:
    from .cost import entry_cost, format_report
    from .verify import prove

    ap = argparse.ArgumentParser(description="Compile model.json into switch tables.")
    ap.add_argument("model")
    ap.add_argument("-o", "--out", default="tcam_compiler/output/tables.json")
    ap.add_argument("--features", default=None, help="features.yaml (default: shared/interfaces)")
    ap.add_argument("--mode", choices=["verify", "mitigate"], default="verify")
    ap.add_argument("--naive", action="store_true", help="baseline: no TCAM optimisation")
    ap.add_argument("--no-verify", action="store_true", help="skip the correctness proof")
    args = ap.parse_args(argv)

    tables = compile_model(args.model, args.features, mode=args.mode, optimize=not args.naive)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tables, indent=1) + "\n")

    report = entry_cost(tables)
    if not args.naive:
        report["naive_baseline"] = entry_cost(
            compile_model(args.model, args.features, mode=args.mode, optimize=False))["totals"]
    ok = True
    if not args.no_verify:
        proof = prove(args.model, tables, args.features)
        report["proof"] = proof
        ok = proof["passed"]
    cost_path = out.with_name(out.stem + ".cost.json")
    cost_path.write_text(json.dumps(report, indent=1) + "\n")

    print(format_report(report))
    print(f"wrote {out} and {cost_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
