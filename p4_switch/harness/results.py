"""Append one row per lab measurement without changing the shared schema."""
import csv
import json
from statistics import median
from uuid import uuid4

from p4_switch.build import SHARED
from tcam_compiler.src.cost import entry_cost
from tcam_compiler.src.tree_parse import count_nodes


def record(path, model, tables, logs, feature_set, experiment, **details):
    with (SHARED / "results.csv").open(newline="") as src:
        columns = next(csv.reader(src))
    run_id = "bmv2-" + uuid4().hex[:12]
    if "mismatches" in details:
        experiment += "_fail" if details["mismatches"] else "_pass"
    costs = entry_cost(tables)
    row = dict(run_id=run_id, dataset=model.get("dataset"), experiment=experiment,
               feature_set=feature_set, depth=model.get("depth"), leaves=count_nodes(model["tree"])[1],
               bit_config=json.dumps(tables["bit_config"]), total_tcam_bits=costs["totals"]["tcam_bits"],
               pipeline_stages=costs["stages"]["estimate"],
               entries_per_table=json.dumps({t["name"]: len(t["entries"]) for t in tables["tables"]}))
    for mode, times in details.get("samples_ms", {}).items():
        row[f"time_to_mitigation_{mode}"] = f"{median(times):.6f}"
    # Accuracy is measured against ground truth only, never against the tree.
    if details.get("label_errors") is not None:
        row["accuracy"] = f"{1 - details['label_errors'] / details['packets']:.6f}"
        if details.get("macro_f1") is not None:
            row["macro_f1"] = f"{details['macro_f1']:.6f}"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{run_id}.json").write_text(json.dumps({"row": row, **details}, indent=2))
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or not path.stat().st_size
    if not new_file:
        with path.open(newline="") as existing:
            if next(csv.reader(existing)) != columns:
                raise ValueError(f"{path} schema differs from shared/interfaces/results.csv")
    with path.open("a", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=columns, lineterminator="\n")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"Recorded {run_id} in {path}")
