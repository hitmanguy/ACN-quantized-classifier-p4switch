"""export_results.py -- append Task 1's rows to shared/interfaces/results.csv.

    python3 task1/src/export_results.py

Reads task1/output/task1_results.csv. Creates shared/interfaces/results.csv with the header below if it
does not exist; otherwise appends only runs whose run_id is not already there (safe to re-run).
Task 1 fills the accuracy columns; the cost columns are left blank for Tasks 2-4 to fill in, one row per run_id.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "task1" / "output" / "task1_results.csv"
DST = ROOT / "shared" / "interfaces" / "results.csv"
HEADER = ["run_id", "dataset", "experiment", "feature_set", "depth", "bit_config", "accuracy",
          "macro_f1", "leaves", "ttl_shuffled_in_test",
          "entries_per_table", "total_tcam_bits", "pipeline_stages",            # Task 3 / 4
          "time_to_mitigation_switch", "time_to_mitigation_controller"]         # Task 2


def run_id(r):
    rid = f"wed-{r['feature_set']}-{r['experiment']}-d{r['depth']}-b{r['uniform_bits']}"
    return rid + "-ttlshuf" if r["ttl_shuffled_in_test"] == "True" else rid


def main():
    have = set()
    if DST.exists():
        with open(DST, newline="") as f:
            have = {row["run_id"] for row in csv.DictReader(f)}
    new = []
    with open(SRC, newline="") as f:
        for r in csv.DictReader(f):
            if run_id(r) not in have:
                new.append({**{k: r[k] for k in HEADER if k in r and k != "run_id"},
                            "run_id": run_id(r), "dataset": "cic-ids2017-wednesday"})
    DST.parent.mkdir(parents=True, exist_ok=True)
    write_header = not DST.exists()
    with open(DST, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, restval="")
        if write_header:
            w.writeheader()
        w.writerows(new)
    print(f"appended {len(new)} rows to {DST} ({len(have)} already there)")


if __name__ == "__main__":
    main()