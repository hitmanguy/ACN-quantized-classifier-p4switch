# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""export_results.py -- append Task 1's rows to shared/interfaces/results.csv.

    python3 ml_training/src/export_results.py [ml_training/output/task1_results_wed-fri.csv]

Reads ml_training/output/task1_results.csv (or the file given; its `dataset` column, if present,
sets the dataset name and the run_id prefix, e.g. wed -> "wed-...", wednesday+friday -> "wed-fri-..."). Creates shared/interfaces/results.csv with the header below if it
does not exist; otherwise appends only runs whose run_id is not already there (safe to re-run).
Task 1 fills the accuracy columns; the cost columns are left blank for Tasks 2-4 to fill in, one row per run_id.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ml_training" / "output" / "task1_results.csv"
DST = ROOT / "shared" / "interfaces" / "results.csv"
HEADER = ["run_id", "dataset", "experiment", "feature_set", "depth", "bit_config", "accuracy",
          "macro_f1", "leaves", "ttl_shuffled_in_test",
          "entries_per_table", "total_tcam_bits", "pipeline_stages",            # Task 3 / 4
          "time_to_mitigation_switch", "time_to_mitigation_controller"]         # Task 2


def dataset(r):
    return r.get("dataset") or "cic-ids2017-wednesday"


def run_id(r):
    days = "-".join(d if d == "clean" else d[:3]            # wed / wed-fri / wed-fri-clean
                    for d in dataset(r).replace("cic-ids2017-", "").split("-"))
    rid = f"{days}-{r['feature_set']}-{r['experiment']}-d{r['depth']}-b{r['uniform_bits']}"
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
                            "run_id": run_id(r), "dataset": dataset(r)})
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