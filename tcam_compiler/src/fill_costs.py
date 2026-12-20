# AI-assisted (Claude); reviewed by Amitaash-Rao-R.
"""Fill the cost columns of shared/interfaces/results.csv (Task 3's share of each row).

    python -m tcam_compiler.src.fill_costs --cache ml_training/output/oracle_cache_clean.npz \
        --dataset cic-ids2017-wednesday-friday -o tcam_compiler/output/results_with_costs.csv

Task 1's rows hold accuracy but no tree, so each row is retrained with the same recipe as
Task 1's oracle (truncate to the row's bit_config, balanced tree of the row's depth, the
row's feature set dropped), compiled, and its entries_per_table / total_tcam_bits /
pipeline_stages written. To make sure it is the same tree, the leaf count (and the accuracy,
except for the shuffled-test experiments) must equal the row's; rows that do not match are
reported and left blank. The shared file is only changed with --inplace.
"""
from __future__ import annotations

import argparse
import csv
import json

from .compile import compile_model
from .cost import results_csv_costs

DROPS = {"all_features": (), "no_ttl_sport": ("ttl", "sport"), "no_ttl_sport_win": ("ttl", "sport", "tcp_win")}
SHUFFLED = {"ttl_randomized", "tcpwin_randomized"}        # accuracy measured on a shuffled test set


def fill(rows, ds, dataset, tol=1e-4):
    from .experiment_data import make_trainer
    trainers, stats = {}, {"filled": 0, "skipped_dataset": 0, "already": 0, "mismatch": [], "unfit": []}
    for r in rows:
        if dataset and r["dataset"] != dataset:
            stats["skipped_dataset"] += 1
            continue
        if r.get("entries_per_table"):
            stats["already"] += 1
            continue
        key = (r["feature_set"], int(r["depth"]))
        if key not in trainers:
            trainers[key] = make_trainer(ds, drop=DROPS[r["feature_set"]], depth=int(r["depth"]))
        res = trainers[key](json.loads(r["bit_config"]))
        bad = []
        if r.get("leaves") and res["leaves"] != int(r["leaves"]):
            bad.append(f"leaves {res['leaves']} != {r['leaves']}")
        if r["experiment"] not in SHUFFLED and abs(res["accuracy"] - float(r["accuracy"])) > tol:
            bad.append(f"accuracy {res['accuracy']:.5f} != {r['accuracy']}")
        if bad:
            stats["mismatch"].append((r["run_id"], "; ".join(bad)))
            continue
        try:
            costs = results_csv_costs(compile_model(res["model"]))
        except ValueError as err:      # e.g. more ranges than an 8-bit range code can number
            stats["unfit"].append((r["run_id"], str(err)))
            continue
        r.update(costs)
        stats["filled"] += 1
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="shared/interfaces/results.csv")
    ap.add_argument("--cache", required=True, help="Task 1 oracle cache (.npz) for the rows' dataset")
    ap.add_argument("--dataset", required=True, help="only rows with this dataset value, e.g. cic-ids2017-wednesday-friday")
    ap.add_argument("-o", "--out", default="tcam_compiler/output/results_with_costs.csv")
    ap.add_argument("--inplace", action="store_true", help="overwrite --csv instead of writing --out")
    a = ap.parse_args(argv)

    from .experiment_data import load_cache
    ds = load_cache(a.cache)
    with open(a.csv, newline="") as fh:
        rd = csv.DictReader(fh)
        header, rows = rd.fieldnames, list(rd)
    st = fill(rows, ds, a.dataset)
    out = a.csv if a.inplace else a.out
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"filled {st['filled']}, already had costs {st['already']}, other datasets {st['skipped_dataset']}, "
          f"not reproduced {len(st['mismatch'])}, does not fit the switch {len(st['unfit'])}  ->  {out}")
    for rid, why in st["unfit"]:
        print("  DOES NOT FIT", rid, "-", why)
    for rid, why in st["mismatch"]:
        print("  NOT FILLED", rid, "-", why)
    return 1 if st["mismatch"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
