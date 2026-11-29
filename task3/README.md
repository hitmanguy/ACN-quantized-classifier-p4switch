# Task 3 — Tree-to-Table Compiler & Correctness Proof

Full spec: `ACN_Task_Distribution.pdf`, section 6. Turns any `model.json` into the
switch tables of `task2/SEAM.md`, proves the tables behave exactly like the tree, and
reports the entry cost that Task 4 uses.

## Run it (from the repo root)
```bash
conda activate ACN                                  # env from the root requirements.txt (Python 3.11)

python -m task3.src.compile shared/interfaces/model.json -o task3/output/tables.json
#   -> tables.json + tables.cost.json, prints the cost table and the proof result
#   --mode mitigate   benign->forward, attacks->drop (default verify: mark DSCP)
#   --naive           un-optimised baseline, for comparison
#   --no-verify       skip the proof

pytest task3/tests                                  # the whole proof suite, ~30 s
python -m task3.src.sweep                           # toy sweep -> task3/output/toy_sweep.csv
python -m task3.src.savings normal.json aligned.json   # item 6 (or --toy for a proxy demo)
```

## For Task 4 (import, don't copy)
```python
from task3.src.compile import compile_model     # model.json path or dict -> tables dict
from task3.src.cost import entry_cost, results_columns
from task3.src.emulator import Emulator         # golden model of the switch
from task3.src.verify import prove              # P1-P4 proof, returns a dict

tables = compile_model("model.json")
report = entry_cost(tables)        # per_table / totals / stages / notes
row    = results_columns(report)   # entries_<table>, ternary_entries, tcam_bits, pipeline_stages
```

## How it compiles
| Step | File | What it does |
|---|---|---|
| 1 | `tree_parse.py` | validate against `features.yaml`; prune dead splits and same-class sibling leaves (exact); per feature, sorted thresholds → ranges, range index `j = #{t ≤ v}` |
| 2 | `range2tcam.py` | per feature table, the **minimum** set of prefix rules with priorities (trie DP, same idea as ORTC) that maps every value to its range. Baseline `naive_partition` = disjoint prefix expansion (≤ 2w−2 entries per range) |
| 3 | `decision.py` | **thermometer codes** (range j → `2^j − 1`): any run of ranges a tree path allows is one ternary pattern, so each leaf is **one** entry. Falls back to binary codes if a feature has more than 8 thresholds. The class with the most leaves becomes a single catch-all entry |
| 4 | `emulator.py`, `verify.py` | table-only emulator (scalar + numpy) and the proof below |
| 5 | `cost.py` | `entry_cost(tables)` |
| 6 | `savings.py` | prefix-aligned vs normal tree entry savings |

Note: the task sheet says one range can need "2^w − 2" entries; the correct worst
case for prefix expansion is **2w − 2** (e.g. `[1, 2^w−2]`). `test_worst_case_is_2w_minus_2` checks it.

## The correctness proof (`verify.prove`, run by the CLI and by pytest)
- **P1** static: no two overlapping ternary entries share a priority, masks fit the key widths.
- **P2** every feature table gives the right code for **every** value in `[0, 2^b)` (all 65 536 at 16 bits).
- **P3** for every leaf of the **original, unpruned** tree, `tbl_decision` gives that leaf's
  class for every code combination the leaf's input region can produce.
- P1 + P2 + P3 ⇒ tables ≡ tree on **every possible input**, at any bit-width. **P4**
  re-checks that claim by brute force over the full input space when it has ≤ 2^20 points.
- The tests also break the tables on purpose (a wrong code, a wrong class, a missing
  entry, a priority tie) and check that the proof fails each time.

## tables.json format (v1) — what Task 2's loader reads
```jsonc
{
  "version": 1, "mode": "verify", "bit_config": {"pkt_len": 8, ...all 7},
  "class_ids": {"benign": 0, "dos": 1}, "dscp": {"benign": 0, "dos": 8},
  "ranges": {"pkt_len": {"bits": 8, "thresholds": [16], "encoding": "thermo", "codes": [0, 1]}},
  "tables": [
    {"name": "tbl_pkt_len", "match_type": "ternary",
     "key": [{"field": "meta.q_pkt_len", "width": 8}],
     "entries": [{"match": {"meta.q_pkt_len": {"value": 0, "mask": 240}},
                  "action": "set_code_pkt_len", "params": {"code": 0}, "priority": 5}],
     "default_action": {"action": "set_code_pkt_len", "params": {"code": 0}}, "size_hint": 2},
    {"name": "tbl_decision", "match_type": "ternary",
     "key": [{"field": "meta.code_pkt_len", "width": 8}, ...all 7 in SEAM order],
     "entries": [{"match": {"meta.code_pkt_len": {"value": 0, "mask": 1}, ...},
                  "action": "set_class", "params": {"class_id": 1}, "priority": 2, "class": "dos"}]},
    {"name": "tbl_policy", "match_type": "exact", "key": [{"field": "meta.class_id", "width": 8}],
     "entries": [{"match": {"meta.class_id": {"value": 1}}, "action": "act_mark",
                  "params": {"dscp": 8}, "priority": 0, "class": "dos"}]}
  ]
}
```
- Ternary: matches iff `(field & mask) == value`; mask 0 = don't care. **Larger priority wins**
  (P4Runtime convention). Exact tables use `{"value": v}` and priority 0.
- Table order and names follow `task2/SEAM.md`; unused feature tables have no entries
  (their code stays 0 and the decision table ignores it).
- `"class"` on decision/policy entries is informational; the loader can ignore it.
- Class ids/DSCP follow SEAM (benign 0/0, dos 1/8, portscan 2/16, bruteforce 3/24); unknown
  class names get the next free ids.

## Layout
```
task3/src/     tree_parse, range2tcam, decision, compile (CLI), emulator, verify, cost,
               savings, toy (Iris + synthetic toy trees, sklearn exporter), sweep
task3/tests/   pytest: range2tcam, proof, sklearn equivalence, cost/schema
task3/output/  compiled tables + cost reports + toy_sweep.csv
```

## Open items / needs from other tasks
- Real `model.json` from Task 1 (all current numbers are from toy trees).
- Item 6 needs Task 1's prefix-aligned trees; `savings.py --toy` is only a proxy
  (thresholds snapped to multiples of 2^k).
- `task1/src/quantizer.py` uses `np` without `import numpy as np`; `toy.py` patches
  that at import time rather than editing Task 1's file.
- SEAM is still draft v0 on the `task2/topology` branch; this follows it as written.
