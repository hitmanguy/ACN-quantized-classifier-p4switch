# Task 3 — Tree-to-Table Compiler & Correctness Proof

Full spec: `ACN_Task_Distribution.pdf`, section 6. Turns any `model.json` into the
switch tables of `p4_switch/SEAM.md`, proves the tables behave exactly like the tree, and
reports the entry cost that Task 4 uses.

## Run it (from the repo root)
```bash
conda activate ACN                                  # env from the root requirements.txt (Python 3.11)

python -m tcam_compiler.src.compile shared/interfaces/model.json -o tcam_compiler/output/tables.json
#   -> tables.json + tables.cost.json, prints the cost table and the proof result
#   --mode mitigate   benign->forward, attacks->drop (default verify: mark DSCP)
#   --naive           un-optimised baseline, for comparison
#   --no-verify       skip the proof

pytest tcam_compiler/tests                                  # the whole proof suite, ~5 min (the 708-leaf real-model proof is ~220 s of it; the other 178 tests take ~22 s)
python -m tcam_compiler.src.sweep                           # toy sweep -> tcam_compiler/output/toy_sweep.csv
python -m tcam_compiler.src.savings --cache ml_training/output/oracle_cache.npz --drop ttl,sport   # item 7: normal vs rounded vs aligned
python -m tcam_compiler.src.savings normal.json aligned.json   # two model files: entries/TCAM bits only
python -m tcam_compiler.src.allocator --cache ml_training/output/oracle_cache.npz --drop ttl,sport --refine 3 --exhaustive   # item 6
python -m tcam_compiler.src.fill_costs --cache <cache.npz> --dataset cic-ids2017-wednesday-friday     # results.csv cost columns
#   add --synthetic instead of --cache to try any of these without Task 1's data (stand-in numbers only)
```

## For Task 4 (import, don't copy)
```python
from tcam_compiler.src.compile import compile_model     # model.json path or dict -> tables dict
from tcam_compiler.src.cost import entry_cost, results_columns
from tcam_compiler.src.emulator import Emulator         # golden model of the switch
from tcam_compiler.src.verify import prove              # P1-P4 proof, returns a dict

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
| 6 | `aligned_tree.py` | **prefix-aligned trainer**: CART whose thresholds are only multiples of 2^k (k per feature) |
| 7 | `allocator.py` | **mixed-precision bit allocator**: greedy + local search, exhaustive check, uniform baseline, Pareto plot |
| 8 | `savings.py` | normal vs train-then-round vs aligned: accuracy and compiled entries |
| 9 | `fill_costs.py` | fills `entries_per_table / total_tcam_bits / pipeline_stages` in `results.csv` |
| - | `experiment_data.py` | oracle-cache loader, stand-in dataset, `make_trainer` (returns the tree, not just accuracy) |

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
- Table order and names follow `p4_switch/SEAM.md`; unused feature tables have no entries
  (their code stays 0 and the decision table ignores it).
- `"class"` on decision/policy entries is informational; the loader can ignore it.
- Class ids/DSCP follow SEAM (benign 0/0, dos 1/8, portscan 2/16, bruteforce 3/24); unknown
  class names get the next free ids.

## Layout
```
tcam_compiler/src/     tree_parse, range2tcam, decision, compile (CLI), emulator, verify, cost,
               aligned_tree, allocator, savings, fill_costs, experiment_data,
               toy (Iris + synthetic toy trees, sklearn exporter), sweep
tcam_compiler/tests/   pytest: range2tcam, proof, sklearn equivalence, cost/schema, real models,
               aligned trainer, allocator + results.csv filler
tcam_compiler/output/  compiled tables + cost reports + toy_sweep.csv
```

## Prefix-aligned trees, the allocator, and what they showed
Numbers below are from `experiment_data.hard_synthetic` (a stand-in with overlapping classes), to show the
tools work. They are not results; rerun the commands above on Task 1's cache for those.

- **Aligned vs rounded.** Rounding a normal tree's thresholds to multiples of 2^k loses accuracy fast
  (16-bit, k=2: 0.930 -> 0.794). Training with the constraint keeps it (0.924) at 189 entries vs 217.
- **Uniform k is just truncation.** Aligning every feature to 2^k searches the same splits as a tree on
  `x >> k`, so uniform alignment gives the same entries as k fewer bits. The new part is per-feature k.
- **Alignment can enlarge the decision table.** A coarser grid can make the tree use more distinct
  thresholds on one feature; above 8 the compiler falls back from thermometer to binary codes (the 8-bit
  code field of SEAM) and the decision table grows (16-bit, k=4: 397 entries vs 217, tcp_win went from
  10 to 19 thresholds). Pick k per feature with the allocator rather than one k for everything.
- **Greedy alone is not enough.** Against exhaustive search (864 configs) greedy covers 4 of 17
  Pareto points (worst accuracy gap 0.027). Greedy + local search (`--refine`) covers 13 of 17 (worst
  gap 0.004, mean 0.0006) after trying 353 configs. Against uniform bits the mixed front is at least as
  accurate at the same entries, and needs fewer entries at the same accuracy.
- **Limitation.** The allocator picks configs and reports accuracy on the same held-out set (that is all
  Task 1's cache holds). For the final numbers, re-score the chosen configs on data not used for the search.

## Interfaces and open items
- Task 1's `oracle.evaluate` returns accuracy only; entries need the tree, so `experiment_data` retrains from
  the same `oracle_cache.npz` with the same recipe. `fill_costs` checks that it reproduces each row's leaf
  count and accuracy and refuses to fill a row it cannot reproduce.
- `results.csv`: the shared header already has `entries_per_table`, `total_tcam_bits`, `pipeline_stages`;
  `cost.results_csv_costs` writes exactly those. The header has no plain total-entries column
  (Task 4's accuracy-vs-entries plot would have to sum the JSON); suggest adding `total_entries`.
- Real-data runs of the allocator and savings need `oracle_cache.npz`, which is not on this machine.
  A full 1-bit-step greedy is about 400 fits; use `--grid 2,3,4,5,6,8,10,12,16` to cut it.
- SEAM is still draft v0; this follows it as written.
