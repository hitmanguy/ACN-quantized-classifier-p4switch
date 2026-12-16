# Quantized Traffic Classification in a P4 Switch

Youtube link:- https://youtu.be/1VgohNhG3CY

A decision tree is trained in Python on packet-header features, compiled into match-action tables, and run **inside a P4 switch** (BMv2 under Mininet). The switch classifies every packet as it passes and forwards, drops or marks it, with no per-packet trip to a controller.

The study question: **how few bits can each feature use before classification quality falls off?** Fewer bits mean fewer distinct values and smaller switch tables. We measure the quality-versus-memory trade-off at 16, 8, 6 and 4 bits per feature.

## Contents

1. [The idea in one page](#1-the-idea-in-one-page)
2. [End-to-end flow](#2-end-to-end-flow)
3. [Repository map](#3-repository-map)
4. [The four tasks](#4-the-four-tasks)
5. [Shared contracts](#5-shared-contracts)
6. [Key concepts](#6-key-concepts)
7. [How the switch works](#7-how-the-switch-works)
8. [How we know it is correct](#8-how-we-know-it-is-correct)
9. [How we measure speed](#9-how-we-measure-speed)
10. [Results](#10-results)
11. [Reproducing everything](#11-reproducing-everything)
12. [Metrics: why macro-F1](#12-metrics-why-macro-f1)
13. [Limitations and open items](#13-limitations-and-open-items)
14. [AI assistance](#14-ai-assistance)

## 1. The idea in one page

A switch is fast at table lookups but cannot run arbitrary code. A decision tree asks questions such as "is the packet length below 120?". We turn those questions into tables:

- One **feature table** per header field maps each (quantized) value to a short **range code**.
- One **decision table** maps the combination of range codes to a **class** (benign or attack).
- One **policy table** maps the class to an action: **mark** the packet (verification mode) or **forward / drop** it (mitigation mode).

Everything uses only seven header fields (`pkt_len`, `proto`, `sport`, `dport`, `tcp_flags`, `ttl`, `tcp_win`), so the switch never needs payloads or flow state.

**Quantization** keeps only the top *b* bits of each field. A 16-bit port at 8 bits keeps 256 distinct values instead of 65,536, so its table needs far fewer entries. The cost is accuracy, and the project measures that cost.

## 2. End-to-end flow

```text
 CIC-IDS2017 pcaps + flow labels
            │
   Task 1   ▼   extract header features → label packets → train trees on
            │   truncated features → score with macro-F1
            │   writes: features.yaml, model.json files, results.csv rows
            ▼
   Task 3   compile each model.json into tables.json (minimum ternary entries),
            prove the tables equal the tree, report entry and TCAM-bit cost,
            pick per-feature bit-widths (allocator)
            ▼
   Task 2   load tables.json into the BMv2 switch, replay packets, check the
            switch agrees with the Python tree, compare in-switch mitigation
            with a reactive controller
            ▼
   Task 4   hardware cost model, trade-off figures, live demo, final summary
```

Tasks talk to each other only through the files in `shared/interfaces/`, so each could be built and tested against stub data before the others finished.

## 3. Repository map

```text
ACN_Project_Proposal.pdf   original proposal (topology in Figure 1)
requirements.txt           Python 3.11 environment for Tasks 1, 3 and 4
shared/
  README.md                the contract between tasks
  interfaces/              features.yaml, model.json, tables.json, results.csv
  data/                    place CIC-IDS2017 downloads here (not committed)
task1/                     dataset pipeline and quantization-aware training
  src/                     extract, label, tree, oracle, experiments, plots, ...
  models/                  trained trees in model.json format
  output/                  result CSVs, plots, label spot-checks
task2/                     P4 switch, Mininet lab, controller, test harness
  p4/classifier.p4         the switch program
  SEAM.md                  switch contract (tables, keys, counters)
  build.py, loader.py      compile the P4, load tables.json into the switch
  run.py                   command line: ping, verify, compare, cli, controller
  controller/baseline.py   reactive controller used as the comparison baseline
  harness/                 replay, results rows, timing comparison, fuzzer
  topology/lab.py          the Mininet network
  docker/                  container image and launcher
  tests/                   unit tests and opt-in live tests
task3/                     tree-to-table compiler and correctness proof
  src/                     compile, range2tcam, decision, emulator, verify, cost,
                           aligned_tree, allocator, savings, fill_costs, ...
  tests/                   proof suite
task4/                     hardware cost model, analysis and live demo
  analyze.py, demo.py      figures, summary tables, one-command demo
  output/                  CSVs, plots, tradeoff_summary.md
```

Each task folder has its own README with full detail. This file is the overview.

## 4. The four tasks

| Task | Question it answers | Input | Output |
| --- | --- | --- | --- |
| **1. Data and training** | How good can a tree be when features are truncated to *b* bits? | CIC-IDS2017 pcaps and flow CSVs | `model.json` trees, `results.csv` rows (macro-F1 per bit-width and depth), plots |
| **3. Compiler and proof** | How many table entries does a tree need, and are the tables exactly the tree? | `model.json` | `tables.json`, entry and TCAM-bit costs, a proof, a mixed-precision allocator |
| **2. Switch and controller** | Does the real switch agree with the tree, and is in-switch mitigation faster than a controller? | `tables.json`, `model.json` | A working BMv2 lab, verification and timing rows in `results.csv` |
| **4. Cost model and analysis** | What does the trade-off look like in hardware terms? | `results.csv`, Task 1 and 3 outputs | Figures, `tradeoff_summary.md`, `python -m task4.demo` |

### Task 1: dataset pipeline and quantization-aware training

- Extracts the seven header features from CIC-IDS2017 pcaps with `tshark`.
- Labels packets by matching them to CIC's flow CSVs (endpoints plus time). Ambiguous packets, ICMP/IGMP and Heartbleed are excluded.
- Splits by flow (60/20/20), never by packet, and trains depth-limited trees on features truncated to the top *b* bits.
- Uses three feature sets: `all_features`, `no_ttl_sport` (the "honest" model, because TTL and source port fingerprint the single lab attacker machine), and `no_ttl_sport_win`.
- Validates labels against CIC's own packet counts and replicates on the fixed CIC-IDS2017 release (see `task1/DATA.md`).

### Task 3: tree-to-table compiler and proof

1. Validate and prune the tree, then turn each feature's thresholds into ranges.
2. Build the **minimum** set of prefix (ternary) rules for each feature table.
3. Build the decision table with **thermometer codes** so each leaf becomes one entry.
4. Prove tables equal tree (section 8).
5. Report entries, TCAM bits and pipeline stages.
6. Train **prefix-aligned** trees and choose **per-feature bit-widths** (greedy plus local search, checked against exhaustive search).
7. `fill_costs.py` writes the cost columns of `results.csv`. A tree that needs more ranges than the 8-bit range code can number is skipped and reported as not fitting.

### Task 2: P4 switch and controller comparison

- `classifier.p4` is the pipeline described in section 7. `build.py` generates `widths.p4` for the chosen bit-widths and compiles it with `p4c-bm2-ss`.
- `loader.py` validates `tables.json` (widths, masks, priority ties, actions, capacities, P4Info) and installs it over P4Runtime.
- `run.py` runs the experiments: `ping`, `verify`, `compare`, `fuzz`, `cli`, `controller`.
- `harness/` replays packets, builds `results.csv` rows, runs the timing comparison and the fuzzer.
- Contribution split: the switch pipeline, loader and harness were written by the Task 2 owner. The Docker environment, the live verification runs, the timing fix, the cost-fill robustness fix and the demo were contributed by a second team member, with AI assistance (section 14).

### Task 4: cost model, analysis and demo

- Replaces RTL synthesis with an analytical model comparing a 16-transistor TCAM cell with a 6-transistor SRAM direct lookup table, evaluated on the real compiled entry counts.
- `python -m task4.analyze` writes the CSVs, `tradeoff_summary.md` and the four report figures.
- `python -m task4.demo` compiles a model, runs the proof, emulates packets and prints a summary in about a second.

## 5. Shared contracts

`shared/interfaces/` is the only point of contact between tasks. The files carry a `version` field, and nobody changes a frozen file silently.

| File | Owner | Used by |
| --- | --- | --- |
| `features.yaml` | Task 1 | Tasks 2 and 3 |
| `model.json` | Task 1 | Task 3 |
| `tables.json` | Task 3 | Task 2 (the loader) |
| `results.csv` | Task 4 | Everyone appends rows |

- **Threshold convention (frozen):** a tree node goes **left if `value < threshold`**, otherwise right. Thresholds are integers in the quantized space. This differs from scikit-learn's `<=`, so the exporter converts.
- **`results.csv` columns:** `run_id, dataset, experiment, feature_set, depth, bit_config, accuracy, macro_f1, leaves, ttl_shuffled_in_test, entries_per_table, total_tcam_bits, pipeline_stages, time_to_mitigation_switch, time_to_mitigation_controller`.
- Schemas and examples are in [`shared/README.md`](shared/README.md). The switch contract (table keys, defaults, actions, counters) is in [`task2/SEAM.md`](task2/SEAM.md).

## 6. Key concepts

**Header features.** Packet length, protocol, source and destination port, TCP flags, TTL and TCP window. No payloads, no flow state.

**Quantization by truncation.** Keep the top *b* bits: `x >> (width - b)`. "16 bits" means native precision, capped at each feature's width. `tcp_flags` is fixed at 8 bits.

**Ternary match and TCAM.** A ternary entry is a `(value, mask)` pair and matches when `(field & mask) == value`. A range such as "below 120" becomes several prefix entries. Larger priority wins.

**Range codes and thermometer codes.** Each feature table maps a value to a code. With thermometer codes, range *j* becomes `2^j − 1`, so any run of ranges that a tree path allows is a single ternary pattern in the decision table. That makes each leaf one entry. If a feature has more than 8 thresholds the compiler falls back to binary codes (the code field is 8 bits).

**Mixed precision.** Features differ in sensitivity. In the honest depth-14 model, `tcp_win` is most sensitive, `pkt_len` barely matters, and `proto` is unused. Giving each feature its own bit-width beats uniform truncation.

**Prefix-aligned training.** Train the tree with thresholds restricted to multiples of 2^k. That yields fewer prefix entries than training normally and then rounding thresholds, which loses accuracy quickly.

**Verify mode and mitigation mode.** Verify mode writes the predicted class into the IPv4 DSCP field and forwards the packet, so a test can read the switch's decision. Mitigation mode forwards benign traffic and drops attacks.

## 7. How the switch works

```text
parser → quantize → 7 feature tables → decision table → policy table → egress
```

- **Topology** (Mininet, BMv2 `simple_switch_grpc`):

  ```text
  h1, h2 (clients)     -- ports 1,2 --+
                                      s1:5 ------ 1:s2:2 ------ h5 (server)
  h3, h4 (test hosts)  -- ports 3,4 --+
  ```

  Both switches run the same program. Only IPv4 traffic to the server through s1 port 5 is classified. Static ARP and exact MAC routes avoid broadcasts. The `tbl_l2` table picks the output port by destination MAC.
- **Parser details:** skips IPv4 options, uses the IPv4 length to ignore Ethernet padding, and treats non-first fragments and ICMP as having no transport features (absent values are 0).
- **Feature tables** `tbl_<feature>` have one ternary key each on the quantized value and write an 8-bit range code. **`tbl_decision`** has a ternary key over the seven codes and writes `class_id`. **`tbl_policy`** matches `class_id` exactly. Class IDs and DSCP marks come from the export (benign 0/0, dos 1/8, portscan 2/16, bruteforce 3/24). The pooled Wednesday/Friday model has two classes: its `dos` class covers dos, ddos, portscan and bot.
- **Controller baseline:** `tbl_flow` matches the five-tuple exactly. In controller mode a miss is punted to a Python controller on port 255, which installs an allow or drop rule and returns the first benign packet. Later packets use the installed rule.
- **Counters:** `drops[ipv4.identification[11:0]]` counts drops per probe ID, which is how the timing test sees a drop.

The full contract is [`task2/SEAM.md`](task2/SEAM.md).

## 8. How we know it is correct

**Tables equal the tree (Task 3 proof, `verify.prove`):**

- **P1:** no two overlapping ternary entries share a priority, and masks fit their key widths.
- **P2:** every feature table returns the right code for every value in `[0, 2^b)`.
- **P3:** for every leaf of the original, unpruned tree, the decision table gives that leaf's class for every code combination its region can produce.
- P1, P2 and P3 together mean tables equal tree on every possible input at any bit-width. **P4** re-checks this by brute force when the input space has at most 2^20 points.
- The tests also break the tables on purpose (wrong code, wrong class, missing entry, priority tie) and check that the proof fails each time.

**The switch equals the tables (Task 2):**

- `verify` sends 82 deterministic frames (TCP, UDP, ICMP, options, fragments). The switch's DSCP mark and IPv4 checksum are compared with the Python tree. Any missing, wrong or modified packet is a nonzero exit.
- `fuzz` sends random valid and deliberately damaged frames and compares the switch with the Python reference (valid frames must agree exactly; the outcome for malformed frames is reported for review).
- Opt-in live tests run the real switch for four quantized models and the three full-precision Task 1 models (`ACN_BMV2=1`).
- `verify --pcap FILE --labels FILE` replays a labelled capture. Switch agreement is reported separately from label accuracy, because the model itself can be wrong.

## 9. How we measure speed

`compare` measures the time from the first send of a malicious probe until a P4Runtime counter read confirms a data-plane drop, for two paths:

- **In-switch:** the switch drops on the first packet. Each probe is sent once.
- **Reactive controller:** the first packet is punted to Python, which installs a drop rule. Probes are repeated until the rule is in place.

Each trial uses fresh flow addresses and its own counter. Benign forwarding is checked first. Medians include polling, scheduling and virtual links, so read them as relative lab measurements, not hardware latencies.

**Lesson recorded here:** an earlier version resent every probe on the in-switch path as well. That flooded BMv2's queue and made the switch look about eight times slower than the controller (10.4 ms against 1.3 ms). Sending each probe once removed the artifact.

## 10. Results

### Quality against bits (Task 1, macro-F1 on unseen flows, Wednesday plus Friday)

| Model | 16 bits | 8 bits | 6 bits | 4 bits |
| --- | --- | --- | --- | --- |
| All features (depth 8) | 0.985 | 0.977 | 0.977 | 0.941 |
| No ttl/sport (depth 14, honest) | 0.960 | 0.858 | 0.719 | 0.726 |
| No ttl/sport/tcp_win (depth 8) | 0.773 | 0.627 | 0.697 | 0.703 |

- Shuffling `ttl` in the test set drops the all-features model to about 0.51, which shows it relies on a lab fingerprint.
- Mixed precision beats uniform: for the honest depth-14 model, uniform 8 bits scores 0.858 with 32 swept bits, while `{tcp_win 12, dport 8, pkt_len 4, proto 2}` scores 0.924 with 26 bits.
- The honest model does not transfer to an unseen day (leave-one-day-out). Details and the fixed-dataset replication are in [`task1/README.md`](task1/README.md).

### Table size (Tasks 3 and 4)

| Model | Optimized entries (feature / decision) | Naive entries | TCAM bits |
| --- | ---: | ---: | ---: |
| Wed d8 (honest) | 156 (127 / 29) | 528 | 3,616 (-79.5%) |
| Wed + Fri d14 (honest) | 2,835 (819 / 2,016) | 6,820 | 125,864 (-59.7%) |

Table costs were filled for 43 result rows. Nine trees were reported as not fitting, because their destination-port feature needs 291 to 798 ranges and the range code holds 255.

### Switch checks (Task 2)

- `verify`: 82 of 82 frames agree with the tree, for the stub model and the pooled Wednesday/Friday model.
- Friday capture replay (run `bmv2-bf713325ddc2`, 12,328 packets, pooled model): **macro-F1 0.7698**, accuracy 94.06%. Macro-F1 is the headline, because always predicting benign already scores about 88% accuracy. The pooled model was trained on Friday, so this describes the replay slice only.
- In-switch against controller, median time to confirmed drop (depth 14, pooled model): **0.69 ms against 1.34 ms**. Other recorded runs: 0.84 against 2.35 ms (depth 5) and 0.70 against 2.38 ms (depth 8). These came from different runs and machines.

Figures are produced by `python -m task4.analyze` into `task4/output/plots/`.

## 11. Reproducing everything

Task 1, 3 and 4 need Python 3.11:

```bash
conda create -n ACN python=3.11 -y
conda activate ACN
pip install -r requirements.txt
```

**Task 1:** download CIC-IDS2017 into `shared/data/`, then follow the numbered steps in [`task1/README.md`](task1/README.md) (extract, label, spot-check, train, build the oracle cache, run experiments and plots).

**Task 3:**

```bash
python -m task3.src.compile shared/interfaces/model.json -o task3/output/tables.json
pytest task3/tests                     # full proof suite, about 5 minutes
python -m task3.src.fill_costs --cache <cache.npz> --dataset cic-ids2017-wednesday-friday
```

**Task 2** (Linux, root, P4 toolchain; the Docker route below avoids installing it by hand):

```bash
sudo docker build -f task2/docker/Dockerfile -t acn-p4 .
task2/docker/run.sh bash               # opens a shell in the container, repo at /work
python -m task2.build && python -m task2.build --sweep
python -m task2.run ping
python -m task2.run verify
python -m pytest -q task2/tests
```

Use `--results task2/build/local.csv` for exploration so team results stay clean, and `--skip-proof` on a previously verified model and table pair. The pooled-model verify, compare and Friday replay commands are in [`task2/README.md`](task2/README.md).

**Task 4:**

```bash
python -m task4.demo                   # one-command live demo (about 1 s)
python -m task4.analyze                # CSVs, summary and plots
pytest task4/tests
```

## 12. Metrics: why macro-F1

Most traffic is benign (about 88%), so accuracy flatters a model that misses attacks: always predicting benign scores about 0.88 accuracy but only about 0.45 to 0.49 macro-F1. **Macro-F1** averages the F1 score of each class with equal weight, so a model must catch attacks to score well. Reports lead with macro-F1 and keep accuracy as a secondary column. The Task 1 oracle returns macro-F1 by default.

## 13. Limitations and open items

- Binary classes (benign against attack). The attack type stays in the label so recall per attack type is reported.
- The honest model's quality depends heavily on the feature set and does not transfer across days. `tcp_win` may be a lab fingerprint.
- CIC-IDS2017 has known label flaws. The original labels are the headline so all tasks share data. The fixed release is a replication.
- Header-only features cannot separate Bot traffic well (recall about 0.73).
- Differential fuzzing (random valid and deliberately damaged frames against a Python reference) found that the switch agrees on every valid frame, but its parser is more lenient than the reference on frames with wrong length fields, truncation or flipped bits: some are classified instead of dropped. This is a hardening gap, and the table proof does not cover parsing. The fuzzer is `python -m task2.run fuzz`; see the Fuzzing section of `task2/README.md`.
- Some deep, high-precision trees do not fit the 8-bit range code and are reported as not fitting.
- BMv2 timings are lab measurements on virtual links, not hardware latency.
- The allocator scores configurations on the same held-out set it searches; final numbers should be re-scored on unseen data.
- Stateful inter-arrival features (registers) remain an optional extension.

## 14. AI assistance

AI tools (Claude, Anthropic) assisted in parts of the project. Files with AI-assisted code carry a comment at the top, and each task README has an AI Assistance section describing what was assisted. All AI-assisted changes were reviewed and run by the contributors.
