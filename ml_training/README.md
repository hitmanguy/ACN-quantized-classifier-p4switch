# Task 1: Dataset Pipeline & Quantization-Aware Tree Training

Builds per-packet header features from CIC-IDS2017, labels them from the flow CSVs, trains depth-limited decision trees on bit-truncated features, and measures macro-F1 vs bits.

Task 4 calls the scoring oracle (macro-F1 by default): `from ml_training.src.oracle import evaluate`

## Data (not in the repo, download separately into `shared/data/`):
CIC-IDS2017 pcaps and the `GeneratedLabelledFlows` CSVs (TrafficLabelling), from the Canadian Institute for Cybersecurity CIC-IDS2017 page.

| Day | Traffic Used | Class Names |
|-----------|----------------------------------------------------------------------|-------------------|
| Wednesday | Benign, DoS Hulk, GoldenEye, Slowloris, Slowhttptest (Heartbleed excluded) | benign, dos |
| Friday | Bot, PortScan, DDoS (3 CSVs: Morning, Afternoon-PortScan, Afternoon-DDoS) | bot, portscan, ddos |
| Tuesday | FTP-Patator, SSH-Patator | bruteforce |

Monday (benign only) and Thursday (web attacks, infiltration) are skipped.

CIC-IDS2017 is known to have labelling flaws (a buggy CICFlowMeter that splits one connection into several flow rows, and mislabelled attacks). 

The authors of the WTMC 2021 paper released a **fixed** version (repaired tool, regenerated CSVs, same pcaps). We use:

- the **original** CSVs for the main results (what every task builds on), and
- the **fixed** CSVs as a replication, to check that our conclusions do not depend on the noisy labels (see "Replication on the fixed CIC-IDS2017 release" below and `ml_training/DATA.md`).

The cross-dataset requirement is covered by a leave-one-day-out test instead of the UNSW-NB15 (huge pcaps)

Then run, from the repo root, in order:

1. Extract header features (tshark, about 15 min per day):
`python3 ml_training/src/extract.py shared/data/Wednesday-WorkingHours.pcap -o ml_training/output/wed_full.parquet`

2. Label packets. Pass the CSVs in a fixed order and reuse that order later (Friday has 3):
`python3 ml_training/src/label.py ml_training/output/wed_full.parquet "shared/data/TrafficLabelling/Wednesday-workingHours.pcap_ISCX.csv" -o ml_training/output/wed_labelled.parquet`

`python3 ml_training/src/label.py ml_training/output/fri_full.parquet "shared/data/TrafficLabelling/Friday-WorkingHours-Morning.pcap_ISCX.csv" "shared/data/TrafficLabelling/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX" "shared/data/TrafficLabelling/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX" -o ml_training/output/fri_labelled.parquet`

`python3 ml_training/src/label.py ml_training/output/tue_full.parquet "shared/data/TrafficLabelling/Tuesday-workingHours.pcap_ISCX.csv" -o ml_training/output/tue_labelled.parquet`

*Fixed-dataset replication (optional):* 
`python3 ml_training/src/label_fixed.py ml_training/output/wed_full.parquet "shared/data/fixed/Wednesday-WorkingHours.csv" -o ml_training/output/wedfix_labelled.parquet` (same for Friday and Tuesday; then train/evaluate with a `*fix_labelled.parquet` file and write to separate output files so the headline files are not overwritten).

3. Check labels against CIC's own packet counts (see "Label Validation"):
`python3 ml_training/src/spotcheck.py ml_training/output/wed_labelled.parquet "shared/data/TrafficLabelling/Wednesday-workingHours.pcap_ISCX.csv" --attacker 10

(Friday needs the same CSV order as step 2)

4. Train a Tree:
`python3 ml_training/src/tree.py ml_training/output/wed_labelled.parquet ml_training/output/fri_labelled.parquet --drop ttl,sport --depth 14`

`--frac 0.1` for a quick run.
`--clean` is the label-noise sensitivity run

5. Build the Oracle cache (one-time):
`ml_training/src/oracle.py build ml_training/output/wed_labelled.parquet --out ml_training/output/oracle_cache.npz`

6. `python3 ml_training/src/experiments.py` (bit grid, depth sweep, shuffle tests),
`python3 ml_training/src/sensitivity.py`,
`python3 ml_training/src/crossday.py`,
`python3 ml_training/src/export_results.py` (appends to `shared/interfaces/results.csv`),
`python3 ml_training/src/plots.py` (figures in `ml_training/output/plots`)

Trained trees are in `ml_training/models/` (`model.json` format, compiled by Task 3).


## Key decisions
- 7 header-only features: `pkt_len`, `proto`, `sport`, `dport`, `tcp_flags`, `ttl`, `tcp_win` (see `shared/interfaces/features.yaml`)
- Quantisation = Truncation: Keep the top b bits (`x >> (width - b)`). Top bits carry magnitude and are what TCAM prefix matching can use.
"16 bits" means native precision (capped at each feature's width). 
The clip-scale comparison from the spec was dropped by team decision.
- Labelling: packets matched to CSV flows by endpoints + time. The CSV clock is 12-hour without AM/PM, UTC-3, minute resolution. Packets in conflicting-label groups (ambiguous), ICMP/IGMP (unmatched) and Heartbleed are excluded.
- Split by flow (60/20/20), never by packet. Balanced sampling plus balanced class weights. Headline metric: macro-F1 (always predicting benign scores about 0.45-0.49).
- Binary model: class 0 benign, class 1 attack. The attack type stays in the label column so recall per attack type is reported. (The spec asks for 3-5 classes; this is a documented deviation.)
- Three feature sets, because two features fingerprint the lab: `all_features`; `no_ttl_sport` (main honest model: TTL and source port identify the single attacker machine 172.16.0.1); `no_ttl_sport_win` (also drops `tcp_win`, which carries about 80% of the importance in the honest model and may also be a stack fingerprint).
- `proto` is never used by the tree: all attacks are TCP and UDP packets have `tcp_flags = 0` and `tcp_win = 0`, so those features give the same split.

## Results (macro-F1, test = unseen flows)
Wednesday + Friday:

| Model | 16 bits | 8 bits | 6 bits | 4 bits |
|---|---|---|---|---|
| All features (depth 8, 74 leaves) | 0.985 | 0.977 | 0.977 | 0.941 |
| no ttl/sport (depth 14, 708 leaves) | 0.960 | 0.858 | 0.719 | 0.726 |
| no ttl/sport/tcp_win (depth 8) | 0.773 | 0.627 | 0.697 | 0.703 |

Wednesday + Friday + Tuesday:

| Model | 16 bits | 8 bits | 6 bits | 4 bits |
|---|---|---|---|---|
| All features (depth 8, 74 leaves) | 0.974 | 0.974 | 0.974 | 0.975 |
| no ttl/sport (depth 14, 708 leaves) | 0.947 | 0.817 | 0.672 | 0.689 |
| no ttl/sport/tcp_win (depth 8) | 0.757 | 0.590 | 0.661 | 0.665 |

- **Shortcut tests:** Shuffling `ttl` in the test set drops the all-features model to 0.505 (0.514 with Tuesday); shuffling `tcp_win` drops the honest model to 0.581 (0.531).
- **Depth:** Honest model at 16 bits: depth 8 = 0.939 (107 leaves), 10 = 0.951, 12 = 0.956, 14 = 0.960 (708 leaves). Depth is part of Task 4's memory trade-off.
- **Sensitivity (one feature truncated at a time, honest model):** `tcp_win` is the most sensitive (0.960 / 0.877 / 0.764 at 16 / 8 / 4 bits);
  `dport` is fine down to 8 bits then falls to 0.910 at 6; `pkt_len` barely matters (0.951 at 2 bits); `proto` is unused.
- **Mixed precision beats uniform:** Honest model, depth 14: uniform 8 bits = 0.858 (32 swept bits) vs {tcp_win 12, dport 8, pkt_len 4, proto 2} = 0.924 with 26 bits.
  Task 3's allocator and prefix-aligned trainer build on this (`ml_training/output/task1_savings.csv`: aligned k=4 gives about 42% fewer table entries for -0.009 macro-F1 at 16 bits).
- **Per attack type** (3-day tree, depth 14): recall about 0.998-1.0 for dos, ddos, portscan and bruteforce; bot is weak (about 0.67).
- **Cross-day (leave one day out, 16 bits, all / no ttl+sport / no ttl+sport+win):** Wed 0.956 / 0.508 / 0.664, Fri 0.710 / 0.469 / 0.486, Tue 0.652 / 0.531 / 0.505.

The honest model does not transfer to an unseen day (it also meets unseen attack types). All-features transfers best only because the same attacker machine appears every day.

## Label Validation (`ml_training/src/spotcheck.py`)

We cannot trust "99.98% matched" alone, so the script samples about 40 flows per day (stratified by label, plus benign flows that involve 172.16.0.1)
and compares the packets we assigned to each flow with CIC's own Total Fwd + Total Backward Packets.
We checked 149 flows (Wed 49, Fri 50, Tue 50); 89 matched within tolerance (max of 2 packets or 20%).

Pass the CSVs in the same order as in `label.py` (Friday has 3).
 
- Heartbleed, port scan and most real flows match within a packet or two, and first-packet times fall inside the expected minute (confirms the clock and UTC-3 handling).
- Most failures are CICFlowMeter splitting one connection into a main row and a 2-3 packet tail row with the same addresses and start minute.
  Our minute-resolution matcher then gives all packets to one of the two rows. If both rows share a label this is harmless.
- When the rows have different labels, attack packets can be labelled benign: about 1.07% (Wed), 0.25% (Tue) and 5.49% (Fri) of packets sit in such overlapping rows, about 2% overall.
- This was a real problem on Friday and a small one on Wednesday and Tuesday (see the fixed-dataset check below).

## Replication on the Fixed CIC-IDS2017 Release
Engelen, Rimmer and Joosen (WTMC 2021) re-ran a repaired CICFlowMeter on the same pcaps. The fix splits flows correctly, adds an "X - Attempted" label for flows with no payload, and ships one CSV per day. Details and the download note are in `ml_training/DATA.md`.

`ml_training/src/label_fixed.py` labels our packets from those CSVs (it estimates the clock offset itself; the fixed CSVs are UTC+2). `spotcheck.py --fixed` repeats the check.

| | Original CSVs | Fixed CSVs |
|---|---|---|
| Spot-check match (Wed / Fri / Tue) | 28/49, 27/50, 34/50 | 49/49, 46/50, 50/50 |
| Overlapping rows with different labels | 2.56% / 8.46% / 0.72% of rows | 0 on all days |
| Benign packets from 172.16.0.1 | Wed 87k, Fri 138k, Tue 6.7k | Wed 79k, Fri 9k, Tue 6.8k |
| Per-day tree FP rate (depth 8, no ttl/sport) | 1.02% / 2.59% / 0.63% | 0.93% / 1.49% / 0.90% |
| Per-day macro-F1 | 0.984 / 0.938 / 0.903 | 0.985 / 0.973 / 0.925 |

- **Friday had real label noise:** benign attacker-address packets fell from 138,497 to 9,238 and the Friday false-positive rate dropped from 2.59% to 1.49%.
- **Wednesday was mostly genuine:** about 79k benign packets from 172.16.0.1 remain, so the model flagging them is largely a real hard-negative effect, not a label error.
- **Bot recall stays near 0.73 on both label sets:** this is a real feature limitation (header-only features cannot see bot behaviour), not noise.
- Tuesday's FP rate rose slightly (0.63% to 0.90%); we have not explained it. Its F1 also rose because formerly ambiguous packets are now kept, so the class mix changed. Macro-F1 across the two label sets is not strictly comparable, FP rate is the cleaner comparison.

- Pooled three-day grid on the fixed labels (`task1_results_fixed.csv`, `fig7_fixed.png`), macro-F1 at 16 / 8 / 6 / 4 bits:
 
| Model | Original | Fixed |
|---|---|---|
| All features | 0.974 flat | 0.997 / 0.987 / 0.987 / 0.983 (depth 12) |
| no ttl/sport (depth 14) | 0.947 / 0.817 / 0.672 / 0.689 | 0.960 / 0.838 / 0.705 / 0.708 |
| no ttl/sport/tcp_win (depth 8) | 0.757 / 0.590 / 0.661 / 0.665 | 0.781 / 0.619 / 0.684 / 0.682 |

The plots on both label sets are the same with the fixed labels being 1-3 points higher.

Shuffling `ttl` still collapses the all-features model (0.576 fixed vs 0.514), and shuffling `tcp_win` collapses the honest model (0.533 vs 0.531).

At depth 8, the all-features fixed run was erratic (cleaner labels need a deeper tree), so it was rerun at depth 12.

**NOTE:** 
1. The original-label run (tables above, `shared/interfaces/results.csv`, Task 3 and Task 4 numbers) stays the headline so every task uses the same data.
The fixed-label run is a replication that shows the conclusions largely do not depend on the noisy labels. We did not append fixed-label rows to `results.csv`.

2. Earlier drafts of this README claimed that `--clean` (dropping benign attacker-address packets) bounds the label noise at about +0.014 macro-F1, and that these packets were probably mislabelled. The fixed-label comparison shows that was too strong: `--clean` also removes genuine hard negatives (legitimate traffic through 172.16.0.1). Treat `--clean` as a sensitivity run only.

## Limitations
- Binary classes; clip-scale quantizer comparison dropped; UNSW-NB15 not used.
- Honest macro-F1 depends heavily on the feature set (about 0.77 to 0.96 at full precision), and the honest model does not transfer across days.
- `tcp_win` may be a lab fingerprint.
- Ambiguous packets are excluded (this biases the data slightly toward cleaner attack flows). Benign/attack label noise on the attacker address is unresolved (see above).
- Header-only features cannot separate Bot traffic well (recall about 0.73 on both label sets).
- Depths were tuned on Wednesday + Friday and not re-tuned for the three-day runs. Runs on a sampled share of flows (`--frac`) are noisy.

## AI Assistance
Task 1 was built with AI-assistance from Claude (Anthropic). 

Claude was used to explain the dataset and methods, and wrote and debugged most of the scripts in `ml_training/src`.

Any, and all, AI-assisted code is marked with a comment at the top of the each file.

We ran every script ourselves and made the design decisions: the feature set, dropping `ttl`/`sport` as lab fingerprints, dropping the clip-scale quantizer, hand-checking labels against CIC's packet counts, and replicating on the fixed dataset.