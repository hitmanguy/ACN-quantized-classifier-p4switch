# Task 1: Dataset pipeline & quantization-aware tree training

Builds per-packet header features from CIC-IDS2017, labels them from the flow CSVs, trains
depth-limited decision trees on bit-truncated features, and measures accuracy vs bits.

Data (not in the repo, download separately into `shared/data/`):
- CIC-IDS2017 `Wednesday-WorkingHours.pcap` and the `GeneratedLabelledFlows` CSVs (TrafficLabelling), from the Canadian Institute for Cybersecurity CIC-IDS2017 page.
- Expected layout: shared/data/Wednesday-WorkingHours.pcap, shared/data/TrafficLabelling/Wednesday-workingHours.pcap_ISCX.csv

Then run, from the repo root, in order:

1. `python3 task1/src/extract.py shared/data/Wednesday-WorkingHours.pcap -o task1/output/wed_full.parquet` (~15 min, 13.7M rows)
2. `python3 task1/src/label.py task1/output/wed_full.parquet "Wednesday-workingHours.pcap_ISCX.csv" -o task1/output/wed_labelled.parquet`
3. `python3 task1/src/tree.py task1/output/wed_labelled.parquet --bits 16 [--drop ttl,sport]` (trains, tunes depth, writes model.json)
4. `python3 task1/src/oracle.py build task1/output/wed_labelled.parquet` (one-time cache for the oracle)
5. `python3 task1/src/experiments.py` then `python3 task1/src/plots.py`

Task 4 uses `from task1.src.oracle import evaluate`.

## Key decisions
- 7 header-only features (see `shared/interfaces/features.yaml`); quantization = truncation (keep top b bits).
- Labelling: packets matched to CSV flows by endpoints + time. CSV clock is 12-hour without AM/PM, UTC-3, minute resolution. Ambiguous packets (conflicting flow labels), Heartbleed, ICMP/IGMP are excluded.
- Split by flow (60/20/20), never by packet. Metric: macro-F1.
- Two feature sets: all features, and without `ttl`/`sport`, because the first model relies almost entirely on them, which fingerprints the lab's attacker machine.

## Results (Wednesday, benign vs DoS)
| Model | Full precision | 8 bits | 6 bits | 4 bits |
|---|---|---|---|---|
| All features (depth 5) | 0.999 | 0.991 | 0.991 | 0.991 |
| Without ttl/sport (depth 8) | 0.984 | 0.858 | 0.768 | 0.758 |

With TTL randomized in the test set, the all-features model drops to macro-F1 0.539.

## Not done yet
- Only Wednesday was used. Other days (Tuesday brute force, Friday port scan) and the UNSW-NB15 cross-dataset test are future work.
- Prefix-aligned tree training and the 50-flow hand spot-check of labels.
