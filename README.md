# Quantized In-Network Traffic Classification in P4

[![CI](https://github.com/hitmanguy/ACN-quantized-classifier-p4switch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hitmanguy/ACN-quantized-classifier-p4switch/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![P4_16](https://img.shields.io/badge/P4__16-BMv2%20%7C%20Mininet-orange.svg)](https://p4.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IDS2017-6f42c1.svg)](https://www.unb.ca/cic/datasets/ids-2017.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This project trains quantized decision trees on packet-header features, compiles them into **minimal ternary match-action tables with formal equivalence proofs**, and runs them **directly inside a P4/BMv2 switch data plane**. Every packet is classified and forwarded, marked, or dropped in the switch without a per-packet trip to a controller.

**Core research question:** *How few bits can each header feature keep before classification quality degrades, and how much TCAM/SRAM memory does that save on a programmable switch?*

<p align="center">
  <a href="https://youtu.be/1VgohNhG3CY">
    <img src="https://img.youtube.com/vi/1VgohNhG3CY/hqdefault.jpg" alt="Watch the Live P4 Switch Demo on YouTube" width="460">
  </a>
  <br>
  <sub><b>Watch the live demo:</b> <a href="https://youtu.be/1VgohNhG3CY">youtu.be/1VgohNhG3CY</a></sub>
</p>

---

## Key Results at a Glance

| Benchmark | Headline Result | Baseline / Comparison |
| :--- | :--- | :--- |
| **TCAM Memory Compression** | **−79.5% TCAM bits** (`3,616` vs `17,624` bits) | `156` optimized vs `528` naive entries (Wed d8, honest); **−59.7% to −69.1%** across all compiled models |
| **Prefix-Aligned Training (`k=6`)** | **0.902 Macro-F1** at `4,072` TCAM bits | Post-hoc rounding collapses to **0.526 Macro-F1 (+37.7 pts)**; saves **−59.5%** TCAM bits vs unaligned (`10,056`) |
| **Prefix-Aligned Training (`k=4`)** | **0.930 Macro-F1** at `6,400` TCAM bits | Post-hoc rounding drops to **0.615 Macro-F1 (+31.5 pts)** |
| **Mixed-Precision Bit Allocation** | **0.924 Macro-F1** with `26` swept bits | Uniform 8-bit: **0.858 Macro-F1** with `32` bits (**+6.6 pts**, **18.8% fewer bits**) |
| **In-Switch vs. Reactive Controller** | **0.69–0.84 ms** median time-to-drop | Controller: **1.34–2.76 ms** (**1.9×–3.4× faster** in BMv2/Mininet) |
| **Formal Equivalence Proof (`P1–P4`)** | **100% verified** (incl. `9,125` leaf-code checks on d8) | Plus **82/82 exact frame agreement** on live BMv2 switch |
| **Live Capture Replay (Friday PCAP)** | **94.06% Accuracy / 0.770 Macro-F1** | `12,328` replayed packets (pooled model, run `bmv2-bf713325ddc2`) |

> **Why Macro-F1 instead of Accuracy?** ~88% of CIC-IDS2017 traffic is benign, so always predicting *benign* already scores ~88% accuracy while scoring only ~0.45–0.49 macro-F1. Macro-F1 weights benign and attack classes equally, so a model must catch attacks to score well.

---

## Visual Results

<table>
  <tr>
    <td align="center" width="50%">
      <img src="hardware_analysis/output/plots/fig1_compiler_savings.png" alt="Naive vs. Optimized TCAM Footprint" width="100%">
      <br><sub><b>Compiler Savings:</b> −60% to −80% TCAM bits via prefix optimization &amp; thermometer encoding.</sub>
    </td>
    <td align="center" width="50%">
      <img src="hardware_analysis/output/plots/fig3_accuracy_vs_memory.png" alt="Macro-F1 vs. TCAM Footprint and Prefix-Aligned Training" width="100%">
      <br><sub><b>Quality vs. Memory:</b> Quantization trade-offs &amp; prefix-aligned training vs. post-hoc rounding.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="hardware_analysis/output/plots/fig2_tcam_vs_direct_crossover.png" alt="Analytical Hardware Cost: TCAM vs. Direct SRAM LUT" width="100%">
      <br><sub><b>Hardware Crossover:</b> 16T-TCAM vs. 6T-SRAM direct lookup table transistor-equivalent area.</sub>
    </td>
    <td align="center" width="50%">
      <img src="hardware_analysis/output/plots/fig4_switch_vs_controller.png" alt="BMv2 In-Switch Drop vs. Reactive Controller Latency" width="100%">
      <br><sub><b>Mitigation Latency:</b> First-packet in-switch drop vs. P4Runtime reactive controller (BMv2/Mininet).</sub>
    </td>
  </tr>
</table>

---

## System Architecture

### End-to-End Flow

```mermaid
flowchart LR
    D[("CIC-IDS2017<br/>PCAPs + Flow CSVs")] --> M1["ml_training/<br/>Extract · Label · Quantize<br/>Train Decision Trees"]
    M1 -- "features.yaml<br/>model.json" --> M3["tcam_compiler/<br/>Range→TCAM · Thermometer<br/>Proof (P1–P4) · Allocator"]
    M3 -- "tables.json" --> M2["p4_switch/<br/>BMv2 / Mininet P4 Switch<br/>Verify · Fuzz · Compare"]
    M1 -- "results.csv" --> M4["hardware_analysis/<br/>16T TCAM vs 6T SRAM Model<br/>Plots · Trade-offs · Demo"]
    M3 -- "cost columns" --> M4
    M2 -- "latency rows" --> M4
```

Modules communicate exclusively through frozen schemas in [`shared/interfaces/`](shared/interfaces/) (`features.yaml`, `model.json`, `tables.json`, `results.csv`), keeping each stage independently testable.

### P4 Data-Plane Pipeline (`p4_switch/p4/classifier.p4`)

```mermaid
flowchart LR
    P["Parser<br/>Eth / IPv4 (opt-aware)<br/>TCP / UDP"] --> Q["Quantize<br/>x >> (width - b)"]
    Q --> F["7 Feature Tables<br/>tbl_pkt_len · tbl_proto<br/>tbl_sport · tbl_dport<br/>tbl_tcp_flags · tbl_ttl<br/>tbl_tcp_win"]
    F -- "8-bit range codes" --> DEC["tbl_decision<br/>Ternary over 7 codes<br/>(thermometer/binary)"]
    DEC -- "class_id" --> POL["tbl_policy<br/>Exact Match"]
    POL --> ACT["Verify: mark DSCP<br/>Mitigate: forward / drop"]
```

Seven stateless packet-header fields are used, with **no payloads and no per-flow state**. In mitigation mode, attacks are dropped directly in the data plane with per-probe drop counters (`drops[ipv4.identification[11:0]]`). In the controller baseline, misses on `tbl_flow` are punted over P4Runtime (port `255`) to a Python controller that installs a reactive allow/drop rule.

---

## Repository Map

```text
ACN_Project_Proposal.pdf     Original project proposal
requirements.txt             Pinned Python 3.11 environment
shared/
  README.md                  Interface contract across modules
  interfaces/                features.yaml, model.json, tables.json, results.csv
  data/                      CIC-IDS2017 downloads (gitignored)
ml_training/                 Dataset extraction, packet labeling, quantization-aware training
  src/                       extract, label, tree, oracle, experiments, plots, crossday, ...
  models/                    Exported trees in model.json format
  output/                    CSVs, plots, and label spot-checks
  tests/                     Quantizer unit tests
tcam_compiler/               Tree-to-TCAM compiler, formal proof, and bit-width allocator
  src/                       compile, range2tcam, decision, emulator, verify, cost,
                             aligned_tree, allocator, savings, fill_costs
  tests/                     Equivalence proof & optimizer test suite
p4_switch/                   P4_16 switch program, Mininet topology, controller & harness
  p4/classifier.p4           Data-plane pipeline (v1model / BMv2)
  SEAM.md                    Switch table/key/action/counter contract
  build.py, loader.py        Compile P4, validate & install tables via P4Runtime
  run.py                     CLI: ping, verify, compare, fuzz, cli, controller
  controller/baseline.py     Reactive P4Runtime controller baseline
  harness/                   Replay, results writer, timing comparison, differential fuzzer
  topology/lab.py            Mininet lab (h1–h4 -> s1 -> s2 -> h5)
  docker/                    Containerized P4 toolchain (Dockerfile, run.sh)
  tests/                     Unit tests + opt-in live BMv2 tests
hardware_analysis/           16T-TCAM vs. 6T-SRAM cost model, plots & 1-command demo
  analyze.py, demo.py        Report generator and live demo
  hardware_model.py          Analytical TCAM/SRAM crossover model
  output/                    model_costs.csv, crossover.csv, tradeoff_summary.md, plots/
  tests/                     Cost-model & analysis unit tests
```

---

## Detailed Benchmarks

### 1. Classification Quality vs. Quantization (Unseen Flows, Wed + Fri)

| Feature Set & Depth | 16 bits | 8 bits | 6 bits | 4 bits |
| :--- | ---: | ---: | ---: | ---: |
| `all_features` (d8) | 0.985 | 0.977 | 0.977 | 0.941 |
| `no_ttl_sport` (d14, honest) | 0.960 | 0.858 | 0.719 | 0.726 |
| `no_ttl_sport_win` (d8) | 0.773 | 0.627 | 0.697 | 0.703 |

- **Lab-fingerprint check:** Shuffling `ttl` in the test set drops `all_features` macro-F1 from `0.985` to **`0.505`**, confirming why excluding `ttl` and `sport` is essential for an honest evaluation.
- **Mixed precision:** For the honest depth-14 model, `{tcp_win: 12, dport: 8, pkt_len: 4, proto: 2}` reaches **`0.924` Macro-F1** with `26` total swept bits vs. **`0.858`** at uniform 8 bits (`32` bits).

### 2. Compiled Table Footprint & Hardware Estimate

| Model | Leaves | Optimized Entries (Feat / Dec) | Naive Entries | TCAM Bits (Saved) |
| :--- | ---: | ---: | ---: | ---: |
| Wed d5 (`all_features`) | 12 | 28 (24 / 4) | 85 | **536 (−69.1%)** |
| Wed d8 (`no_ttl_sport`) | 67 | 156 (127 / 29) | 528 | **3,616 (−79.5%)** |
| Wed + Fri + Tue d14 (honest) | 486 | 2,809 (852 / 1,957) | 6,783 | **123,080 (−60.4%)** |
| Wed + Fri d14 (honest) | 491 | 2,835 (819 / 2,016) | 6,820 | **125,864 (−59.7%)** |

### 3. Analytical TCAM vs. Direct SRAM Crossover (8-bit Range Code)

| Feature Entries `N` | Direct LUT Cheaper Up To | Exact Crossover `W*` |
| ---: | ---: | ---: |
| 16 | ≤ 4 bits | 4.62 |
| 40 | ≤ 6 bits | 6.38 |
| 64 | ≤ 7 bits | 7.23 |
| 128 | ≤ 8 bits | 8.44 |
| 256 | ≤ 9 bits | 9.62 |
| 577 | ≤ 10 bits | 10.98 |

### 4. Prefix-Aligned Training vs. Post-Hoc Rounding (Wed + Fri d8, 16-bit)

| Method | `k` | Macro-F1 | Ternary Entries | TCAM Bits |
| :--- | ---: | ---: | ---: | ---: |
| normal | 0 | 0.93943 | 322 | 10,056 |
| aligned | 0 | 0.93944 | 286 | 9,096 |
| rounded | 2 | 0.83432 | 221 | 6,984 |
| **aligned** | **2** | **0.93861** | 325 | 12,504 |
| rounded | 4 | 0.61540 | 160 | 5,088 |
| **aligned** | **4** | **0.93006** | **187** | **6,400** |
| rounded | 6 | 0.52558 | 43 | 968 |
| **aligned** | **6** | **0.90238** | **127** | **4,072** |

### 5. BMv2 In-Switch Drop vs. Reactive Controller Latency

| Dataset | Depth | In-Switch (ms) | Reactive Controller (ms) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `cic-ids2017-wednesday` | 5 | **0.837** | 2.353 | **2.8×** |
| `cic-ids2017-wednesday` | 8 | **0.704** | 2.384 | **3.4×** |
| `cic-ids2017-wednesday-friday` | 14 | **0.702** | 2.759 | **3.9×** |
| `cic-ids2017-wednesday-friday` | 14 | **0.689** | 1.335 | **1.9×** |

---

## Quick Start & Reproduction

```bash
conda create -n ACN python=3.11 -y
conda activate ACN
pip install -r requirements.txt

# One-command live demo (compile + formal proof + emulate + cost summary in <1 s)
python -m hardware_analysis.demo

# Regenerate trade-off CSVs, summary markdown, and all 4 report figures
python -m hardware_analysis.analyze
```

<details>
<summary><b>Full module-by-module reproduction &amp; Docker P4 lab commands</b></summary>
<br>

**ML Training (`ml_training/`):** download CIC-IDS2017 into `shared/data/`, then follow the numbered steps in [`ml_training/README.md`](ml_training/README.md).

**TCAM Compiler & Proof (`tcam_compiler/`):**
```bash
python -m tcam_compiler.src.compile shared/interfaces/model.json -o tcam_compiler/output/tables.json
python -m pytest tcam_compiler/tests -k "not d14"     # fast proof suite (~75 s)
python -m pytest tcam_compiler/tests                  # full suite including d14 (~5 min)
python -m tcam_compiler.src.fill_costs --cache <cache.npz> --dataset cic-ids2017-wednesday-friday
```

**P4 Switch & Mininet Lab (`p4_switch/`, Linux + Docker):**
```bash
sudo docker build -f p4_switch/docker/Dockerfile -t acn-p4 .
p4_switch/docker/run.sh bash
python -m p4_switch.build && python -m p4_switch.build --sweep
python -m p4_switch.run ping
python -m p4_switch.run verify
python -m pytest -q p4_switch/tests
```
See [`p4_switch/README.md`](p4_switch/README.md) for pooled-model verify, `compare`, `fuzz`, and Friday replay commands.

**Hardware Analysis (`hardware_analysis/`):**
```bash
python -m pytest hardware_analysis/tests ml_training/tests
```

</details>

---

## Correctness Verification

**Formal table-to-tree equivalence (`tcam_compiler/src/verify.py`):**
- **P1:** No overlapping ternary entries share a priority, and masks fit declared key widths.
- **P2:** Every feature table returns the exact range code for every input in `[0, 2^b)`.
- **P3:** For every leaf of the original tree, `tbl_decision` returns that leaf's class for every code combination its region can produce.
- **P4:** Exhaustive brute-force cross-check whenever the input space is ≤ `2^20` points.
- Negative tests deliberately inject wrong codes, wrong classes, missing entries, and priority ties to confirm the proof rejects them.

**Data-plane verification (`p4_switch/`):**
- `verify` replays 82 deterministic frames (TCP, UDP, ICMP, IPv4 options, fragments) and checks DSCP marks and IPv4 checksums against the Python tree (`82/82` exact agreement).
- `fuzz` runs differential fuzzing on valid and deliberately malformed frames against a Python reference implementation.
- Opt-in live BMv2 integration suite (`ACN_BMV2=1`).

---

## Key Limitations & Lessons Learned

- **Timing bug caught & fixed:** An earlier version of `compare` resent every probe on the in-switch path too, flooding BMv2's queue and making the switch appear 8× slower (`10.4 ms` vs `1.3 ms`). Sending each probe once eliminated the artifact.
- **Cross-day generalization:** Header-only models depend heavily on feature choice (`tcp_win` may carry lab fingerprints) and degrade on unseen days.
- **Binary classes & Bot recall:** Reports aggregate attacks into binary benign-vs-attack (keeping per-attack recall in labels); header-only Bot recall is ~0.73.
- **8-bit range-code ceiling:** 9 deep, high-precision trees exceeded the 255-code limit on `dport` (291–798 ranges) and are explicitly reported as not fitting.
- **Parser hardening gap:** Differential fuzzing showed the BMv2 parser is more lenient than the Python reference on malformed/truncated frames with bad length fields; the table proof covers match-action logic, not parsing.
- **BMv2 vs. ASIC latency:** Timings reflect lab emulation over virtual links with P4Runtime polling overhead, not physical switch-ASIC nanosecond latency.
- **Allocator evaluation:** Mixed-precision configurations were scored on the same held-out set used for search; final numbers should be re-scored on an unseen split.
- **Dataset labels:** Primary numbers use original CIC-IDS2017 labels so all modules share one dataset; fixed-label replication is documented in [`ml_training/README.md`](ml_training/README.md).

---

## Documentation Index

- [`shared/README.md`](shared/README.md): Cross-module interface contracts (`features.yaml`, `model.json`, `tables.json`, `results.csv`)
- [`ml_training/README.md`](ml_training/README.md) & [`ml_training/DATA.md`](ml_training/DATA.md): Extraction, labeling, spot-checks, and fixed-label replication
- [`tcam_compiler/README.md`](tcam_compiler/README.md): Range-to-TCAM compiler, thermometer codes, proofs, and allocator
- [`p4_switch/README.md`](p4_switch/README.md) & [`p4_switch/SEAM.md`](p4_switch/SEAM.md): P4 pipeline contract, Mininet lab, verification, fuzzing, and Docker setup
- [`hardware_analysis/README.md`](hardware_analysis/README.md) & [`hardware_analysis/output/tradeoff_summary.md`](hardware_analysis/output/tradeoff_summary.md): TCAM/SRAM crossover model and generated summary tables

---

## AI Assistance

AI tools (Claude, Anthropic) assisted in parts of the project. Files with AI-assisted code carry a comment at the top, and individual module READMEs document where AI assistance was used. All AI-assisted changes were reviewed and executed by the contributors.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Sahil Chauhan & contributors.
