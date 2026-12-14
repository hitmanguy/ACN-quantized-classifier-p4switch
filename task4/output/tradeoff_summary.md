# Task 4 Trade-Off Summary

## 1. Compiled Model Footprint & Hardware Estimate

| Model | Leaves | Opt Entries (Feat / Dec) | Naive Entries | Opt TCAM Bits (Saved %) | Hybrid Area Saving |
|---|---:|---:|---:|---:|---:|
| wed d5 (all) | 12 | 28 (24/4) | 85 | 536 (-69.1%) | -0.0% |
| wed d8 (honest) | 67 | 156 (127/29) | 528 | 3,616 (-79.5%) | -0.0% |
| wed+fri+tue d14 (honest) | 486 | 2809 (852/1957) | 6783 | 123,080 (-60.4%) | -0.0% |
| wed+fri d14 (honest) | 491 | 2835 (819/2016) | 6820 | 125,864 (-59.7%) | -0.0% |

## 2. Analytical TCAM vs. Direct SRAM Crossover (8-bit range code)

| Feature Entries N | Direct LUT cheaper up to (bits) | Exact Crossover W* |
|---:|---:|---:|
| 16 | <= 4 bits | 4.62 |
| 40 | <= 6 bits | 6.38 |
| 64 | <= 7 bits | 7.23 |
| 128 | <= 8 bits | 8.44 |
| 256 | <= 9 bits | 9.62 |
| 577 | <= 10 bits | 10.98 |

## 3. Prefix-Aligned Training Highlights (Wed+Fri d8, 16-bit)

| Method | k | Macro-F1 | Ternary Entries | TCAM Bits |
|---|---:|---:|---:|---:|
| normal | 0 | 0.93943 | 322 | 10,056 |
| rounded | 0 | 0.93943 | 322 | 10,056 |
| aligned | 0 | 0.93944 | 286 | 9,096 |
| normal | 2 | 0.93943 | 322 | 10,056 |
| rounded | 2 | 0.83432 | 221 | 6,984 |
| aligned | 2 | 0.93861 | 325 | 12,504 |
| normal | 4 | 0.93943 | 322 | 10,056 |
| rounded | 4 | 0.6154 | 160 | 5,088 |
| aligned | 4 | 0.93006 | 187 | 6,400 |
| normal | 6 | 0.93943 | 322 | 10,056 |
| rounded | 6 | 0.52558 | 43 | 968 |
| aligned | 6 | 0.90238 | 127 | 4,072 |

## 4. BMv2 In-Switch vs. Reactive Controller Latency

| Dataset | Depth | In-Switch (ms) | Controller (ms) |
|---|---:|---:|---:|
| cic-ids2017-wednesday | 5 | 0.837147 | 2.352600 |
| cic-ids2017-wednesday | 8 | 0.703503 | 2.383587 |
| cic-ids2017-wednesday-friday | 14 | 0.702220 | 2.759464 |
| cic-ids2017-wednesday-friday | 14 | 0.688624 | 1.335405 |
