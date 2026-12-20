# Task 4 — Hardware Cost Model, Trade-Off Analysis & Live Demo

Produces the final cross-task figures, analytical TCAM-vs-SRAM crossover study, and a
single-command live demo from `shared/interfaces/results.csv`, `ml_training/`, and `tcam_compiler/`.

*(Note: NanGate45 RTL synthesis was replaced by the analytical 16T-TCAM vs. 6T-SRAM LUT
crossover model evaluated on the real compiled entry counts from Task 3.)*

## Run it (from repo root)

```bash
conda activate ACN

# 1. Live viva demo (~1 s: compiles d8 model, runs P1-P3 proof, emulates packets, shows summary)
python -m hardware_analysis.demo

# Optional: run demo on d14 model (skipping the ~3.5 min proof check)
python -m hardware_analysis.demo --model ml_training/models/model_b16_d14_drop-ttl-sport_wed-fri.json --skip-proof

# 2. Generate all CSVs, tradeoff_summary.md, and report plots into hardware_analysis/output/
python -m hardware_analysis.analyze

# 3. Run Task 4 tests
pytest hardware_analysis/tests
```

## Outputs (`hardware_analysis/output/`)
- `model_costs.csv`: compiled entries, TCAM bits, naive vs. optimized savings, and hybrid area across all `ml_training/models/*.json`.
- `crossover.csv`: `16T` TCAM vs. direct `6T`-SRAM LUT area and lookup energy across `W in {2,4,6,8,10,12,16}`.
- `tradeoff_summary.md`: report-ready Markdown summary tables.
- `plots/fig1_compiler_savings.png`: Naive vs. Task 3 optimized TCAM bits & feature/decision entry breakdown.
- `plots/fig2_tcam_vs_direct_crossover.png`: Analytical TCAM vs. direct SRAM area crossover vs. bit-width `W`.
- `plots/fig3_accuracy_vs_memory.png`: Macro-F1 vs. uniform bits / TCAM bits and prefix-aligned vs. rounded comparison.
- `plots/fig4_switch_vs_controller.png`: BMv2 in-switch vs. reactive controller median mitigation latency (generated when `mitigation_ms` rows are present in `results.csv`).
