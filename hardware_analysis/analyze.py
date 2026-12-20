"""Generate cross-task trade-off tables, hardware crossover data, and report figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.cost import entry_cost
from tcam_compiler.src.tree_parse import count_nodes, load_model

from .hardware_model import (
    CODE_BITS,
    crossover_sweep,
    crossover_width,
    direct_area,
    hybrid_table_cost,
    tcam_area,
)


def _float(val):
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _short_model_label(path: Path, model: dict) -> str:
    ds = (model.get("dataset") or "").replace("cic-ids2017-", "")
    short_ds = "+".join(p[:3] for p in ds.split("-") if p) or path.stem
    tag = "honest" if "drop-ttl-sport" in path.stem else "all"
    return f"{short_ds} d{model.get('depth', '?')} ({tag})"


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def collect_model_costs(models_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(models_dir.glob("*.json")):
        model = load_model(path)
        _, leaves = count_nodes(model["tree"])
        opt = compile_model(model, optimize=True)
        nai = compile_model(model, optimize=False)
        rep = entry_cost(opt)
        nrep = entry_cost(nai)
        hw = hybrid_table_cost(rep)
        t_opt, t_nai = rep["totals"], nrep["totals"]
        e_save = round(100.0 * (1.0 - t_opt["ternary_entries"] / t_nai["ternary_entries"]), 1)
        b_save = round(100.0 * (1.0 - t_opt["tcam_bits"] / t_nai["tcam_bits"]), 1)
        rows.append({
            "model": path.name,
            "label": _short_model_label(path, model),
            "dataset": model.get("dataset", ""),
            "depth": model.get("depth", ""),
            "leaves": leaves,
            "feature_entries": t_opt["feature_entries"],
            "decision_entries": t_opt["decision_entries"],
            "opt_entries": t_opt["ternary_entries"],
            "opt_tcam_bits": t_opt["tcam_bits"],
            "naive_entries": t_nai["ternary_entries"],
            "naive_tcam_bits": t_nai["tcam_bits"],
            "entry_saving_pct": e_save,
            "bit_saving_pct": b_save,
            "stages": rep["stages"]["estimate"],
            "stages_merged": rep["stages"]["merged"],
            "tcam_area_T": hw["tcam_area"],
            "hybrid_area_T": hw["hybrid_area"],
            "hybrid_saving_pct": hw["saving_pct"],
        })
    rows.sort(key=lambda r: (int(r["depth"]), r["opt_tcam_bits"]))
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_compiler_savings(out_path: Path, model_rows: list[dict]) -> None:
    plt = _plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    labels = [r["label"].replace(" (", "\n(") for r in model_rows]
    x = list(range(len(labels)))
    w = 0.36

    opt_b = [r["opt_tcam_bits"] for r in model_rows]
    nai_b = [r["naive_tcam_bits"] for r in model_rows]
    ax1.bar([i - w / 2 for i in x], nai_b, width=w, color="#9e9e9e", label="Naive expansion")
    ax1.bar([i + w / 2 for i in x], opt_b, width=w, color="#1f77b4", label="Task 3 optimized")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Total TCAM bits (log scale)")
    ax1.set_title("Naive vs. Optimized TCAM Footprint")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)
    ax1.set_ylim(top=max(nai_b) * 2.8)
    for i, r in enumerate(model_rows):
        ax1.text(i + w / 2, r["opt_tcam_bits"] * 1.15, f"-{r['bit_saving_pct']:.0f}%",
                 ha="center", va="bottom", fontsize=8, color="#1f77b4", fontweight="bold")

    feat_e = [r["feature_entries"] for r in model_rows]
    dec_e = [r["decision_entries"] for r in model_rows]
    nai_e = [r["naive_entries"] for r in model_rows]
    ax2.bar([i - w / 2 for i in x], nai_e, width=w, color="#bdbdbd", label="Naive total")
    ax2.bar([i + w / 2 for i in x], feat_e, width=w, color="#2ca02c", label="Opt feature tables")
    ax2.bar([i + w / 2 for i in x], dec_e, width=w, bottom=feat_e, color="#ff7f0e", label="Opt tbl_decision")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Ternary entries (log scale)")
    ax2.set_title("Entry Breakdown: Feature Tables vs. Decision")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)
    ax2.set_ylim(bottom=1, top=max(nai_e) * 2.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_crossover(out_path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    widths = list(range(2, 17))

    lut_area = [direct_area(w, CODE_BITS) for w in widths]
    ax.plot(widths, lut_area, "k-o", lw=2.4, ms=5, label=f"Direct SRAM LUT (2^W x {CODE_BITS}b)")

    palette = [(16, "#1f77b4"), (64, "#2ca02c"), (150, "#ff7f0e"), (577, "#d62728")]
    for n, col in palette:
        areas = [tcam_area(w, n) for w in widths]
        cw = crossover_width(n, CODE_BITS)
        wstar = cw["exact_crossover"]
        lbl = f"16T TCAM (N={n}, LUT wins <= {cw['max_direct_bits']}b)"
        ax.plot(widths, areas, "--s", color=col, lw=1.7, ms=4, label=lbl)
        if wstar is not None:
            ax.scatter([wstar], [(2.0 ** wstar) * (6 * CODE_BITS + 4)],
                       color=col, s=55, zorder=5, edgecolors="black", linewidths=0.7)

    ax.set_yscale("log")
    ax.set_xticks(widths)
    ax.set_xlabel("Quantized feature width W (bits)")
    ax.set_ylabel("Transistor-equivalent area (log scale)")
    ax.set_title("Analytical Hardware Cost: TCAM vs. Direct-Indexed SRAM Table")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_accuracy_vs_memory(out_path: Path, results_rows: list[dict], savings_rows: list[dict]) -> None:
    plt = _plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    costed = [
        r for r in results_rows
        if r.get("experiment") in {"uniform_bits", "depth_sweep"}
        and _float(r.get("total_tcam_bits"))
        and _float(r.get("macro_f1")) is not None
    ]
    if len(costed) >= 2:
        ds_list = sorted({r["dataset"] for r in costed})
        keep_ds = "cic-ids2017-wednesday-friday" if "cic-ids2017-wednesday-friday" in ds_list else ds_list[0]
        groups = {}
        for r in costed:
            if r["dataset"] == keep_ds:
                groups.setdefault((r["feature_set"], r["experiment"]), []).append(r)
        for (fset, exp), grp in sorted(groups.items()):
            grp.sort(key=lambda r: float(r["total_tcam_bits"]))
            xs = [float(r["total_tcam_bits"]) for r in grp]
            ys = [float(r["macro_f1"]) for r in grp]
            ax1.plot(xs, ys, "-o", ms=4.5, label=f"{fset} ({exp})")
        ax1.set_xscale("log")
        ax1.set_xlabel("Total TCAM bits (log scale)")
        ax1.set_title("Macro-F1 vs. TCAM Footprint (results.csv)")
    else:
        uni = [
            r for r in results_rows
            if r.get("experiment") == "uniform_bits"
            and r.get("dataset") in {"cic-ids2017-wednesday-friday", "cic-ids2017-wednesday-friday-tuesday"}
            and _float(r.get("macro_f1")) is not None
        ]
        groups = {}
        for r in uni:
            cfg = json.loads(r["bit_config"])
            b = cfg["dport"]
            groups.setdefault((r["dataset"].replace("cic-ids2017-", ""), r["feature_set"]), []).append((b, float(r["macro_f1"])))
        for (ds, fset), pts in sorted(groups.items()):
            pts.sort()
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=5, label=f"{ds} / {fset}")
        ax1.set_xticks([4, 6, 8, 16])
        ax1.set_xlabel("Uniform feature bit-width (bits)")
        ax1.set_title("Uniform Quantization Sweep (Task 1 results.csv)")

    ax1.set_ylabel("Macro-F1")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.5, loc="lower right")

    if savings_rows:
        styles = {
            ("16", "normal"): ("#333333", "D", "--", "16b normal (no align)"),
            ("16", "rounded"): ("#d62728", "s", ":", "16b train-then-round"),
            ("16", "aligned"): ("#1f77b4", "o", "-", "16b prefix-aligned"),
            ("8", "aligned"): ("#2ca02c", "^", "-", "8b prefix-aligned"),
        }
        for (b, m), (col, mk, ls, lbl) in styles.items():
            pts = [r for r in savings_rows if r["bits"] == b and r["method"] == m]
            if not pts:
                continue
            pts.sort(key=lambda r: int(r["k"]))
            xs = [float(r["tcam_bits"]) for r in pts]
            ys = [float(r["macro_f1"]) for r in pts]
            ax2.plot(xs, ys, marker=mk, linestyle=ls, color=col, lw=1.8, ms=5.5, label=lbl)
            if m in {"aligned", "rounded"} and b == "16":
                for r in pts:
                    if int(r["k"]) in {2, 4, 6}:
                        ax2.annotate(f"k={r['k']}", (float(r["tcam_bits"]), float(r["macro_f1"])),
                                     textcoords="offset points", xytext=(5, 4), fontsize=7.5, color=col)
        ax2.set_xscale("log")
        ax2.set_xlim(right=max(float(r["tcam_bits"]) for r in savings_rows) * 1.45)
        ax2.set_xlabel("Total TCAM bits (log scale)")
        ax2.set_ylabel("Macro-F1")
        ax2.set_title("Normal vs. Rounded vs. Prefix-Aligned (Wed+Fri d8)")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_latency(out_path: Path, results_rows: list[dict]) -> bool:
    lat_map = {}
    for r in results_rows:
        if r.get("experiment") != "mitigation_ms" or r.get("dataset") == "stub":
            continue
        sw = _float(r.get("time_to_mitigation_switch"))
        ct = _float(r.get("time_to_mitigation_controller"))
        if sw is None or ct is None:
            continue
        key = (r["dataset"].replace("cic-ids2017-", ""), r["feature_set"], r["depth"])
        lat_map[key] = (sw, ct)  # keep latest row per config

    if not lat_map:
        return False

    plt = _plt()
    items = sorted(lat_map.items(), key=lambda kv: (kv[0][0], int(kv[0][2] or 0)))
    labels = [f"{ds}\nd{depth} ({fs})" for (ds, fs, depth), _ in items]
    sw_vals = [v[0] for _, v in items]
    ct_vals = [v[1] for _, v in items]
    x = list(range(len(items)))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.bar([i - w / 2 for i in x], sw_vals, width=w, color="#1f77b4", label="In-switch P4 pipeline")
    ax.bar([i + w / 2 for i in x], ct_vals, width=w, color="#ff7f0e", label="Reactive controller")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Median time to mitigation (ms)")
    ax.set_title("BMv2 In-Switch Drop vs. Reactive Controller Latency")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    ax.set_ylim(top=max(ct_vals) * 1.22)
    for i, (s, c) in enumerate(zip(sw_vals, ct_vals)):
        ax.text(i, max(s, c) + 0.06, f"{c/s:.1f}x faster", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def write_summary_md(
    out_path: Path,
    model_rows: list[dict],
    savings_rows: list[dict],
    results_rows: list[dict],
    wrote_latency: bool,
) -> None:
    lines = ["# Task 4 Trade-Off Summary\n"]
    lines.append("## 1. Compiled Model Footprint & Hardware Estimate\n")
    lines.append("| Model | Leaves | Opt Entries (Feat / Dec) | Naive Entries | Opt TCAM Bits (Saved %) | Hybrid Area Saving |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in model_rows:
        lines.append(
            f"| {r['label']} | {r['leaves']} | {r['opt_entries']} ({r['feature_entries']}/{r['decision_entries']}) | "
            f"{r['naive_entries']} | {r['opt_tcam_bits']:,} (-{r['bit_saving_pct']}%) | -{r['hybrid_saving_pct']}% |"
        )

    lines.append("\n## 2. Analytical TCAM vs. Direct SRAM Crossover (8-bit range code)\n")
    lines.append("| Feature Entries N | Direct LUT cheaper up to (bits) | Exact Crossover W* |")
    lines.append("|---:|---:|---:|")
    for n in (16, 40, 64, 128, 256, 577):
        cw = crossover_width(n, CODE_BITS)
        lines.append(f"| {n} | <= {cw['max_direct_bits']} bits | {cw['exact_crossover']} |")

    if savings_rows:
        lines.append("\n## 3. Prefix-Aligned Training Highlights (Wed+Fri d8, 16-bit)\n")
        lines.append("| Method | k | Macro-F1 | Ternary Entries | TCAM Bits |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in savings_rows:
            if r["bits"] == "16":
                lines.append(f"| {r['method']} | {r['k']} | {r['macro_f1']} | {r['ternary_entries']} | {int(r['tcam_bits']):,} |")

    lat = [r for r in results_rows if r.get("experiment") == "mitigation_ms" and r.get("dataset") != "stub"]
    if lat and wrote_latency:
        lines.append("\n## 4. BMv2 In-Switch vs. Reactive Controller Latency\n")
        lines.append("| Dataset | Depth | In-Switch (ms) | Controller (ms) |")
        lines.append("|---|---:|---:|---:|")
        for r in lat:
            lines.append(f"| {r['dataset']} | {r['depth']} | {r['time_to_mitigation_switch']} | {r['time_to_mitigation_controller']} |")

    out_path.write_text("\n".join(lines) + "\n")


def run(results_path: Path, models_dir: Path, savings_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"

    results_rows = load_csv(results_path)
    savings_rows = load_csv(savings_path)
    model_rows = collect_model_costs(models_dir)
    cross_rows = crossover_sweep()

    _write_csv(out_dir / "model_costs.csv", model_rows)
    _write_csv(out_dir / "crossover.csv", cross_rows)

    plot_compiler_savings(plots_dir / "fig1_compiler_savings.png", model_rows)
    plot_crossover(plots_dir / "fig2_tcam_vs_direct_crossover.png")
    plot_accuracy_vs_memory(plots_dir / "fig3_accuracy_vs_memory.png", results_rows, savings_rows)
    wrote_lat = plot_latency(plots_dir / "fig4_switch_vs_controller.png", results_rows)

    write_summary_md(out_dir / "tradeoff_summary.md", model_rows, savings_rows, results_rows, wrote_lat)
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("shared/interfaces/results.csv"))
    ap.add_argument("--models-dir", type=Path, default=Path("ml_training/models"))
    ap.add_argument("--savings", type=Path, default=Path("ml_training/output/task1_savings.csv"))
    ap.add_argument("--out", type=Path, default=Path("hardware_analysis/output"))
    a = ap.parse_args(argv)

    out = run(a.results, a.models_dir, a.savings, a.out)
    plots = sorted(p.name for p in (out / "plots").glob("*.png"))
    print(f"Wrote {out}/model_costs.csv, crossover.csv, tradeoff_summary.md, plots={plots}")
    if "fig4_switch_vs_controller.png" not in plots:
        print("Note: skipped fig4_switch_vs_controller.png (no non-stub mitigation_ms rows in results.csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
