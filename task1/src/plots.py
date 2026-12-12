"""plots.py -- figures from task1/output/task1_results.csv (run after experiments.py).

    python3 task1/src/plots.py        -> task1/output/plots/*.png

fig1_bits.png     macro-F1 vs uniform bit-width, both feature sets   (the accuracy-vs-bits curve)
fig2_ttl.png      what happens when ttl is randomized in the test set (the shortcut check)
fig3_depth.png    macro-F1 and leaves vs tree depth                   (why depth 5 / depth 8)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "output"
NAMES = {"all_features": "all features (incl. ttl, sport)", "no_ttl_sport": "without ttl and sport"}
COLORS = {"all_features": "#d95f02", "no_ttl_sport": "#1b9e77"}


def main():
    df = pd.read_csv(OUT / "task1_results.csv")
    (OUT / "plots").mkdir(exist_ok=True)

    # fig 1: macro-F1 vs bits
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, g in df[df.experiment == "uniform_bits"].groupby("feature_set"):
        g = g.sort_values("uniform_bits", ascending=False)      # 16, 8, 6, 4 -> matches the tick labels
        ax.plot(range(len(g)), g.macro_f1, marker="o", color=COLORS[k], label=NAMES[k])
        dy = 8 if k == "all_features" else -14                 # labels above / below so they do not collide
        for i, v in enumerate(g.macro_f1):
            ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8)
    ax.set_xticks(range(4), ["16 (full)", "8", "6", "4"])
    ax.set_xlabel("bits kept per swept feature (truncation)")
    ax.set_ylabel("test macro-F1")
    ax.set_ylim(0.7, 1.02)
    ax.set_title("Accuracy vs feature bit-width")
    ax.grid(alpha=.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "fig1_bits.png", dpi=150)

    # fig 2: randomized-TTL check (16-bit rows)
    base = df[(df.experiment == "uniform_bits") & (df.uniform_bits == 16)].set_index("feature_set")
    shuf = df[df.experiment == "ttl_randomized"].iloc[0]
    labels = ["all features", "all features,\nttl randomized in test", "without ttl, sport"]
    vals = [base.loc["all_features", "macro_f1"], shuf.macro_f1, base.loc["no_ttl_sport", "macro_f1"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, vals, color=[COLORS["all_features"], "#999999", COLORS["no_ttl_sport"]])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + .01, f"{v:.3f}", ha="center")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("test macro-F1")
    ax.set_title("The ttl shortcut: score collapses when ttl is randomized")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "fig2_ttl.png", dpi=150)

    # fig 3: depth sweep
    fig, ax = plt.subplots(figsize=(6, 4))
    ax2 = ax.twinx()
    for k, g in df[df.experiment == "depth_sweep"].groupby("feature_set"):
        g = g.sort_values("depth")
        ax.plot(g.depth, g.macro_f1, marker="o", color=COLORS[k], label=NAMES[k])
        ax2.plot(g.depth, g.leaves, linestyle="--", color=COLORS[k], alpha=.6)
    ax.set_xlabel("max tree depth")
    ax.set_ylabel("test macro-F1 (solid)")
    ax2.set_ylabel("leaves = table entries (dashed)")
    ax.set_title("Depth vs accuracy and size (full precision)")
    ax.grid(alpha=.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "fig3_depth.png", dpi=150)
    print("wrote", OUT / "plots")


if __name__ == "__main__":
    main()