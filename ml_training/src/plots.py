# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""plots.py -- figures from ml_training/output/task1_results.csv (run after experiments.py).

    python3 ml_training/src/plots.py        -> ml_training/output/plots/*.png

Inputs (a figure is skipped, with a message, if its CSV is missing):
  task1_results_wed-fri.csv       experiments.py on Wed+Fri     (main results)
  task1_results_wed-fri-tue.csv   the same grid with Tuesday    (optional, drawn dashed in fig1)
  task1_sensitivity.csv           sensitivity.py                (one feature quantized at a time)
  task1_crossday.csv              crossday.py                   (train on two days, test on the third)
  task1_savings.csv               tcam_compiler.src.savings -o ...      (normal vs rounded vs aligned trees)
  task1_results_fixed.csv         experiments.py on the FIXED labels (fig7, compared with wed-fri-tue)

fig1_bits.png         macro-F1 vs uniform bit-width, three feature sets
fig2_shortcuts.png    what happens when ttl / tcp_win are shuffled in the test set
fig3_depth.png        tree depth vs macro-F1 and vs number of leaves (= table entries)
fig4_sensitivity.png  macro-F1 when ONE feature loses bits and the rest stay at full width
fig5_crossday.png     train on two days, test on the held-out day
fig6_aligned.png      TCAM entries vs macro-F1: normal, rounded and prefix-aligned trees
fig7_fixed.png        original CIC-IDS2017 labels vs the fixed release (same grid, three days)

Colours: fixed categorical order (blue, orange, aqua, yellow), validated for colour-blind
separation; text stays in grey/black, never in the series colour; markers differ per series.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "output"
PLOTS = OUT / "plots"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#9a9a9a"

SETS = ["all_features", "no_ttl_sport", "no_ttl_sport_win"]
SET_LABEL = {"all_features": "all features", "no_ttl_sport": "without ttl, sport",
             "no_ttl_sport_win": "without ttl, sport, tcp_win"}
SET_COLOR = dict(zip(SETS, [BLUE, ORANGE, AQUA]))
SET_MARK = dict(zip(SETS, ["o", "s", "^"]))
FEAT_COLOR = {"pkt_len": BLUE, "dport": ORANGE, "tcp_win": AQUA, "proto": YELLOW}
FEAT_MARK = {"pkt_len": "o", "dport": "s", "tcp_win": "^", "proto": "D"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
                     "axes.axisbelow": True, "legend.frameon": False})

def load(name):
    p = OUT / name
    if not p.exists():
        print(f"skip: {name} not found")
        return None
    return pd.read_csv(p)


def save(fig, name, rect=(0, 0, 1, 1)):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(PLOTS / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", PLOTS / name)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(8, dy), va="center",
                fontsize=8, color=INK2)


# ---------------------------------------------------------------- fig 1
def fig_bits(wf, tue):
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    order = [16, 8, 6, 4]
    for fs in SETS:
        for df, ls, alpha, tag in ((wf, "-", 1, ""), (tue, "--", .55, " (+Tue)")):
            if df is None:
                continue
            g = df[(df.experiment == "uniform_bits") & (df.feature_set == fs)].set_index("uniform_bits")
            g = g.reindex([b for b in order if b in g.index])
            xs = [order.index(b) for b in g.index]
            ax.plot(xs, g.macro_f1, ls, marker=SET_MARK[fs], ms=6, lw=2, color=SET_COLOR[fs], alpha=alpha,
                    label=SET_LABEL[fs] + tag)
            if ls == "-":
                end_label(ax, xs[-1], g.macro_f1.iloc[-1], f"{g.macro_f1.iloc[-1]:.2f}")
    ax.set_xticks(range(4), ["16 (full)", "8", "6", "4"])
    ax.set_xlim(-.2, 3.6)
    ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("bits kept per swept feature (top bits, truncation; 8-bit fields capped at 8)")
    ax.set_ylabel("test macro-F1")
    ax.set_title("Accuracy vs feature bit-width (solid: Wed+Fri, dashed: with Tuesday)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=2)
    save(fig, "fig1_bits.png")


# ---------------------------------------------------------------- fig 2
def fig_shortcuts(wf):
    def f1(exp, fs, b=16, depth=None):
        g = wf[(wf.experiment == exp) & (wf.feature_set == fs) & (wf.uniform_bits == b)]
        if depth is not None:
            g = g[g.depth == depth]
        return float(g.macro_f1.iloc[0]), int(g.depth.iloc[0])

    ttl_shuf, d1 = f1("ttl_randomized", "all_features")
    win_shuf, d2 = f1("tcpwin_randomized", "no_ttl_sport")
    base1, _ = f1("uniform_bits", "all_features", depth=d1)
    base2, _ = f1("uniform_bits", "no_ttl_sport", depth=d2)
    labels = ["all features", "all features,\nttl shuffled in test", "without ttl, sport",
              "without ttl, sport,\ntcp_win shuffled in test"]
    vals = [base1, ttl_shuf, base2, win_shuf]
    cols = [BLUE, GREY, ORANGE, GREY]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(range(4), vals, color=cols, width=.62)
    for i, v in enumerate(vals):
        ax.text(i, v + .015, f"{v:.3f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(4), labels, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("test macro-F1")
    ax.set_title("Shuffling one feature in the test set: how much does the model lean on it?")
    ax.grid(axis="x", visible=False)
    save(fig, "fig2_shortcuts.png")


# ---------------------------------------------------------------- fig 3
def fig_depth(wf):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4))
    for fs in SETS:
        g = wf[(wf.experiment == "depth_sweep") & (wf.feature_set == fs)].sort_values("depth")
        a.plot(g.depth, g.macro_f1, marker=SET_MARK[fs], ms=6, lw=2, color=SET_COLOR[fs], label=SET_LABEL[fs])
        b.plot(g.depth, g.leaves, marker=SET_MARK[fs], ms=6, lw=2, color=SET_COLOR[fs], label=SET_LABEL[fs])
    a.set_xlabel("max tree depth")
    a.set_ylabel("test macro-F1")
    a.set_ylim(0.5, 1.02)
    a.set_title("Accuracy vs depth (full precision)")
    b.set_yscale("log")
    b.set_xlabel("max tree depth")
    b.set_ylabel("leaves (about one table entry each), log scale")
    b.set_title("Tree size vs depth")
    a.legend(loc="lower right", fontsize=8)
    save(fig, "fig3_depth.png")


# ---------------------------------------------------------------- fig 4
def fig_sensitivity(s):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, fs in zip(axes, SETS):
        g = s[s.feature_set == fs]
        for f in ("pkt_len", "dport", "tcp_win", "proto"):
            h = g[g.feature == f].sort_values("bits", ascending=False)
            if h.empty:
                continue
            ax.plot(h.bits, h.macro_f1, marker=FEAT_MARK[f], ms=6, lw=2, color=FEAT_COLOR[f], label=f)
        ax.set_xticks([16, 12, 8, 6, 4, 2])
        ax.invert_xaxis()
        ax.set_xlabel("bits kept on that one feature")
        ax.set_title(SET_LABEL[fs])
    axes[0].set_ylabel("test macro-F1")
    axes[0].legend(loc="lower left", fontsize=8, title="feature quantized", title_fontsize=8)
    fig.suptitle("Quantizing one feature at a time (others at full width)", fontsize=10, fontweight="bold", y=1.0)
    save(fig, "fig4_sensitivity.png")


# ---------------------------------------------------------------- fig 5
def fig_crossday(c):
    names = {"wed": "Wednesday\n(DoS)", "fri": "Friday\n(DDoS, port scan, bot)", "tue": "Tuesday\n(brute force)"}
    days = [d for d in ("wed", "fri", "tue") if d in set(c.heldout)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    w = .26
    for ax, b in zip(axes, (16, 8)):
        for j, fs in enumerate(SETS):
            vals = [float(c[(c.heldout == d) & (c.feature_set == fs) & (c.bits == b)].macro_f1.iloc[0]) for d in days]
            xs = [i + (j - 1) * w for i in range(len(days))]
            ax.bar(xs, vals, width=w - .02, color=SET_COLOR[fs], label=SET_LABEL[fs])
            for x, v in zip(xs, vals):
                ax.text(x, v + .012, f"{v:.2f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(days)), [names[d] for d in days], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{b}-bit features")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("macro-F1 on the held-out day")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Train on the other two days, test on the held-out day (new attacks, new benign traffic)",
                 fontsize=10, fontweight="bold", y=1.0)
    save(fig, "fig5_crossday.png", rect=(0, 0.07, 1, 1))


# ---------------------------------------------------------------- fig 6
def fig_aligned(a):
    M = {"normal": ("normal tree", BLUE, "o"), "rounded": ("train, then round thresholds", ORANGE, "s"),
         "aligned": ("prefix-aligned training", AQUA, "^")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, b in zip(axes, (16, 8)):
        g = a[a.bits == b]
        for m, (lab, col, mk) in M.items():
            h = g[g.method == m].sort_values("k")
            if m == "normal":
                h = h.iloc[:1]                               # normal tree does not depend on k
            if m == "normal":                                # one tree: drawn as a ring so it stays visible
                r = h.iloc[0]
                ax.plot(h.ternary_entries, h.macro_f1, marker="o", ms=13, mfc="none", mew=2, ls="none",
                        color=col, label=lab + " (k=0)")
                continue
            ax.plot(h.ternary_entries, h.macro_f1, marker=mk, ms=7, lw=2, color=col, label=lab)
            for _, r in h.iterrows():
                if int(r.k) == 0:
                    continue
                ax.annotate(f"k={int(r.k)}", (r.ternary_entries, r.macro_f1), textcoords="offset points",
                            xytext=(6, -12 if m == "rounded" else 7), fontsize=7, color=INK2)
        ax.set_xscale("log")
        ax.set_xlabel("TCAM entries after compilation (log scale)")
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f"{b}-bit features, depth 8, without ttl and sport")
    axes[0].set_ylabel("test macro-F1")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Thresholds restricted to multiples of 2^k (k=0: no restriction): TCAM entries vs macro-F1",
                 fontsize=10, fontweight="bold", y=1.0)
    save(fig, "fig6_aligned.png")


# ---------------------------------------------------------------- fig 7
def fig_fixed(orig, fixed):
    """Same grid on the original labels (left) and the fixed release (right), three days pooled."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8), sharey=True)
    order = [16, 8, 6, 4]
    for ax, df, name in ((axes[0], orig, "original labels"), (axes[1], fixed, "fixed labels (WTMC 2021 release)")):
        depths = []
        for fs in SETS:
            sub = df[(df.experiment == "uniform_bits") & (df.feature_set == fs)]
            g = sub.set_index("uniform_bits")
            g = g.reindex([b for b in order if b in g.index])
            xs = [order.index(b) for b in g.index]
            depths.append(str(int(sub.depth.iloc[0])))
            ax.plot(xs, g.macro_f1, marker=SET_MARK[fs], ms=6, lw=2, color=SET_COLOR[fs],
                    label=SET_LABEL[fs])
            end_label(ax, xs[-1], g.macro_f1.iloc[-1], f"{g.macro_f1.iloc[-1]:.2f}")
        ax.set_xticks(range(4), ["16 (full)", "8", "6", "4"])
        ax.set_xlim(-.2, 3.6)
        ax.set_ylim(0.5, 1.02)
        ax.set_xlabel("bits kept per swept feature")
        ax.set_title(f"{name}\n(tree depths {' / '.join(depths)})", fontsize=9)
    axes[0].set_ylabel("test macro-F1")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Same trends on corrected labels (Wed + Fri + Tue pooled)", fontsize=10, fontweight="bold")
    save(fig, "fig7_fixed.png", rect=(0, 0.07, 1, 0.95))


def main():
    wf, tue = load("task1_results_wed-fri.csv"), load("task1_results_wed-fri-tue.csv")
    if wf is not None:
        fig_bits(wf, tue)
        fig_shortcuts(wf)
        fig_depth(wf)
    orig3, fixed = load("task1_results_wed-fri-tue.csv"), load("task1_results_fixed.csv")
    if orig3 is not None and fixed is not None:
        fig_fixed(orig3, fixed)
    for name, fn in (("task1_sensitivity.csv", fig_sensitivity), ("task1_crossday.csv", fig_crossday),
                     ("task1_savings.csv", fig_aligned)):
        df = load(name)
        if df is not None:
            fn(df)


if __name__ == "__main__":
    main()