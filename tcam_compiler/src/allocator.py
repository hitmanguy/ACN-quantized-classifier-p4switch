"""Mixed-precision bit allocator (work item 6).

Find a per-feature bit-width for the feature tables that gives the best accuracy
for a given number of TCAM entries.

Every candidate bit_config is scored the same way: train a tree on features
truncated to those widths, compile it with this repo's compiler, count the
ternary entries. That makes the cost the real table size and the accuracy the
real held-out accuracy, not a proxy.

  greedy      start at native widths; repeatedly drop one bit from the feature
              that loses the least accuracy per entry saved
  exhaustive  every combination on the same grid (small cases only), used to
              check how close greedy gets to the true Pareto front
  uniform     same b on every feature (the 16/8/6/4 baseline of the proposal)

Run:
    python -m tcam_compiler.src.allocator --synthetic --exhaustive
    python -m tcam_compiler.src.allocator --cache ml_training/output/oracle_cache.npz --drop ttl,sport --depth 8

The trainer is ``experiment_data.make_trainer``. Task 1's ``oracle.evaluate`` only
returns accuracy, and entries need the tree, so the same cache is trained here.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from .compile import compile_model
from .cost import entry_cost


@dataclass(frozen=True)
class Point:
    bits: tuple                 # ((feature, bits), ...) over the swept features
    accuracy: float
    macro_f1: float
    entries: int                # total ternary entries (feature tables + decision table)
    tcam_bits: int
    leaves: int

    def cfg(self) -> dict:
        return dict(self.bits)


class Evaluator:
    """bit_config -> Point, cached. ``cost`` picks the budget axis."""

    def __init__(self, trainer, cost: str = "entries"):
        self.trainer, self.sweep, self.cost_key = trainer, list(trainer.sweep), cost
        self.cache: dict[tuple, Point] = {}

    def __call__(self, cfg: dict) -> Point:
        key = tuple(int(cfg[f]) for f in self.sweep)
        if key not in self.cache:
            r = self.trainer({f: b for f, b in zip(self.sweep, key)})
            totals = entry_cost(compile_model(r["model"]))["totals"]
            self.cache[key] = Point(tuple(zip(self.sweep, key)), r["accuracy"], r["macro_f1"],
                                    totals["ternary_entries"], totals["tcam_bits"], r["leaves"])
        return self.cache[key]

    def cost(self, p: Point) -> int:
        return p.entries if self.cost_key == "entries" else p.tcam_bits

    def visited(self) -> list[Point]:
        return list(self.cache.values())


def make_levels(trainer, grid=None, min_bits: int = 1) -> dict:
    """Allowed bit-widths per swept feature (ascending, capped at native width)."""
    out = {}
    for f in trainer.sweep:
        w = trainer.widths[f]
        vals = sorted({min(max(int(b), min_bits), w) for b in (grid or range(min_bits, w + 1))})
        out[f] = vals
    return out


def pareto(points, cost=lambda p: p.entries) -> list[Point]:
    """Non-dominated points: no other point has <= cost and >= accuracy (one strict)."""
    best, front = -1.0, []
    for p in sorted(set(points), key=lambda p: (cost(p), -p.accuracy)):
        if p.accuracy > best:
            front.append(p)
            best = p.accuracy
    return front


def greedy(ev: Evaluator, levels: dict) -> list[Point]:
    """Descend from native widths, one level of one feature per step.

    A step is ranked by accuracy lost per entry saved. A step that saves entries
    comes first; then steps that save nothing (they can unlock savings later);
    steps that make the table bigger come last. Returns the whole trajectory.
    """
    cfg = {f: levels[f][-1] for f in ev.sweep}
    cur = ev(cfg)
    path = [cur]
    while True:
        moves = []
        for f in ev.sweep:
            i = levels[f].index(cfg[f])
            if i == 0:
                continue
            p = ev({**cfg, f: levels[f][i - 1]})
            loss, saved = cur.accuracy - p.accuracy, ev.cost(cur) - ev.cost(p)
            if saved > 0:
                rank = (0, loss / saved)
            elif saved == 0:
                rank = (1, loss)
            else:
                rank = (2, loss)
            moves.append((rank, f, levels[f][i - 1], p))
        if not moves:
            return path
        _, f, nb, cur = min(moves, key=lambda m: (m[0], m[1]))
        cfg[f] = nb
        path.append(cur)


def refine(ev: Evaluator, levels: dict, rounds: int = 3) -> int:
    """Local search around the current Pareto front.

    Greedy only ever removes bits, so it cannot move a bit from one feature to
    another. Here every front point tries all neighbours that change up to two
    features by one grid level each (e.g. +1 on tcp_win, -1 on pkt_len). New
    points go into the evaluator's cache; stops when the front stops changing.
    Returns the number of new configs evaluated.
    """
    new = 0
    on_grid = lambda p: all(dict(p.bits)[f] in levels[f] for f in ev.sweep)
    for _ in range(rounds):
        front = [p for p in pareto([q for q in ev.visited() if on_grid(q)], ev.cost)]
        before = set(ev.cache)
        for p in front:
            cfg = p.cfg()
            idx = {f: levels[f].index(cfg[f]) for f in ev.sweep}
            moves = [(f, d) for f in ev.sweep for d in (-1, 1) if 0 <= idx[f] + d < len(levels[f])]
            singles = [dict(cfg, **{f: levels[f][idx[f] + d]}) for f, d in moves]
            pairs = [dict(cfg, **{f: levels[f][idx[f] + d], g: levels[g][idx[g] + e]})
                     for (f, d), (g, e) in itertools.combinations(moves, 2) if f != g]
            for c in singles + pairs:
                ev(c)
        added = set(ev.cache) - before
        new += len(added)
        if not added:
            break
    return new


def exhaustive(ev: Evaluator, levels: dict, max_configs: int = 5000) -> list[Point]:
    n = 1
    for f in ev.sweep:
        n *= len(levels[f])
    if n > max_configs:
        raise ValueError(f"{n} configs exceeds max_configs={max_configs}; use a coarser grid")
    return [ev(dict(zip(ev.sweep, combo))) for combo in itertools.product(*(levels[f] for f in ev.sweep))]


def allocate(ev: Evaluator, budget: int) -> Point | None:
    """Best configuration seen so far whose cost fits the budget (run greedy first)."""
    ok = [p for p in ev.visited() if ev.cost(p) <= budget]
    return max(ok, key=lambda p: (p.accuracy, -ev.cost(p))) if ok else None


def uniform_points(ev: Evaluator, bits=(16, 8, 6, 4)) -> list[Point]:
    return [ev({f: b for f in ev.sweep}) for b in bits]


def compare_uniform(ev: Evaluator, front: list[Point], uniform: list[Point]) -> list[dict]:
    """Per uniform point: best mixed accuracy at the same cost, cheapest mixed cost at the same accuracy."""
    rows = []
    for u in uniform:
        same_cost = [p for p in front if ev.cost(p) <= ev.cost(u)]
        same_acc = [p for p in front if p.accuracy >= u.accuracy - 1e-12]
        best = max(same_cost, key=lambda p: p.accuracy) if same_cost else None
        cheap = min(same_acc, key=ev.cost) if same_acc else None
        rows.append({
            "uniform_bits": dict(u.bits)[ev.sweep[0]], "uniform_cost": ev.cost(u), "uniform_accuracy": round(u.accuracy, 5),
            "mixed_accuracy_same_cost": round(best.accuracy, 5) if best else None,
            "accuracy_gain": round(best.accuracy - u.accuracy, 5) if best else None,
            "mixed_cost_same_accuracy": ev.cost(cheap) if cheap else None,
            "cost_saving_pct": round(100 * (1 - ev.cost(cheap) / ev.cost(u)), 1) if cheap and ev.cost(u) else None,
        })
    return rows


def front_gap(ev: Evaluator, greedy_front: list[Point], exact_front: list[Point], tol: float = 0.0) -> dict:
    """How well greedy covers the exhaustive front.

    A point of the exact front is *covered* when greedy has a point that costs no
    more and is at most ``tol`` less accurate. ``max_acc_gap`` is the worst loss.
    """
    gaps, covered = [], 0
    for e in exact_front:
        ok = [g for g in greedy_front if ev.cost(g) <= ev.cost(e)]
        gap = max(0.0, e.accuracy - max((g.accuracy for g in ok), default=0.0))
        gaps.append(gap)
        covered += gap <= tol + 1e-12
    return {"exact_front_points": len(exact_front), "covered": covered,
            "coverage": round(covered / len(exact_front), 3) if exact_front else None,
            "max_acc_gap": round(max(gaps, default=0.0), 5), "mean_acc_gap": round(sum(gaps) / len(gaps), 5) if gaps else 0.0}


# ---------------------------------------------------------------- output
def write_points(path, ev: Evaluator, groups: dict):
    cols = ["method", "on_front"] + list(ev.sweep) + ["accuracy", "macro_f1", "entries", "tcam_bits", "leaves"]
    fronts = {m: set(pareto(ps, ev.cost)) for m, ps in groups.items()}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for m, ps in groups.items():
            for p in sorted(ps, key=ev.cost):
                w.writerow([m, int(p in fronts[m])] + [dict(p.bits)[f] for f in ev.sweep]
                           + [round(p.accuracy, 5), round(p.macro_f1, 5), p.entries, p.tcam_bits, p.leaves])


def plot(path, ev: Evaluator, mixed_points, uniform, exact=None, title="", label="mixed precision"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    c = ev.cost
    ax.scatter([c(p) for p in ev.visited()], [p.accuracy for p in ev.visited()], s=8, color="#cccccc", label="configs tried")
    gf = pareto(mixed_points, c)
    ax.step([c(p) for p in gf], [p.accuracy for p in gf], where="post", color="#1f77b4", marker="o", ms=4, label=label)
    if exact:
        ef = pareto(exact, c)
        ax.plot([c(p) for p in ef], [p.accuracy for p in ef], "x", color="#2ca02c", ms=8, label="exhaustive front")
    us = sorted(uniform, key=c)
    ax.plot([c(p) for p in us], [p.accuracy for p in us], "s--", color="#d62728", ms=6, label="uniform bits")
    for p in us:
        ax.annotate(f"{dict(p.bits)[ev.sweep[0]]}b", (c(p), p.accuracy), textcoords="offset points", xytext=(4, -10), fontsize=8, color="#d62728")
    ax.set_xscale("log")
    ax.set_xlabel("ternary TCAM entries" if ev.cost_key == "entries" else "TCAM bits")
    ax.set_ylabel("test accuracy")
    ax.set_title(title)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(trainer, *, grid=None, uniform_bits=(16, 8, 6, 4), do_exhaustive=False, ex_grid=None,
        out_dir="tcam_compiler/output/allocator", tag="run", cost="entries", title="", refine_rounds=0) -> dict:
    ev = Evaluator(trainer, cost)
    levels = make_levels(trainer, grid)
    path = greedy(ev, levels)
    if refine_rounds:
        refine(ev, levels, refine_rounds)
    uni = uniform_points(ev, uniform_bits)
    gfront = pareto(ev.visited(), ev.cost)
    summary = {"tag": tag, "sweep_features": ev.sweep, "levels": levels, "configs_tried": len(ev.cache),
               "greedy_steps": len(path) - 1, "cost_axis": cost,
               "mixed_vs_uniform": compare_uniform(ev, gfront, uni)}
    groups = {"uniform": uni, "greedy_path": path, "mixed_front": gfront}
    if refine_rounds:
        groups["visited"] = ev.visited()
    exact = None
    if do_exhaustive:
        exlev = make_levels(trainer, ex_grid or grid)
        ev_g, ev_r, ev_e = (Evaluator(trainer, cost) for _ in range(3))      # separate caches: fair comparison
        gpath = greedy(ev_g, exlev)
        greedy_front = pareto(gpath, ev_g.cost)
        greedy(ev_r, exlev)
        extra = refine(ev_r, exlev, max(refine_rounds, 3))
        refined_front = pareto([p for p in ev_r.visited()], ev_r.cost)
        exact = exhaustive(ev_e, exlev)
        efront = pareto(exact, ev_e.cost)
        summary["exhaustive"] = {
            "levels": exlev, "configs": len(exact), "exact_front_points": len(efront),
            "greedy": {"configs_tried": len(ev_g.cache), **front_gap(ev_e, greedy_front, efront)},
            "greedy_plus_refine": {"configs_tried": len(ev_r.cache), **front_gap(ev_e, refined_front, efront)}}
        groups["exhaustive"] = exact
        groups["greedy_path_exgrid"] = gpath
        groups["refined_exgrid"] = ev_r.visited()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_points(out / f"{tag}_points.csv", ev, groups)
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    label = "mixed precision (greedy + local search)" if refine_rounds else "greedy mixed precision"
    plot(out / f"{tag}_pareto.png", ev, gfront, uni, exact, title or tag, label=label)
    summary["_ev"], summary["_path"], summary["_front"] = ev, path, gfront
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="stand-in data, only for testing the tool")
    src.add_argument("--cache", help="Task 1 oracle cache (.npz)")
    ap.add_argument("--drop", default="ttl,sport")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--tree", choices=["sklearn", "aligned"], default="sklearn")
    ap.add_argument("--k", type=int, default=0, help="alignment for --tree aligned")
    ap.add_argument("--grid", default="", help="allowed bit-widths, e.g. 2,3,4,6,8,12,16 (default: every width)")
    ap.add_argument("--exhaustive", action="store_true")
    ap.add_argument("--refine", type=int, default=0, help="rounds of local search after greedy (0 = off)")
    ap.add_argument("--ex-grid", default="2,4,6,8,12,16")
    ap.add_argument("--cost", choices=["entries", "tcam_bits"], default="entries")
    ap.add_argument("--out", default="tcam_compiler/output/allocator")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)

    from .experiment_data import hard_synthetic, load_cache, make_trainer
    ds = hard_synthetic() if a.synthetic else load_cache(a.cache)
    drop = tuple(x for x in a.drop.split(",") if x)
    trainer = make_trainer(ds, drop=drop, depth=a.depth, tree=a.tree, k=a.k)
    ints = lambda s: [int(x) for x in s.split(",") if x] or None
    tag = a.tag or f"{'synthetic' if a.synthetic else Path(a.cache).stem}_d{a.depth}_{a.tree}"
    s = run(trainer, grid=ints(a.grid), do_exhaustive=a.exhaustive, ex_grid=ints(a.ex_grid), out_dir=a.out,
            tag=tag, cost=a.cost, refine_rounds=a.refine, title=f"{ds.name}  depth {a.depth}  {a.tree}")
    ev = s["_ev"]
    print(f"{len(ev.cache)} configs tried, {s['greedy_steps']} greedy steps, sweep features {ev.sweep}")
    print(f"{'uniform':>8} {'cost':>7} {'acc':>7} | {'mixed acc @cost':>15} {'gain':>7} | {'mixed cost @acc':>15} {'saving':>7}")
    for r in s["mixed_vs_uniform"]:
        print(f"{r['uniform_bits']:>6}b {r['uniform_cost']:>7} {r['uniform_accuracy']:>7.4f} | "
              f"{r['mixed_accuracy_same_cost']:>15.4f} {r['accuracy_gain']:>+7.4f} | "
              f"{r['mixed_cost_same_accuracy']:>15} {r['cost_saving_pct']:>6}%")
    if "exhaustive" in s:
        x = s["exhaustive"]
        print(f"vs exhaustive ({x['configs']} configs, {x['exact_front_points']} front points):")
        for name in ("greedy", "greedy_plus_refine"):
            g = x[name]
            print(f"  {name:<19} tried {g['configs_tried']:>4}  covers {g['covered']}/{g['exact_front_points']}  "
                  f"worst accuracy gap {g['max_acc_gap']:.4f}  mean gap {g['mean_acc_gap']:.4f}")
    print(f"wrote {a.out}/{tag}_points.csv, _summary.json, _pareto.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
