"""Graphs for the threads, schedules and fragmentation benchmark suites.

Reads the newest results file of each suite in benchmarks/results/ (or the files you
pass) and saves PNGs to benchmarks/plots/, in the same style as plot_benchmarks.py:

  thread_phases.png  speedup vs number of threads for each phase of a step, one panel
                     per workload  [threads]
  schedules.png      tree-walk time under each OpenMP loop schedule, one panel per
                     workload  [schedules]
  fragmentation.png  cost of a step per collision mode, and fragment vs bounce as the
                     number of bodies grows  [fragmentation]

    python benchmarks/plot_parallel.py
    python benchmarks/plot_parallel.py --threads benchmarks/results/<file>.csv

Needs matplotlib and plot_benchmarks.py next to this file.
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from plot_benchmarks import (GRID, MUTED, PLOTS, RESULTS, SERIES, SURFACE, TEXT, field,
                             footer, label_end, load, save, style, subtitle)

SUITES = ("threads", "schedules", "fragmentation")
NEUTRAL = "#c4c4c4"


def newest(suite: str) -> Path | None:
    files = sorted(RESULTS.glob(f"*_{suite}.csv"))
    return files[-1] if files else None


def workload_of(config: str) -> tuple[str, int]:
    """('galaxy', 80002) from 'galaxy N=80002 threads=8'."""
    return config.split()[0], int(field(config, "N"))


# --- threads -----------------------------------------------------------------------

PHASES = [("tree_build", "tree build"), ("tree_walk", "tree walk"),
          ("kick_drift", "kick + drift"), ("collisions_fragment", "fragment collisions")]


def thread_phases(rows, path: Path) -> Path:
    # workload -> N -> phase -> {threads: ms}
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in rows:
        if row["metric"] != "time" or field(row["config"], "threads") is None:
            continue
        name, n = workload_of(row["config"])
        data[name][n][row["benchmark"]][int(field(row["config"], "threads"))] = float(row["value"])

    names = list(data)
    figure, panels = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.8), sharey=True)
    panels = [panels] if len(names) == 1 else list(panels)
    top = 1
    for axes, name in zip(panels, names):
        n = max(data[name])  # the largest size of this workload
        for color, (phase, text) in zip(SERIES, PHASES):
            points = data[name][n].get(phase)
            if not points or 1 not in points:
                continue
            threads = sorted(points)
            speedups = [points[1] / points[t] for t in threads]
            top = max(top, threads[-1])
            axes.plot(threads, speedups, color=color, marker="o", markeredgecolor=SURFACE,
                      markeredgewidth=1.5, label=text)
            label_end(axes, threads[-1], speedups[-1], f"{speedups[-1]:.1f}×", color)
        axes.set_title(f"{name}, N = {n:,}", fontsize=11, pad=8)
        axes.set_xlabel("OpenMP threads")
    for axes in panels:
        axes.plot([1, top], [1, top], color=MUTED, linewidth=1, linestyle=(0, (1, 2)), zorder=1)
        axes.set_xlim(0, top * 1.15)
        axes.set_ylim(0, top * 1.05)
    panels[0].set_ylabel("Speedup over 1 thread")
    panels[0].annotate("ideal", (top, top), xytext=(-4, 6), textcoords="offset points",
                       color=MUTED, fontsize=8.5, ha="right")
    panels[0].legend(loc="upper left")
    figure.suptitle("Which parts of a step scale with threads", x=0.01, ha="left",
                    fontweight="bold", fontsize=13, color=TEXT)
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    return save(figure, "thread_phases.png")


# --- schedules ---------------------------------------------------------------------

def schedules(rows, path: Path) -> Path:
    # (workload, N, threads) -> {schedule: ms}
    groups = defaultdict(dict)
    for row in rows:
        match = re.search(r"^(\S+) N=(\d+) schedule=(\S+) threads=(\d+)$", row["config"])
        if row["metric"] == "time" and match:
            name, n, schedule, threads = match.groups()
            groups[(name, int(n), int(threads))][schedule] = float(row["value"])

    # One panel per workload, at the highest thread count measured for it.
    chosen = {}
    for (name, n, threads), by_schedule in groups.items():
        if name not in chosen or threads > chosen[name][1]:
            chosen[name] = ((name, n, threads), threads)
    keys = [key for key, _ in chosen.values()]

    figure, panels = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.6), sharey=True)
    panels = [panels] if len(keys) == 1 else list(panels)
    for axes, key in zip(panels, keys):
        by_schedule = groups[key]
        order = list(by_schedule)                   # the order bench_parallel ran them in
        best = min(by_schedule.values())
        for y, schedule in enumerate(order):
            ms = by_schedule[schedule]
            color = SERIES[0] if ms == best else SERIES[1] if schedule == "dynamic-64" else NEUTRAL
            axes.barh(y, ms, height=0.7, color=color)
            axes.annotate(f"{ms:.3g} ms  ({100 * (ms / best - 1):+.0f}%)", (ms, y),
                          xytext=(4, 0), textcoords="offset points", va="center",
                          fontsize=8.5, color=TEXT)
        axes.set_yticks(range(len(order)))
        axes.set_yticklabels(order)
        axes.invert_yaxis()
        axes.grid(axis="y", visible=False)
        axes.set_xlim(0, max(by_schedule.values()) * 1.45)
        axes.set_title(f"{key[0]}, N = {key[1]:,}, {key[2]} threads", fontsize=11, pad=8)
        axes.set_xlabel("Tree walk time (ms)")
    figure.suptitle("Loop schedule of the Barnes-Hut tree walk", x=0.01, ha="left",
                    fontweight="bold", fontsize=13, color=TEXT)
    figure.text(0.01, 0.9, "Blue: fastest. Orange: what the simulator uses now (dynamic-64). "
                "Differences of a few percent are noise.", color=MUTED, fontsize=9)
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.04, 1, 0.9))
    return save(figure, "schedules.png")


# --- fragmentation -----------------------------------------------------------------

def fragmentation(rows, path: Path) -> Path:
    modes = defaultdict(dict)    # mode -> {threads: ms}      (whole steps, "modes" part)
    scaling = defaultdict(dict)  # mode -> {N: ms}            ("scaling" part)
    for row in rows:
        if row["metric"] != "step_time":
            continue
        value = float(row["value"])
        threads = field(row["config"], "threads")
        n = field(row["config"], "N")
        if row["benchmark"].startswith("step_"):
            modes[row["benchmark"][5:]][int(threads)] = value
        elif row["benchmark"].startswith("scaling_"):
            scaling[row["benchmark"][8:]][int(n)] = value

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    names = [m for m in ("none", "bounce", "merge", "fragment") if m in modes]
    counts = sorted({t for by in modes.values() for t in by})
    # One bar per thread setting measured (1 thread and all threads), side by side.
    settings = [(counts[0], SERIES[1])] + ([(counts[-1], SERIES[0])] if len(counts) > 1 else [])
    height = 0.36 if len(settings) > 1 else 0.6
    for k, mode in enumerate(names):
        for slot, (threads, color) in enumerate(settings):
            value = modes[mode].get(threads)
            if value is None:
                continue
            offset = 0.0 if len(settings) == 1 else (-height / 2 - 0.01 if slot == 0 else height / 2 + 0.01)
            left.barh(k + offset, value, height=height, color=color,
                      label=f"{threads} thread{'s' if threads > 1 else ''}" if k == 0 else None)
            base = modes.get("none", {}).get(threads)
            note = f"  ({value / base:.2f}× none)" if base and mode != "none" else ""
            left.annotate(f"{value:.3g} ms{note}", (value, k + offset), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    left.set_yticks(range(len(names)))
    left.set_yticklabels(names)
    left.invert_yaxis()
    left.grid(axis="y", visible=False)
    left.set_xlabel("Time per step (ms)")
    if modes:
        left.set_xlim(0, max(v for by in modes.values() for v in by.values()) * 1.5)
        left.legend(loc="upper right")
    left.set_title("Cost of a step by collision mode", fontsize=11, pad=8)

    for color, mode in zip(SERIES, ("bounce", "fragment")):
        points = scaling.get(mode)
        if not points:
            continue
        ns = sorted(points)
        right.plot(ns, [points[n] for n in ns], color=color, marker="o",
                   markeredgecolor=SURFACE, markeredgewidth=1.5, label=mode)
        label_end(right, ns[-1], points[ns[-1]], f"{points[ns[-1]]:.3g} ms", color)
    right.set_xlabel("Number of bodies N (same density, so collisions per step grow as N²)")
    right.set_ylabel("Time per step (ms)")
    right.set_title("Fragment vs bounce as the load grows", fontsize=11, pad=8)
    right.legend(loc="upper left")

    figure.suptitle("Fragmentation cost", x=0.01, ha="left", fontweight="bold",
                    fontsize=13, color=TEXT)
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    return save(figure, "fragmentation.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for suite in SUITES:
        parser.add_argument(f"--{suite}", type=Path, help=f"{suite} results file (default: newest)")
    args = parser.parse_args()
    style()

    graphs = {"threads": thread_phases, "schedules": schedules, "fragmentation": fragmentation}
    for suite, function in graphs.items():
        path = getattr(args, suite) or newest(suite)
        if path is None:
            print(f"No {suite} results yet: run benchmarks/"
                  f"{'bench_fragmentation' if suite == 'fragmentation' else 'bench_' + suite}.py")
            continue
        rows = [r for r in load(path) if r["benchmark"] != "environment"]
        print(f"{function(rows, path).relative_to(PLOTS.parent.parent)}  (from {path.name})")


if __name__ == "__main__":
    main()
