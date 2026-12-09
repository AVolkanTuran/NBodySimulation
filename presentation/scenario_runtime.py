"""Plot direct vs Barnes-Hut run time for the three showcase scenarios.

Reads the newest runtime results file (made by benchmarks/bench_runtime.py) or the one
you pass. The full run is the cost of one step times the scenario's default number of
steps. The debris disk's body count grows as rocks shatter, so its full-run numbers
(especially direct, which grows as N^2) are lower bounds.

    python benchmarks/bench_runtime.py
    python presentation/scenario_runtime.py [--input results.csv] [--output file.png]
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
NAMES = {"galaxy_collision": "Galaxy collision", "tidal_disruption": "Tidal disruption",
         "debris_disk": "Debris disk*"}


def load(path: Path):
    """[(name, bodies label, steps, Barnes-Hut ms, direct ms)], threads, from a results file."""
    times, info, threads = {}, {}, "all"
    with path.open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            config = dict(re.findall(r"(\w+)=(\S+)", row["config"]))
            times[row["benchmark"], config["gravity"]] = float(row["value"])
            info[row["benchmark"]] = (int(config["N"]), int(config["steps"]))
            threads = row["logical_cpus"]
    scenarios = []
    for key, name in NAMES.items():
        if key in info:
            bodies, steps = info[key]
            label = f"{bodies:,} bodies" + (" at start" if key == "debris_disk" else "")
            scenarios.append((name, label, steps, times[key, "barnes-hut"],
                              times[key, "direct"]))
    return scenarios, threads


def duration(minutes: float) -> str:
    if minutes >= 60:
        return f"{minutes / 60:.1f} h"
    if minutes >= 1:
        return f"{minutes:.1f} min"
    return f"{minutes * 60:.0f} s"


def bars(ax, scenarios, values_bh, values_direct, labels_bh, labels_direct, title, unit):
    y = np.arange(len(scenarios))[::-1]
    height = 0.36
    # No outline: it would hide the smallest bars. A gap between the pair separates them.
    gap = 0.03
    ax.barh(y + height / 2 + gap, values_direct, height, color=BLUE, label="Direct summation")
    ax.barh(y - height / 2 - gap, values_bh, height, color=ORANGE, label="Barnes-Hut")
    right = max(values_direct)
    for yy, value, text in zip(y, values_direct, labels_direct):
        ax.text(value + right * 0.015, yy + height / 2 + 0.03, text, va="center", fontsize=11,
                color=TEXT)
    for yy, value, text in zip(y, values_bh, labels_bh):
        ax.text(value + right * 0.015, yy - height / 2 - 0.03, text, va="center", fontsize=11,
                color=TEXT)
    ax.set_yticks(y, [f"{name}\n{bodies}" for name, bodies, *_ in scenarios], fontsize=11.5,
                  color=MUTED)
    ax.set_xlim(0, right * 1.38)
    ax.set_xlabel(unit, fontsize=11.5, color=MUTED)
    ax.set_title(title, loc="left", fontsize=14, color=TEXT, fontweight="bold", pad=10)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="runtime results file (default: newest)")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "scenario_runtime.png")
    args = parser.parse_args()
    path = args.input or max(RESULTS.glob("*_runtime.csv"), default=None)
    if path is None:
        raise SystemExit("No runtime results yet. Run: python benchmarks/bench_runtime.py")
    scenarios, threads = load(path)

    bh_ms = [s[3] for s in scenarios]
    direct_ms = [s[4] for s in scenarios]
    bh_min = [s[2] * s[3] / 60000 for s in scenarios]
    direct_min = [s[2] * s[4] / 60000 for s in scenarios]

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    fig.patch.set_facecolor("white")
    bars(left, scenarios, bh_ms, direct_ms, [f"{v:,.1f} ms" for v in bh_ms],
         [f"{d:,.0f} ms  ({d / b:.0f}× slower)" for b, d in zip(bh_ms, direct_ms)],
         "One time step", "Time per step (ms)")
    bars(right, scenarios, bh_min, direct_min, [duration(v) for v in bh_min],
         [duration(v) for v in direct_min],
         "Full run", "Time for the whole simulation (minutes)")
    right.tick_params(labelleft=False)

    fig.suptitle("Barnes-Hut makes the big simulations practical", x=0.03, ha="left",
                 fontsize=18, color=TEXT, fontweight="bold")
    fig.text(0.03, 0.915, f"Both methods fully parallelized with OpenMP (all {threads} threads), "
             "each scenario with its own collision mode (sinks / sinks / fragment)\n"
             "Full run = time per step × the scenario's default number of steps ("
             + " / ".join(f"{s[2]:,}" for s in scenarios) + ")",
             fontsize=11.5, color=MUTED, va="top", linespacing=1.5)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.98, 0.015), ncol=2,
               frameon=False, fontsize=11.5, labelcolor=TEXT)
    fig.text(0.03, 0.03, "*Debris disk: rocks shatter and the body count keeps growing, so the "
             "real run takes longer, much longer\n  for direct (its cost grows as N²). "
             "These numbers use the starting step cost.", fontsize=10, color=MUTED)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.2, wspace=0.08)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor="white")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
