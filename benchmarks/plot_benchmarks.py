"""Turn the benchmark results into graphs.

Reads the newest results file of each suite in benchmarks/results/ (or the files you
pass) and saves PNGs to benchmarks/plots/:

  gravity_vs_n.png    time per force calculation vs number of bodies (direct is N^2,
                      Barnes-Hut ~N log N), with collisions for comparison  [core]
  theta_tradeoff.png  Barnes-Hut: time vs force error for each opening angle  [core]
  thread_scaling.png  speedup vs number of threads, with the ideal line  [scaling]
  scenarios.png       time per step of the galaxy and tidal-disruption runs  [scenarios]
  history.png         run time of the same workloads at each commit  [history]

    python benchmarks/plot_benchmarks.py
    python benchmarks/plot_benchmarks.py --core benchmarks/results/<file>.csv

Needs matplotlib (pip install -r requirements.txt).
"""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PLOTS = HERE / "plots"
SUITES = ("core", "scaling", "scenarios", "history")

# Categorical slots in fixed order (validated for colour-vision deficiency), plus inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "legend.frameon": False, "legend.fontsize": 9,
        "legend.labelcolor": TEXT, "lines.linewidth": 2, "lines.markersize": 6,
        "font.size": 10, "text.color": TEXT,
    })


# --- loading -----------------------------------------------------------------------

def suite_of(path: Path) -> str:
    for suite in SUITES[1:]:
        if path.stem.endswith(f"_{suite}"):
            return suite
    return "core"  # older files had no suite suffix


def newest(suite: str) -> Path | None:
    files = sorted(p for p in RESULTS.glob("*.csv") if suite_of(p) == suite)
    return files[-1] if files else None


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def field(config: str, name: str) -> str | None:
    match = re.search(rf"\b{name}=([^\s|]+)", config)
    return match.group(1) if match else None


def subtitle(axes, text: str) -> None:
    axes.text(0, 1.02, text, transform=axes.transAxes, color=MUTED, fontsize=9,
              va="bottom")


def footer(figure, rows: list[dict[str, str]], path: Path) -> None:
    first = rows[0]
    figure.text(0.01, 0.005, f"{path.name} | {first['cpu']}, {first['logical_cpus']} "
                f"logical CPUs", color=MUTED, fontsize=7.5, va="bottom")


def label_end(axes, x, y, text, color, dy=0) -> None:
    axes.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", color=TEXT,
                  fontsize=9, va="center")
    axes.plot([x], [y], "o", color=color, markersize=7, markeredgecolor=SURFACE,
              markeredgewidth=1.5, zorder=4)


# --- graphs ------------------------------------------------------------------------

def gravity_vs_n(rows, path: Path) -> Path:
    series = defaultdict(dict)  # name -> {N: ms}
    for row in rows:
        if row["metric"] != "time":
            continue
        n = field(row["config"], "N")
        if n is None:
            continue
        if row["benchmark"] == "gravity_direct":
            series["Direct gravity"][int(n)] = float(row["value"])
        elif row["benchmark"] == "gravity_barnes_hut" and field(row["config"], "theta") == "0.5":
            series["Barnes-Hut, θ = 0.5"][int(n)] = float(row["value"])
        elif row["benchmark"] == "collisions":
            series["Collisions (grid)"][int(n)] = float(row["value"])

    figure, axes = plt.subplots(figsize=(8, 5.2))
    for color, (name, points) in zip(SERIES, series.items()):
        ns = sorted(points)
        axes.plot(ns, [points[n] for n in ns], color=color, label=name, marker="o",
                  markeredgecolor=SURFACE, markeredgewidth=1.5)
        label_end(axes, ns[-1], points[ns[-1]], f"{points[ns[-1]]:,.0f} ms"
                  if points[ns[-1]] >= 10 else f"{points[ns[-1]]:.2g} ms", color)

    # Reference slopes through the first direct / Barnes-Hut points.
    for name, shape, text, offset, align in (
            ("Direct gravity", lambda n: n * n, "∝ N²", (-6, 6), "right"),
            ("Barnes-Hut, θ = 0.5", lambda n: n * math.log(n), "∝ N log N", (6, -14), "left")):
        points = series.get(name)
        if not points:
            continue
        ns = sorted(points)
        scale = points[ns[0]] / shape(ns[0])
        axes.plot(ns, [scale * shape(n) for n in ns], color=MUTED, linewidth=1,
                  linestyle=(0, (1, 2)), zorder=1)
        middle = ns[len(ns) // 2]
        axes.annotate(text, (middle, scale * shape(middle)), xytext=offset,
                      textcoords="offset points", color=MUTED, fontsize=8.5, ha=align)

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("Number of bodies N")
    axes.set_ylabel("Time per call (ms, log scale)")
    axes.set_title("Barnes-Hut scales far better than direct summation", pad=22)
    threads = next((r["value"] for r in rows if r["metric"] == "omp_threads"), "?")
    subtitle(axes, f"One force calculation on the random preset, {threads} threads. "
                   "Dotted: ideal N² and N log N growth")
    axes.legend(loc="upper left")
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    return save(figure, "gravity_vs_n.png")


def theta_tradeoff(rows, path: Path) -> Path:
    times, errors = defaultdict(dict), defaultdict(dict)  # N -> {theta: value}
    for row in rows:
        if row["benchmark"] != "gravity_barnes_hut":
            continue
        n, theta = field(row["config"], "N"), field(row["config"], "theta")
        target = times if row["metric"] == "time" else errors
        target[int(n)][float(theta)] = float(row["value"])
    sizes = sorted(n for n in times if errors.get(n))
    # At most three sizes: smallest, middle, largest.
    if len(sizes) > 3:
        sizes = [sizes[0], sizes[len(sizes) // 2], sizes[-1]]

    figure, axes = plt.subplots(figsize=(8, 5.2))
    for color, n in zip(SERIES, sizes):
        thetas = sorted(set(times[n]) & set(errors[n]))
        xs = [errors[n][t] * 100 for t in thetas]
        ys = [times[n][t] for t in thetas]
        axes.plot(xs, ys, color=color, marker="o", markeredgecolor=SURFACE,
                  markeredgewidth=1.5, label=f"N = {n:,}")
        for x, y, t in zip(xs, ys, thetas):
            axes.annotate(f"θ={t:g}", (x, y), xytext=(5, 5), textcoords="offset points",
                          color=MUTED, fontsize=8)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("RMS force error vs direct summation (%, log scale)")
    axes.set_ylabel("Time per call (ms, log scale)")
    axes.set_title("Opening angle θ trades accuracy for speed", pad=22)
    subtitle(axes, "Barnes-Hut force calculation; larger θ treats more of the tree as "
                   "single points")
    axes.legend(loc="upper right")
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    return save(figure, "theta_tradeoff.png")


def thread_scaling(rows, path: Path) -> Path:
    series = defaultdict(dict)  # name -> {threads: ms}
    names = {"gravity_direct": "Direct gravity", "gravity_barnes_hut": "Barnes-Hut",
             "collisions": "Collisions"}
    for row in rows:
        threads, n = field(row["config"], "threads"), field(row["config"], "N")
        if threads is None or row["benchmark"] not in names:
            continue
        series[f"{names[row['benchmark']]}, N = {int(n):,}"][int(threads)] = float(row["value"])

    figure, axes = plt.subplots(figsize=(8, 5.2))
    top = max(max(points) for points in series.values())
    axes.plot([1, top], [1, top], color=MUTED, linewidth=1, linestyle=(0, (1, 2)), zorder=1)
    axes.annotate("ideal (p threads = p× faster)", (top, top), xytext=(-4, 6),
                  textcoords="offset points", color=MUTED, fontsize=8.5, ha="right")
    ordered = sorted(series.items(), key=lambda item: -max(item[1][1] / v
                                                            for v in item[1].values()))
    previous = None
    for color, (name, points) in zip(SERIES, ordered):
        threads = sorted(points)
        speedups = [points[1] / points[t] for t in threads]
        axes.plot(threads, speedups, color=color, marker="o", markeredgecolor=SURFACE,
                  markeredgewidth=1.5, label=name)
        # Labels go from the top down; push one down if it would overlap the last.
        dy = 0.0
        if previous is not None and previous - speedups[-1] < 0.9:
            dy = -11.0 * (1 - (previous - speedups[-1]) / 0.9)
        label_end(axes, threads[-1], speedups[-1], f"{speedups[-1]:.1f}×", color, dy=dy)
        previous = speedups[-1] + dy / 11.0 * 0.9
    axes.set_xlabel("OpenMP threads")
    axes.set_ylabel("Speedup over 1 thread")
    axes.set_xlim(0, top * 1.12)
    axes.set_ylim(0, top * 1.05)
    axes.set_title("How each kernel speeds up with more threads", pad=22)
    subtitle(axes, "Speedup = time on 1 thread / time on p threads, same particles")
    axes.legend(loc="upper left")
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    return save(figure, "thread_scaling.png")


def scenarios(rows, path: Path) -> Path:
    data = defaultdict(dict)  # scenario -> {threads: ms}
    sizes = {}
    for row in rows:
        threads = int(field(row["config"], "threads"))
        data[row["benchmark"]][threads] = float(row["value"])
        sizes[row["benchmark"]] = int(field(row["config"], "N"))
    names = list(data)
    all_threads = max(t for points in data.values() for t in points)

    figure, axes = plt.subplots(figsize=(8, 3.6))
    height = 0.36
    for k, name in enumerate(names):
        for offset, threads, color in ((-height / 2 - 0.01, 1, SERIES[1]),
                                       (height / 2 + 0.01, all_threads, SERIES[0])):
            value = data[name].get(threads)
            if value is None:
                continue
            axes.barh(k + offset, value, height=height, color=color,
                      label=f"{threads} thread{'s' if threads > 1 else ''}" if k == 0 else None)
            text = f"{value:,.1f} ms"
            if threads == all_threads and 1 in data[name]:
                text += f"  ({data[name][1] / value:.1f}× faster)"
            axes.annotate(text, (value, k + offset), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=9, color=TEXT)
    axes.set_yticks(range(len(names)))
    axes.set_yticklabels([f"{n.replace('_', ' ').capitalize()}\n{sizes[n]:,} bodies"
                          for n in names])
    axes.invert_yaxis()
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("Time per step (ms)")
    axes.set_xlim(0, max(max(v.values()) for v in data.values()) * 1.18)
    axes.set_title("Showcase scenarios: cost of one time step", pad=22)
    subtitle(axes, "Barnes-Hut θ = 0.7 with black-hole sinks, as the scenario scripts "
                   "print; first steps of each run")
    axes.legend(loc="lower right")
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return save(figure, "scenarios.png")


def history(rows, path: Path) -> Path:
    workloads = defaultdict(lambda: defaultdict(dict))  # workload -> label -> threads -> s
    descriptions, order = {}, []
    for row in rows:
        label, rest = row["config"].split(" | ", 1)
        label = f"{row['commit']}  {label}"
        if label not in order:
            order.append(label)
        threads = int(field(rest, "threads"))
        workloads[row["benchmark"]][label][threads] = float(row["value"])
        descriptions[row["benchmark"]] = rest.rsplit(" threads=", 1)[0]
    all_threads = max(int(field(r["config"], "threads")) for r in rows)

    figure, panels = plt.subplots(1, len(workloads), figsize=(4.2 * len(workloads), 4.6),
                                  sharey=True)
    panels = panels if len(workloads) > 1 else [panels]
    for axes, (name, by_commit) in zip(panels, workloads.items()):
        for y, label in enumerate(order):
            points = by_commit.get(label)
            if not points:
                axes.annotate("not supported yet", (0.02, y), xycoords=("axes fraction", "data"),
                              color=MUTED, fontsize=8, va="center")
                continue
            values = [points.get(1), points.get(all_threads)]
            present = [v for v in values if v is not None]
            axes.plot([min(present), max(present)], [y, y], color=GRID, linewidth=2, zorder=1)
            if values[1] is not None:
                axes.plot([values[1]], [y], "o", color=SERIES[0], markersize=8,
                          markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3,
                          label=f"{all_threads} threads" if y == len(order) - 1 else None)
            if values[0] is not None:  # a ring, so it stays visible over the other dot
                axes.plot([values[0]], [y], "o", markerfacecolor="none", markersize=11,
                          markeredgecolor=SERIES[1], markeredgewidth=2.2, zorder=4,
                          label="1 thread" if y == len(order) - 1 else None)
            best = min(present)
            axes.annotate(f"{best:.2g} s", (best, y), xytext=(0, 9),
                          textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        axes.set_xscale("log")
        axes.set_title(descriptions[name], fontsize=10.5, pad=8)
        axes.set_xlabel("Wall time (s, log scale)")
        axes.grid(axis="y", visible=False)
        axes.margins(x=0.25)
    panels[0].set_yticks(range(len(order)))
    panels[0].set_yticklabels(order)
    panels[0].set_ylim(len(order) - 0.5, -0.7)
    handles, labels = [], []
    for axes in panels:
        for handle, text in zip(*axes.get_legend_handles_labels()):
            if text not in labels:
                handles.append(handle)
                labels.append(text)
    figure.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.99))
    figure.suptitle("The same workloads at each commit", x=0.01, ha="left",
                    fontweight="bold", fontsize=13, color=TEXT)
    footer(figure, rows, path)
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    return save(figure, "history.png")


def save(figure, name: str) -> Path:
    PLOTS.mkdir(parents=True, exist_ok=True)
    target = PLOTS / name
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for suite in SUITES:
        parser.add_argument(f"--{suite}", type=Path,
                            help=f"{suite} results file (default: newest)")
    args = parser.parse_args()
    style()

    graphs = {"core": (gravity_vs_n, theta_tradeoff), "scaling": (thread_scaling,),
              "scenarios": (scenarios,), "history": (history,)}
    for suite, functions in graphs.items():
        path = getattr(args, suite) or newest(suite)
        if path is None:
            print(f"No {suite} results yet: run benchmarks/"
                  f"{'run_benchmarks' if suite == 'core' else 'bench_' + suite}.py")
            continue
        rows = [r for r in load(path) if r["benchmark"] != "environment" or suite == "core"]
        for function in functions:
            print(f"{function(rows, path).relative_to(HERE.parent)}  (from {path.name})")


if __name__ == "__main__":
    main()
