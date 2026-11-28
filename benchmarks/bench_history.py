"""Compare the simulator across the project's history: build old commits and time them.

Each commit in COMMITS is exported with `git archive` into build/history/<commit>/
(build/ is ignored by git; your working tree is never touched), built with CMake, and
timed on the same workloads with all threads and with 1 thread (OMP_NUM_THREADS=1).
Builds are kept, so later runs only rebuild commits that are new.

Workloads (each runs only on commits whose command line supports it):
  random_1000  default preset, 1,000 random bodies with bounce collisions, direct
               gravity, 500 steps (from ad093cb, the first commit with this preset)
  solar_system the solar-system preset (9 bodies), 20,000 steps
  random_20000 20,000 random bodies with Barnes-Hut gravity, 100 steps (from efc5202,
               the first commit with Barnes-Hut)

Not every change is a pure speed-up: d48a234 went from 2D to 3D (one more coordinate
and an octree instead of a quadtree) and 4d31205 switched to leapfrog integration, so
the bodies follow slightly different paths. Each run is timed as a whole, including
start-up. A run slower than 20 s is timed once instead of three times.

    python benchmarks/bench_history.py           # ~10 minutes the first time (builds)
    python benchmarks/bench_history.py --quick   # fewer steps, one repeat

Results go to benchmarks/results/<date>_<commit>_history.csv; each row's `commit`
column is the commit that was timed.
"""

import argparse
import io
import os
import subprocess
import tarfile
from pathlib import Path

from common import (ROOT, find_executable, git_commit, measurement, save_results,
                    time_command, warm_up)

# commit, short label (shown in the graphs)
COMMITS = [
    ("16e39fe", "Serial 2D"),
    ("ad093cb", "OpenMP gravity"),
    ("efc5202", "Barnes-Hut + grid"),
    ("d48a234", "3D octree, small-N fix"),
    ("4d31205", "Parallel tree, leapfrog"),
]
FIRST_WITH_RANDOM = "ad093cb"
FIRST_WITH_SEED = "efc5202"   # also the first with --particles and --gravity


def workloads(quick: bool) -> list[tuple[str, str, str, list[str]]]:
    """(name, description, first commit that supports it, options)."""
    scale = 5 if quick else 1
    return [
        ("random_1000", f"1,000 bodies, direct, {500 // scale} steps", FIRST_WITH_RANDOM,
         ["--steps", str(500 // scale)]),
        ("solar_system", f"Solar system, {20000 // scale} steps", COMMITS[0][0],
         ["--preset", "solar-system", "--steps", str(20000 // scale)]),
        ("random_20000", f"20,000 bodies, Barnes-Hut, {100 // scale} steps", FIRST_WITH_SEED,
         ["--particles", "20000", "--gravity", "barnes-hut", "--steps", str(100 // scale)]),
    ]


def generator() -> list[str]:
    """Use the same CMake generator as the main build, if there is one."""
    cache = ROOT / "build" / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CMAKE_GENERATOR:INTERNAL="):
                return ["-G", line.split("=", 1)[1]]
    return []


def build(commit: str, work: Path) -> Path:
    source = work / commit
    build_dir = source / "build"
    if not (source / "CMakeLists.txt").is_file():
        print(f"  exporting {commit}", flush=True)
        archive = subprocess.run(["git", "archive", "--format=tar", commit], cwd=ROOT,
                                 capture_output=True, check=True).stdout
        source.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(source, filter="data")
    if not any(build_dir.glob("nbody_simulation*")):
        print(f"  building {commit}", flush=True)
        subprocess.run(["cmake", "-S", str(source), "-B", str(build_dir), *generator()],
                       capture_output=True, check=True)
        subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release",
                        "--target", "nbody_simulation"], capture_output=True, check=True)
    return find_executable(build_dir, "nbody_simulation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="Fewer steps, one repeat")
    parser.add_argument("--repeats", type=int, help="Runs per measurement (median); default 3")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build" / "history")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repeats = args.repeats or (1 if args.quick else 3)

    order = [commit for commit, _ in COMMITS]
    all_threads = os.cpu_count() or 1
    rows: list[dict[str, str]] = []
    for commit, label in COMMITS:
        print(f"[{commit}] {label}", flush=True)
        executable = build(commit, args.work_dir)
        warm_up(executable)
        for name, description, first, options in workloads(args.quick):
            if order.index(commit) < order.index(first):
                continue
            if order.index(commit) >= order.index(FIRST_WITH_SEED):
                options = [*options, "--seed", "1"]
            for threads in (all_threads, 1):
                seconds = time_command([executable, *options], repeats, threads=threads,
                                       cwd=executable.parent)
                rows.append(measurement(name, f"{description} threads={threads}",
                                        "wall_time", seconds, "s",
                                        commit=commit, label=label))
    for row in rows:
        row["config"] = f"{row.pop('label')} | {row['config']}"
    save_results(rows, "history", args.output, commit=git_commit())


if __name__ == "__main__":
    main()
