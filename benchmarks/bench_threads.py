"""Thread scaling of a simulation step, phase by phase.

Runs bench_parallel (--mode phases) at 1, 2, 4, 8, 16 and 32 threads (OMP_NUM_THREADS)
on the same bodies and times every part of a step separately:

  tree_build          building the octree (the part that was serial before the
                      parallel build)
  tree_walk           computing every body's force from the finished tree
  gravity_barnes_hut  build + walk, i.e. what one force calculation costs
  gravity_direct      direct summation (only for the smaller workloads)
  kick_drift          the leapfrog velocity and position updates
  diagnostics         the O(N^2) energy sum (only for the smaller workloads)
  collisions_*        one collision step in each mode, including fragmentation

on these workloads:

  random   the default random cloud, 20,000 and 80,000 bodies (uniform, so the work is
           spread evenly)
  galaxy   the two-galaxy collision from scenarios/galaxy_collision.py, 80,002 bodies
           (strongly clustered, so some bodies cost far more than others)
  disk     a dense debris ring from scenarios/debris_disk.py, 20,000 bodies (many
           collisions, which exercises fragmentation)

Speedup = time on 1 thread / time on p threads; the ideal is p. A phase that stops
scaling early has a serial part (Amdahl's law) or is limited by memory bandwidth, and
the table at the end shows which one it is. Threads beyond the number of logical CPUs
are skipped unless you pass --exact.

    python benchmarks/bench_threads.py             # ~10 minutes
    python benchmarks/bench_threads.py --quick     # small workloads, ~1 minute
    python benchmarks/bench_threads.py --threads 1,4,8 --exact

Results go to benchmarks/results/<date>_<commit>_threads.csv.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from common import ROOT, find_executable, run_csv, save_results

DEFAULT_THREADS = "1,2,4,8,16,32"


def thread_counts(requested: list[int], cpus: int, exact: bool) -> list[int]:
    """The requested counts that fit the machine, plus all of its CPUs."""
    if exact:
        return sorted(set(requested))
    return sorted({t for t in requested if t <= cpus} | {cpus})


def generate(directory: Path, script: str, name: str, *options: str) -> Path:
    path = directory / f"{name}.csv"
    subprocess.run([sys.executable, ROOT / "scenarios" / script, path, *options],
                   capture_output=True, text=True, check=True, cwd=ROOT)
    return path


def workloads(directory: Path, quick: bool) -> list[tuple[str, list[str]]]:
    """(name, bench_parallel arguments) for each workload."""
    if quick:
        galaxy = generate(directory, "galaxy_collision.py", "galaxy",
                          "--stars", "2000", "--halo", "2000")
        disk = generate(directory, "debris_disk.py", "disk", "--particles", "5000",
                        "--density", "30")
        return [("random", ["5000"]),
                ("galaxy", ["--input", str(galaxy), "--name", "galaxy"]),
                ("disk", ["--input", str(disk), "--name", "disk"])]
    galaxy = generate(directory, "galaxy_collision.py", "galaxy")
    disk = generate(directory, "debris_disk.py", "disk", "--particles", "20000",
                    "--density", "30")
    return [("random", ["20000", "80000"]),
            ("galaxy", ["--input", str(galaxy), "--name", "galaxy"]),
            ("disk", ["--input", str(disk), "--name", "disk"])]


def print_speedups(rows: list[dict[str, str]], counts: list[int]) -> None:
    table: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for row in rows:
        match = re.search(r" threads=(\d+)$", row["config"])
        if row["metric"] != "time" or not match:
            continue
        base = row["config"][:match.start()]
        table[(row["benchmark"], base)][int(match.group(1))] = float(row["value"])

    print("\nSpeedup over 1 thread (ideal = the thread count):")
    print(f"  {'':<46}" + "".join(f"{t:>8}" for t in counts))
    for (benchmark, config), by_threads in table.items():
        if 1 not in by_threads:
            continue
        cells = "".join(f"{by_threads[1] / by_threads[t]:>7.1f}x" if t in by_threads
                        else f"{'-':>8}" for t in counts)
        print(f"  {benchmark + ' ' + config:<46}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true", help="Small workloads, fewer threads")
    parser.add_argument("--threads", default=DEFAULT_THREADS,
                        help=f"Comma-separated thread counts (default: {DEFAULT_THREADS})")
    parser.add_argument("--exact", action="store_true",
                        help="Use exactly the --threads list, even above the CPU count")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    bench = find_executable(args.build_dir, "bench_parallel")
    cpus = os.cpu_count() or 1
    requested = [1, 4] if args.quick and args.threads == DEFAULT_THREADS else \
        [int(t) for t in args.threads.split(",")]
    counts = thread_counts(requested, cpus, args.exact)
    print(f"{cpus} logical CPUs; thread counts: {counts}", flush=True)

    rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory() as directory:
        for name, arguments in workloads(Path(directory), args.quick):
            print(f"[{name}]", flush=True)
            for threads in counts:
                measured = run_csv([bench, "--mode", "phases", *arguments], threads=threads)
                for row in measured:
                    if row["benchmark"] == "environment":
                        continue
                    row["config"] = f"{row['config']} threads={threads}"
                    rows.append(row)
    save_results(rows, "threads", args.output)
    print_speedups(rows, counts)


if __name__ == "__main__":
    main()
