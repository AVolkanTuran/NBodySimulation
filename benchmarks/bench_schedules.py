"""Which OpenMP loop schedule is best for the Barnes-Hut tree walk?

The walk is one loop over all bodies, and a body's cost depends on where it is: a body
in the dense core of a galaxy opens far more tree nodes than one in the outskirts. A
schedule decides how those iterations are handed to threads:

  static        equal blocks, fixed in advance: no overhead, but one thread can get
                all the expensive bodies and the others wait for it
  static-64     blocks of 64 dealt out round-robin: spreads neighbouring (similarly
                expensive) bodies over the threads
  dynamic-N     a thread takes the next N bodies whenever it is free: balances the
                load best, but each hand-out costs a little (so tiny chunks hurt)
  guided        like dynamic with chunks that start large and shrink; guided-64 never
                goes below 64
  dynamic-64    what the simulator uses now

bench_parallel times the same loop under all eight schedules on the same finished
tree, so the only difference between the numbers is the schedule. Workloads:

  random   uniform random cloud: every body costs about the same, so static should
           do well and dynamic only adds overhead
  galaxy   two-galaxy collision (scenarios/galaxy_collision.py): clustered, uneven cost
  disk     debris ring around a star (scenarios/debris_disk.py): a thin ring plus one
           very heavy body

By default it runs with all logical CPUs; give --threads 4,16 to see how the best
schedule changes with the thread count. Differences of a few percent are noise.

    python benchmarks/bench_schedules.py             # ~3 minutes
    python benchmarks/bench_schedules.py --quick     # small workloads, ~20 seconds
    python benchmarks/bench_schedules.py --threads 4,16

Results go to benchmarks/results/<date>_<commit>_schedules.csv.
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


def generate(directory: Path, script: str, name: str, *options: str) -> Path:
    path = directory / f"{name}.csv"
    subprocess.run([sys.executable, ROOT / "scenarios" / script, path, *options],
                   capture_output=True, text=True, check=True, cwd=ROOT)
    return path


def workloads(directory: Path, quick: bool) -> list[tuple[str, list[str], float]]:
    """(name, bench_parallel arguments, theta) for each workload; theta as the
    scenario scripts use it."""
    if quick:
        galaxy = generate(directory, "galaxy_collision.py", "galaxy",
                          "--stars", "2000", "--halo", "2000")
        disk = generate(directory, "debris_disk.py", "disk", "--particles", "5000")
        random_sizes = ["10000"]
    else:
        galaxy = generate(directory, "galaxy_collision.py", "galaxy")
        disk = generate(directory, "debris_disk.py", "disk", "--particles", "40000")
        random_sizes = ["80000"]
    return [("random", random_sizes, 0.5),
            ("galaxy", ["--input", str(galaxy), "--name", "galaxy"], 0.7),
            ("disk", ["--input", str(disk), "--name", "disk"], 0.5)]


def print_ranking(rows: list[dict[str, str]]) -> None:
    groups: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        match = re.search(r"^(.*) schedule=(\S+) threads=(\d+)$", row["config"])
        if row["metric"] != "time" or not match:
            continue
        groups[(match.group(1), match.group(3))][match.group(2)] = float(row["value"])

    print("\nTree walk time per schedule (fastest first):")
    for (workload, threads), by_schedule in groups.items():
        best = min(by_schedule.values())
        print(f"\n  {workload}, {threads} threads")
        for schedule, ms in sorted(by_schedule.items(), key=lambda item: item[1]):
            marker = "  <- fastest" if ms == best else ""
            print(f"    {schedule:<12} {ms:>9.2f} ms   {100 * (ms / best - 1):>+6.1f}%{marker}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true", help="Smaller workloads")
    parser.add_argument("--threads", help="Comma-separated thread counts (default: all CPUs)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    bench = find_executable(args.build_dir, "bench_parallel")
    cpus = os.cpu_count() or 1
    counts = [int(t) for t in args.threads.split(",")] if args.threads else [cpus]

    rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory() as directory:
        for name, arguments, theta in workloads(Path(directory), args.quick):
            print(f"[{name}]", flush=True)
            for threads in counts:
                measured = run_csv([bench, "--mode", "schedules", "--theta", str(theta),
                                    *arguments], threads=threads)
                for row in measured:
                    if row["benchmark"] == "environment":
                        continue
                    row["config"] = f"{row['config']} threads={threads}"
                    rows.append(row)
    save_results(rows, "schedules", args.output)
    print_ranking(rows)


if __name__ == "__main__":
    main()
