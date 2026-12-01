"""Benchmark the fragmentation collision mode.

All parts use the debris-disk scenario (scenarios/debris_disk.py) with a low density
(big bodies), so that many pairs collide every step. Four parts, each one a block of
rows in the results file:

  kernel    One collision step in each mode (bounce, merge, fragment) on the disk, from
            bench_parallel, with all threads and with 1 thread. Also records how many
            pairs touched and how many bodies there are afterwards. This is the pure
            collision cost: neighbour search (parallel) plus resolution (serial).
  modes     The cost of a whole simulation step with --collisions none, bounce, merge and
            fragment, so you can see what each mode adds on top of the gravity. The
            difference between two runs of different length divided by the extra steps
            is the cost of one step, without start-up time. Each run's body count at its
            last progress line is recorded too (it grows when bodies fragment).
  scaling   fragment vs bounce for 2,500 to 20,000 bodies. The number of collisions per
            step grows like N^2 here, so this shows how the cost grows with the load.
  pieces    fragment with 2, 6 and 12 fragments per collision.

In a fragmentation run the forces are recomputed after any step with a collision (the
accelerations of the new bodies are needed), so a step with contacts costs roughly two
gravity calculations. The "modes" part makes that visible.

    python benchmarks/bench_fragmentation.py            # ~10 minutes
    python benchmarks/bench_fragmentation.py --quick    # small runs, ~1 minute
    python benchmarks/bench_fragmentation.py --parts kernel,modes

Results go to benchmarks/results/<date>_<commit>_fragmentation.csv.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench_scenarios import simulator_arguments
from common import ROOT, find_executable, measurement, run_csv, run_process, save_results

DENSITY = "30"          # low density = big bodies = many collisions
PARTS = ("kernel", "modes", "scaling", "pieces")
PROGRESS = re.compile(r"Step: (\d+) \((\d+) bodies\)")


def generate_disk(directory: Path, particles: int, *options: str) -> tuple[Path, list[str]]:
    """Write a debris disk; return its CSV and the simulator options its script prints."""
    path = directory / f"disk_{particles}.csv"
    printed = subprocess.run(
        [sys.executable, ROOT / "scenarios" / "debris_disk.py", path, "--particles",
         str(particles), "--density", DENSITY, "--min-mass", "3e-7", *options],
        capture_output=True, text=True, check=True, cwd=ROOT).stdout
    return path, simulator_arguments(printed)


def with_option(arguments: list[str], name: str, value: str) -> list[str]:
    """The options with `name` set to `value` (replaced or added)."""
    arguments = list(arguments)
    if name in arguments:
        arguments[arguments.index(name) + 1] = value
    else:
        arguments += [name, value]
    return arguments


def timed_run(simulator: Path, arguments: list[str], steps: int,
              threads: int) -> tuple[float, tuple[int, int] | None]:
    """Wall time of a run, and (step, bodies) from its last progress line."""
    command = [simulator, *arguments, "--steps", str(steps)]
    print(f"  $ OMP_NUM_THREADS={threads} {' '.join(str(c) for c in command)}", flush=True)
    start = time.perf_counter()
    output = run_process(command, threads, capture=True)
    elapsed = time.perf_counter() - start
    progress = PROGRESS.findall(output)
    return elapsed, (int(progress[-1][0]), int(progress[-1][1])) if progress else None


def step_cost(simulator: Path, arguments: list[str], steps: tuple[int, int], threads: int,
              benchmark: str, config: str) -> list[dict[str, str]]:
    short, long = steps
    t_short, _ = timed_run(simulator, arguments, short, threads)
    t_long, last = timed_run(simulator, arguments, long, threads)
    config = f"{config} threads={threads}"
    rows = [measurement(benchmark, config, "step_time",
                        (t_long - t_short) / (long - short) * 1000, "ms")]
    if last:
        rows.append(measurement(benchmark, config, f"bodies_at_step_{last[0]}", last[1],
                                "bodies"))
    return rows


def print_summary(rows: list[dict[str, str]]) -> None:
    steps = {(r["benchmark"], r["config"]): float(r["value"])
             for r in rows if r["metric"] == "step_time"}
    if not steps:
        return
    print("\nCost of one simulation step (the modes part is compared with --collisions none):")
    for (benchmark, config), ms in steps.items():
        baseline = steps.get(("step_none", config))
        note = f"   {ms / baseline:.2f}x of none" if baseline and benchmark != "step_none" else ""
        print(f"  {benchmark:<18} {config:<32} {ms:>9.2f} ms{note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true", help="Small runs")
    parser.add_argument("--parts", default=",".join(PARTS),
                        help=f"Parts to run, comma-separated (default: all of {','.join(PARTS)})")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    parts = args.parts.split(",")
    for part in parts:
        if part not in PARTS:
            parser.error(f"unknown part '{part}'; choose from {', '.join(PARTS)}")

    simulator = find_executable(args.build_dir, "nbody_simulation")
    bench = find_executable(args.build_dir, "bench_parallel")
    cpus = os.cpu_count() or 1
    thread_counts = sorted({cpus, 1})
    main_n = 3000 if args.quick else 10000
    # The simulator prints a progress line every 100 steps, so these runs end with the
    # line for step 100 (quick) or step 200, which gives the body count at that point.
    run_steps = (11, 111) if args.quick else (21, 201)
    rows: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        disk, arguments = generate_disk(directory, main_n)

        if "kernel" in parts:
            print("[kernel] one collision step per mode", flush=True)
            for threads in thread_counts:
                for row in run_csv([bench, "--mode", "collisions", "--input", str(disk),
                                    "--name", "disk"], threads=threads):
                    if row["benchmark"] != "environment":
                        row["config"] = f"{row['config']} threads={threads}"
                        rows.append(row)

        if "modes" in parts:
            print("[modes] whole steps with each collision mode", flush=True)
            for threads in thread_counts:
                for mode in ("none", "bounce", "merge", "fragment"):
                    rows += step_cost(simulator, with_option(arguments, "--collisions", mode),
                                      run_steps, threads, f"step_{mode}", f"disk N={main_n}")

        if "scaling" in parts:
            print("[scaling] fragment and bounce against the number of bodies", flush=True)
            for n in ([2000, 4000] if args.quick else [2500, 5000, 10000, 20000]):
                _, sized = generate_disk(directory, n)
                for mode in ("bounce", "fragment"):
                    rows += step_cost(simulator, with_option(sized, "--collisions", mode),
                                      run_steps, cpus, f"scaling_{mode}", f"disk N={n}")

        if "pieces" in parts:
            print("[pieces] fragment with different numbers of pieces", flush=True)
            for pieces in (2, 6, 12):
                rows += step_cost(simulator,
                                  with_option(arguments, "--fragments", str(pieces)),
                                  run_steps, cpus, "pieces_fragment",
                                  f"disk N={main_n} pieces={pieces}")

    save_results(rows, "fragmentation", args.output)
    print_summary(rows)


if __name__ == "__main__":
    main()
