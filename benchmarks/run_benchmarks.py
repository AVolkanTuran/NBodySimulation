"""Run the core benchmarks and save the results to one CSV file.

Runs:
  1. bench_gravity   - physics kernels: direct vs Barnes-Hut gravity (time and force
                       error) and collisions, at particle counts from 1,000 to 100,000
  2. simulator       - end-to-end wall time of nbody_simulation for a fixed seeded run
  3. bench_viewer.py - viewer frame time with trails on and off

Build first (from the repository root):

    cmake -S . -B build
    cmake --build build --config Release

Then:

    python benchmarks/run_benchmarks.py            # core suite (~3 minutes)
    python benchmarks/run_benchmarks.py --quick    # smaller sizes, a few seconds
    python benchmarks/run_benchmarks.py --all      # every suite, then every graph

Results go to benchmarks/results/<date>_<commit>_core.csv. --all also runs the other
suites (bench_scaling, bench_scenarios, bench_runtime, bench_threads, bench_schedules,
bench_fragmentation), then plot_benchmarks.py, plot_parallel.py and
presentation/scenario_runtime.py.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from common import (HERE, ROOT, find_executable, measurement, run_csv, save_results,
                    time_command)

FULL_SIZES = ["1000", "2000", "5000", "10000", "20000", "50000", "100000"]
QUICK_SIZES = ["1000", "5000"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true",
                        help="Smaller particle counts and fewer repeats")
    parser.add_argument("--all", action="store_true",
                        help="Also run every other suite, then make every graph")
    parser.add_argument("--output", type=Path,
                        help="CSV path (default: benchmarks/results/<date>_<commit>_core.csv)")
    args = parser.parse_args()

    simulator = find_executable(args.build_dir, "nbody_simulation")
    bench_gravity = find_executable(args.build_dir, "bench_gravity")
    sizes = QUICK_SIZES if args.quick else FULL_SIZES
    steps = "500" if args.quick else "2000"
    repeats = 1 if args.quick else 3

    rows: list[dict[str, str]] = []

    print("[1/3] Physics kernels", flush=True)
    rows += run_csv([bench_gravity, *sizes])

    print("[2/3] End-to-end simulator (default preset, seed 1, no output file)", flush=True)
    for gravity in ("direct", "barnes-hut"):
        seconds = time_command(
            [simulator, "--seed", "1", "--steps", steps, "--gravity", gravity], repeats)
        rows.append(measurement("simulator_run", f"N=1000 steps={steps} gravity={gravity}",
                                "wall_time", seconds, "s"))

    print("[3/3] Viewer", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        trajectory = Path(directory) / "trajectory.csv"
        subprocess.run([str(simulator), "--seed", "1", "--steps", "3000",
                        "--sample-every", "10", "--output", str(trajectory)],
                       capture_output=True, check=True, cwd=ROOT)
        rows += run_csv([sys.executable, HERE / "bench_viewer.py", trajectory,
                         "--frames", "100" if args.quick else "200"])

    save_results(rows, "core", args.output)

    if args.all:
        extra = ["--quick"] if args.quick else []
        build = ["--build-dir", str(args.build_dir)]
        for script in ("bench_scaling.py", "bench_scenarios.py", "bench_runtime.py",
                       "bench_threads.py", "bench_schedules.py", "bench_fragmentation.py"):
            print(f"\n=== {script}", flush=True)
            subprocess.run([sys.executable, HERE / script, *build, *extra], check=True)
        for script in (HERE / "plot_benchmarks.py", HERE / "plot_parallel.py",
                       ROOT / "presentation" / "scenario_runtime.py"):
            print(f"\n=== {script.name}", flush=True)
            subprocess.run([sys.executable, script], check=True)


if __name__ == "__main__":
    main()
