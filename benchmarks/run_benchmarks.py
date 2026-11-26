"""Run every benchmark and save the results to one CSV file.

Runs:
  1. bench_gravity   - physics kernels: direct vs Barnes-Hut gravity (time and force
                       error) and collisions, at several particle counts
  2. simulator       - end-to-end wall time of nbody_simulation for a fixed seeded run
  3. bench_viewer.py - viewer frame time with trails on and off

Build first (from the repository root):

    cmake -S . -B build
    cmake --build build --config Release

Then:

    python benchmarks/run_benchmarks.py            # full run
    python benchmarks/run_benchmarks.py --quick    # smaller sizes, a few seconds

Results go to benchmarks/results/<date>_<commit>.csv. Every row also records the
commit, CPU and thread count, so results from different machines/commits can be
compared side by side.
"""

import argparse
import csv
import datetime
import io
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
FIELDS = ["timestamp", "commit", "cpu", "logical_cpus",
          "benchmark", "config", "metric", "value", "unit"]


def find_executable(build_dir: Path, name: str) -> Path:
    for path in (build_dir / f"{name}.exe", build_dir / "Release" / f"{name}.exe",
                 build_dir / name, build_dir / "Release" / name):
        if path.is_file():
            return path
    sys.exit(f"Could not find {name} in {build_dir}. Build it first:\n"
             "  cmake -S . -B build\n  cmake --build build --config Release")


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return commit + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def csv_rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def run_csv(command: list[str]) -> list[dict[str, str]]:
    print("  $", " ".join(str(part) for part in command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=ROOT)
    return csv_rows(result.stdout)


def time_simulator(executable: Path, arguments: list[str], repeats: int) -> float:
    command = [str(executable), *arguments]
    print("  $", " ".join(command), f"(x{repeats})", flush=True)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        subprocess.run(command, capture_output=True, check=True, cwd=ROOT)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true",
                        help="Smaller particle counts and fewer repeats")
    parser.add_argument("--output", type=Path,
                        help="CSV path (default: benchmarks/results/<date>_<commit>.csv)")
    args = parser.parse_args()

    simulator = find_executable(args.build_dir, "nbody_simulation")
    bench_gravity = find_executable(args.build_dir, "bench_gravity")
    sizes = ["1000", "5000"] if args.quick else ["1000", "5000", "20000"]
    steps = "500" if args.quick else "2000"
    repeats = 1 if args.quick else 3

    rows: list[dict[str, str]] = []

    print("[1/3] Physics kernels", flush=True)
    rows += run_csv([str(bench_gravity), *sizes])

    print("[2/3] End-to-end simulator (default preset, seed 1, no output file)", flush=True)
    for gravity in ("direct", "barnes-hut"):
        seconds = time_simulator(
            simulator, ["--seed", "1", "--steps", steps, "--gravity", gravity], repeats)
        rows.append({"benchmark": "simulator_run",
                     "config": f"N=1000 steps={steps} gravity={gravity}",
                     "metric": "wall_time", "value": f"{seconds:.6g}", "unit": "s"})

    print("[3/3] Viewer", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        trajectory = Path(directory) / "trajectory.csv"
        subprocess.run([str(simulator), "--seed", "1", "--steps", "3000",
                        "--sample-every", "10", "--output", str(trajectory)],
                       capture_output=True, check=True, cwd=ROOT)
        rows += run_csv([sys.executable, str(HERE / "bench_viewer.py"), str(trajectory),
                         "--frames", "100" if args.quick else "200"])

    metadata = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": str(os.cpu_count()),
    }
    output = args.output or HERE / "results" / (
        f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}_{metadata['commit']}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({**metadata, **row})

    print()
    width = max(len(f"{r['benchmark']} {r['config']}") for r in rows)
    for r in rows:
        label = f"{r['benchmark']} {r['config']}".ljust(width)
        print(f"  {label}  {r['metric']:>16} = {float(r['value']):>10.4g} {r['unit']}")
    print(f"\nSaved {len(rows)} results to {output.relative_to(ROOT) if output.is_relative_to(ROOT) else output}")


if __name__ == "__main__":
    main()
