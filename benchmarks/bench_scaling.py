"""Thread scaling: how much faster do the OpenMP kernels get with more threads?

Runs bench_gravity at 1, 2, 4, ... threads (OMP_NUM_THREADS) on the same particles:
  - N=20,000: direct gravity, Barnes-Hut (theta 0.5) and collisions
  - N=200,000: Barnes-Hut and collisions (direct would take minutes per run)

Speedup = time on 1 thread / time on p threads; the ideal is p. Most desktop CPUs
stop scaling linearly once threads outnumber the fast cores (hybrid Intel chips mix
performance and efficiency cores, and two hyperthreads share one core).

    python benchmarks/bench_scaling.py           # ~5 minutes
    python benchmarks/bench_scaling.py --quick   # ~30 seconds

Results go to benchmarks/results/<date>_<commit>_scaling.csv.
"""

import argparse
import os
from pathlib import Path

from common import ROOT, find_executable, run_csv, save_results


def thread_counts(maximum: int, quick: bool) -> list[int]:
    counts = [1, 4] if quick else [1, 2, 4, 8, 12, 16, 24]
    return sorted({c for c in counts if c < maximum} | {maximum})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true", help="Fewer threads, smaller N")
    parser.add_argument("--max-threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    bench_gravity = find_executable(args.build_dir, "bench_gravity")
    small, large = ("5000", "50000") if args.quick else ("20000", "200000")
    rows: list[dict[str, str]] = []
    for threads in thread_counts(args.max_threads, args.quick):
        print(f"[{threads} threads]", flush=True)
        measured = run_csv([bench_gravity, "--thetas", "0.5", "--no-error",
                            "--direct-max", small, small, large], threads=threads)
        for row in measured:
            if row["benchmark"] == "environment" or row["metric"] != "time":
                continue
            row["config"] = f"{row['config']} threads={threads}"
            rows.append(row)
    save_results(rows, "scaling", args.output)


if __name__ == "__main__":
    main()
