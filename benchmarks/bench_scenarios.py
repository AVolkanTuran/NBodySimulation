"""Time the showcase scenarios: the galaxy collision and the tidal disruption.

Generates each scenario's initial conditions with its script in scenarios/, takes the
simulator command the script prints, and times it for two different step counts. The
difference divided by the extra steps is the cost of one step, without the time spent
starting up and reading the input file. Each is measured with all threads and with 1.

These are the first steps of each run; later steps cost more or less as the bodies
cluster (Barnes-Hut opens more tree nodes where bodies are dense).

    python benchmarks/bench_scenarios.py           # ~5 minutes
    python benchmarks/bench_scenarios.py --quick   # small versions, ~20 seconds

Results go to benchmarks/results/<date>_<commit>_scenarios.csv.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import ROOT, find_executable, measurement, save_results, time_command

# name, generator script, generator options (full, quick), steps (short, long) for
# (all threads, 1 thread)
SCENARIOS = [
    ("galaxy_collision", "galaxy_collision.py", ([], ["--stars", "2000", "--halo", "2000"]),
     {"all": (10, 60), "one": (2, 12)}),
    ("tidal_disruption", "tidal_disruption.py", ([], ["--particles", "5000"]),
     {"all": (20, 220), "one": (5, 25)}),
    ("debris_disk", "debris_disk.py", ([], ["--particles", "3000"]), 
     {"all": (20, 120), "one": (5, 25)}),
]


def simulator_arguments(printed: str) -> list[str]:
    """The options of the nbody_simulation command a scenario script printed."""
    for line in printed.splitlines():
        words = line.split()
        if words and words[0].endswith(("nbody_simulation.exe", "nbody_simulation")):
            options = words[1:]
            # Drop the output file and sampling: only the physics is timed.
            kept = []
            skip = False
            for word in options:
                if skip:
                    skip = False
                elif word in ("--output", "--sample-every", "--steps"):
                    skip = True
                else:
                    kept.append(word)
            return kept
    raise RuntimeError("The scenario script did not print a simulator command:\n" + printed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true", help="Small versions of each scenario")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    simulator = find_executable(args.build_dir, "nbody_simulation")
    all_threads = os.cpu_count() or 1
    rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory() as directory:
        for name, script, options, steps in SCENARIOS:
            initial = Path(directory) / f"{name}.csv"
            generated = subprocess.run(
                [sys.executable, ROOT / "scenarios" / script, initial,
                 *options[1 if args.quick else 0]],
                capture_output=True, text=True, check=True, cwd=ROOT)
            arguments = simulator_arguments(generated.stdout)
            bodies = sum(1 for line in initial.open(encoding="utf-8")
                         if line.strip() and not line.startswith("#")) - 1
            print(f"[{name}] {bodies} bodies", flush=True)
            for label, threads in (("all", all_threads), ("one", 1)):
                short, long = steps[label]
                times = [time_command([simulator, *arguments, "--steps", str(count)], 1,
                                      threads=threads) for count in (short, long)]
                per_step = (times[1] - times[0]) / (long - short) * 1000
                rows.append(measurement(name, f"N={bodies} threads={threads}",
                                        "step_time", per_step, "ms"))
    save_results(rows, "scenarios", args.output)


if __name__ == "__main__":
    main()
