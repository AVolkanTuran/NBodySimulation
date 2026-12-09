"""Direct summation vs Barnes-Hut on the three showcase scenarios.

Generates each scenario with its script in scenarios/, takes the simulator command the
script prints (its own theta, timestep, softening and collision mode), and times it
with --gravity barnes-hut and --gravity direct, both on all threads. Each is timed at
two step counts; the difference divided by the extra steps is the cost of one step,
without start-up time. The scenario's default number of steps is saved too, so
presentation/scenario_runtime.py can estimate the length of a full run.

    python benchmarks/bench_runtime.py           # ~3 minutes
    python benchmarks/bench_runtime.py --quick   # small versions, ~20 seconds

Results go to benchmarks/results/<date>_<commit>_runtime.csv.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from bench_scenarios import simulator_arguments
from common import ROOT, find_executable, measurement, save_results, time_command, warm_up

# name, generator script, quick generator options, steps (short, long) per gravity
SCENARIOS = [
    ("galaxy_collision", "galaxy_collision.py", ["--stars", "2000", "--halo", "2000"],
     {"barnes-hut": (10, 40), "direct": (2, 6)}),
    ("tidal_disruption", "tidal_disruption.py", ["--particles", "5000"],
     {"barnes-hut": (20, 120), "direct": (2, 8)}),
    ("debris_disk", "debris_disk.py", ["--particles", "3000"],
     {"barnes-hut": (20, 220), "direct": (10, 60)}),
]


def default_steps(printed: str) -> int:
    """The --steps value of the simulator command a scenario script printed."""
    for line in printed.splitlines():
        words = line.split()
        if words and words[0].endswith(("nbody_simulation.exe", "nbody_simulation")):
            return int(words[words.index("--steps") + 1])
    raise RuntimeError("The scenario script did not print a simulator command:\n" + printed)


def with_gravity(arguments: list[str], gravity: str) -> list[str]:
    arguments = list(arguments)
    arguments[arguments.index("--gravity") + 1] = gravity
    return arguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--quick", action="store_true", help="Small versions of each scenario")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    simulator = find_executable(args.build_dir, "nbody_simulation")
    warm_up(simulator)
    rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory() as directory:
        for name, script, quick_options, steps in SCENARIOS:
            initial = Path(directory) / f"{name}.csv"
            printed = subprocess.run(
                [sys.executable, ROOT / "scenarios" / script, initial,
                 *(quick_options if args.quick else [])],
                capture_output=True, text=True, check=True, cwd=ROOT).stdout
            arguments = simulator_arguments(printed)
            total = default_steps(printed)
            bodies = sum(1 for line in initial.open(encoding="utf-8")
                         if line.strip() and not line.startswith("#")) - 1
            print(f"[{name}] {bodies} bodies, {total} steps", flush=True)
            for gravity, (short, long) in steps.items():
                command = [simulator, *with_gravity(arguments, gravity)]
                times = [time_command([*command, "--steps", str(count)], 1)
                         for count in (short, long)]
                per_step = (times[1] - times[0]) / (long - short) * 1000
                rows.append(measurement(name, f"N={bodies} gravity={gravity} steps={total}",
                                        "step_time", per_step, "ms"))
    save_results(rows, "runtime", args.output)


if __name__ == "__main__":
    main()
