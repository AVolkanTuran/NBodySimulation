"""Shared helpers for the benchmark scripts.

Every script writes one CSV in "long" format (one measurement per row) to
benchmarks/results/<date>_<commit>_<suite>.csv with the columns in FIELDS. Each row
records the commit, CPU and thread count, so results from different machines and
commits can be compared side by side, and plot_benchmarks.py can read any of them.
"""

import csv
import datetime
import io
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIELDS = ["timestamp", "commit", "cpu", "logical_cpus",
          "benchmark", "config", "metric", "value", "unit"]


def find_executable(build_dir: Path, name: str) -> Path:
    for path in (build_dir / f"{name}.exe", build_dir / "Release" / f"{name}.exe",
                 build_dir / name, build_dir / "Release" / name):
        if path.is_file():
            return path
    sys.exit(f"Could not find {name} in {build_dir}. Build it first:\n"
             "  cmake -S . -B build\n  cmake --build build --config Release")


def git_commit(directory: Path = ROOT) -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=directory,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=directory, capture_output=True, text=True,
                               check=True).stdout
        return commit + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment(threads: int | None = None) -> dict[str, str]:
    """Child-process environment, optionally with OMP_NUM_THREADS set."""
    env = dict(os.environ)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    return env


def full_speed(process: subprocess.Popen) -> None:
    """Opt a child process out of Windows power throttling (EcoQoS).

    Windows 11 runs background processes, such as ones started from a script, on the
    slow efficiency cores of hybrid CPUs (Intel 12th gen and later). A 1-thread
    benchmark then measures an efficiency core and every speedup looks ~3x too good.
    Does nothing on other systems."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    # Version 1; control EXECUTION_SPEED (1) and turn it off (state 0).
    state = PowerThrottlingState(1, 1, 0)
    process_power_throttling = 4
    ctypes.windll.kernel32.SetProcessInformation(
        wintypes.HANDLE(int(process._handle)), process_power_throttling,
        ctypes.byref(state), ctypes.sizeof(state))


def run_process(command: list, threads: int | None = None, cwd: Path = ROOT,
                capture: bool = False) -> str:
    """Run a command at full speed (see full_speed); return its stdout if captured."""
    process = subprocess.Popen([str(part) for part in command], cwd=cwd,
                               env=environment(threads), text=True,
                               stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                               stderr=subprocess.PIPE)
    full_speed(process)
    output, errors = process.communicate()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command, output, errors)
    return output or ""


def csv_rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def run_csv(command: list, threads: int | None = None) -> list[dict[str, str]]:
    """Run a command that prints benchmark CSV rows and return them."""
    label = f"OMP_NUM_THREADS={threads} " if threads else ""
    print(f"  $ {label}{' '.join(str(part) for part in command)}", flush=True)
    return csv_rows(run_process(command, threads, capture=True))


def time_command(command: list, repeats: int, threads: int | None = None,
                 cwd: Path = ROOT, quiet: bool = False) -> float:
    """Median wall time of a command in seconds. A run slower than SLOW_RUN seconds is
    not repeated: one sample of a long run is already precise enough."""
    command = [str(part) for part in command]
    if not quiet:
        label = f"OMP_NUM_THREADS={threads} " if threads else ""
        print(f"  $ {label}{' '.join(command)} (x{repeats})", flush=True)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run_process(command, threads, cwd)
        times.append(time.perf_counter() - start)
        if times[-1] > SLOW_RUN:
            break
    return statistics.median(times)


SLOW_RUN = 20.0


def warm_up(executable: Path) -> None:
    """Launch a freshly built program once, untimed. On Windows the first launch of a
    new .exe can take ~1 s longer while antivirus scans it."""
    subprocess.run([str(executable), "--steps", "1"], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, cwd=executable.parent)


def measurement(benchmark: str, config: str, metric: str, value: float, unit: str,
                **extra: str) -> dict[str, str]:
    return {"benchmark": benchmark, "config": config, "metric": metric,
            "value": f"{value:.6g}", "unit": unit, **extra}


def save_results(rows: list[dict[str, str]], suite: str, output: Path | None = None,
                 commit: str | None = None) -> Path:
    """Write rows (plus shared metadata) to a results CSV and print a summary.
    A row may override the metadata, e.g. its own `commit`."""
    now = datetime.datetime.now()
    metadata = {
        "timestamp": now.isoformat(timespec="seconds"),
        "commit": commit or git_commit(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": str(os.cpu_count()),
    }
    output = output or RESULTS / f"{now:%Y-%m-%d_%H%M%S}_{metadata['commit']}_{suite}.csv"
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
    shown = output.relative_to(ROOT) if output.is_relative_to(ROOT) else output
    print(f"\nSaved {len(rows)} results to {shown}")
    return output
