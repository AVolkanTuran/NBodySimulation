"""Benchmark the Pygame viewer's per-frame cost (headless).

Plays a trajectory and times update + draw for each frame, with trails on and off.
Prints CSV rows to stdout:

    benchmark,config,metric,value,unit

Usage: python benchmarks/bench_viewer.py trajectory.csv [--frames 200]

Normally run through benchmarks/run_benchmarks.py, which records the trajectory first.
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pygame  # noqa: E402

from visualize import TRAIL_LENGTH, Viewer, load_trajectory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--frames", type=int, default=200,
                        help="Frames to time for each setting (default: 200)")
    args = parser.parse_args()

    start = time.perf_counter()
    frames = load_trajectory(args.trajectory)
    load_s = time.perf_counter() - start
    bodies = len(frames[0].particles)
    # Skip the first TRAIL_LENGTH frames so trails are full length while timing.
    needed = TRAIL_LENGTH + args.frames
    if len(frames) < needed:
        sys.exit(f"Trajectory has {len(frames)} frames; need at least {needed}")

    config = f"N={bodies}"
    print("benchmark,config,metric,value,unit")
    print(f"viewer_load,{config} frames={len(frames)},time,{load_s * 1000:.6g},ms")

    pygame.init()
    try:
        viewer = Viewer(frames, (1100, 750), 1.0)
        surface = pygame.Surface(viewer.size)
        for trails in (True, False):
            viewer.restart()
            viewer.show_trails = trails
            for _ in range(TRAIL_LENGTH):
                viewer.step_forward()
            times = []
            for _ in range(args.frames):
                tick = time.perf_counter()
                viewer.step_forward()
                viewer.draw(surface, 60)
                times.append((time.perf_counter() - tick) * 1000)
            name = "viewer_frame_trails_on" if trails else "viewer_frame_trails_off"
            print(f"{name},{config},median_time,{statistics.median(times):.6g},ms")
            print(f"{name},{config},p95_time,{sorted(times)[int(0.95 * len(times))]:.6g},ms")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
