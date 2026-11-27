import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

from visualize import (BLACK_HOLE, DARK_MATTER, STAR, Frame, Particle, Trajectory, Viewer,
                       load_trajectory, main, open_trajectory)

BACKGROUND = (8, 12, 24)


class TrajectoryTests(unittest.TestCase):
    def load(self, contents: str) -> list[Frame]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            path.write_text(contents, encoding="utf-8")
            return load_trajectory(path)

    def test_groups_frames_and_sorts_particle_ids(self):
        frames = self.load(
            "step,time,id,mass,x,y\n"
            "0,0,1,10,1,-1\n0,0,0,20,0,0\n"
            "5,0.005,0,20,0.1,0.2\n5,0.005,1,10,0.9,-0.8\n"
        )
        self.assertEqual([frame.step for frame in frames], [0, 5])
        self.assertEqual([particle.id for particle in frames[0].particles], [0, 1])
        self.assertEqual(frames[1].particles[1].y, -0.8)
        self.assertEqual(frames[1].particles[1].z, 0.0)
        self.assertEqual(frames[1].particles[1].radius, 0.0)

    def test_reads_3d_and_2d_radius_formats(self):
        frames = self.load(
            "step,time,id,mass,radius,x,y,z\n"
            "0,0,0,1,0.25,1,2,3\n0,0,1,2,0.5,4,5,6\n"
        )
        self.assertEqual(frames[0].particles[1], Particle(1, 2, 4, 5, z=6, radius=0.5))
        frames = self.load("step,time,id,mass,radius,x,y\n0,0,0,1,0.25,1,2\n")
        self.assertEqual(frames[0].particles[0], Particle(0, 1, 1, 2, z=0, radius=0.25))

    def test_reads_body_types(self):
        frames = self.load(
            "step,time,id,mass,radius,x,y,z,type\n"
            "0,0,0,1,0.1,0,0,0,1\n0,0,1,0,0,1,0,0,0\n0,0,2,1,0,2,0,0,2\n"
        )
        self.assertEqual([p.type for p in frames[0].particles], [1, 0, 2])
        self.assertEqual(frames[0].particles[1].mass, 0)  # massless test particle
        with self.assertRaises(ValueError):
            self.load("step,time,id,mass,radius,x,y,z,type\n0,0,0,1,0.1,0,0,0,7\n")

    def test_bodies_may_merge_away_and_change_mass(self):
        frames = self.load(
            "step,time,id,mass,radius,x,y,z\n"
            "0,0,0,1,0.1,0,0,0\n0,0,1,1,0.1,1,0,0\n"
            "1,1,0,2,0.126,0.5,0,0\n"
        )
        self.assertEqual([len(frame.particles) for frame in frames], [2, 1])
        self.assertEqual(frames[1].particles[0].mass, 2)

    def test_rejects_malformed_or_inconsistent_trajectories(self):
        header = "step,time,id,mass,x,y\n"
        header_3d = "step,time,id,mass,radius,x,y,z\n"
        cases = [
            "", header, "x,y\n0,0\n",
            header + "0,0,0,10,nan,0\n",
            header + "0,0,0,10,0\n",
            header + "0,0,0,10,0,0,extra\n",
            header + "0,0,0,-10,0,0\n",
            header + "0,0,0,10,0,0\n0,0,0,10,1,1\n",
            header + "0,0,0,10,0,0\n0,1,1,10,1,1\n",
            header + "2,2,0,10,0,0\n1,1,0,10,1,1\n",
            header + "0,0,0,10,0,0\n1,0,0,10,1,1\n",
            # A body that wasn't there before can't appear later
            header + "0,0,0,10,0,0\n1,1,0,10,0,0\n1,1,1,10,1,1\n",
            header_3d + "0,0,0,1,-0.1,0,0,0\n",
            header_3d + "0,0,0,1,0.1,0,0,inf\n",
        ]
        for contents in cases:
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.load(contents)


class ViewerTests(unittest.TestCase):
    """A flat (z = 0) particle moving along x: the viewer looks straight down z."""

    def setUp(self):
        pygame.init()
        self.frames = [
            Frame(index, index * 0.5, (Particle(0, 10, index * 0.1, 0),))
            for index in range(100)
        ]
        self.viewer = Viewer(self.frames, (1100, 750), speed=2)

    def tearDown(self):
        pygame.quit()

    def test_timestamp_playback_pause_step_restart_and_bounded_trails(self):
        self.viewer.update(0.6)
        self.assertEqual(self.viewer.index, 2)
        self.viewer.paused = True
        self.viewer.update(100)
        self.assertEqual(self.viewer.index, 2)
        self.viewer.step_forward()
        self.assertEqual(self.viewer.index, 3)
        self.assertEqual(self.viewer.play_time, 1.5)
        self.viewer.paused = False
        self.viewer.update(100)
        self.assertEqual(self.viewer.index, 99)
        self.assertEqual(self.viewer.trail_length(), 80)
        self.viewer.restart()
        self.assertEqual(self.viewer.index, 0)
        self.assertEqual(self.viewer.play_time, 0)
        self.assertEqual(self.viewer.trail_length(), 1)

    def test_flat_data_is_viewed_top_down(self):
        self.assertFalse(self.viewer.is_3d)
        self.assertEqual((self.viewer.yaw, self.viewer.pitch), (0.0, 0.0))

    def test_trails_render(self):
        self.viewer.update(10)
        surface = pygame.Surface(self.viewer.size)
        self.viewer.draw(surface, 60)
        # The particle moves along +x, so its trail lies just to its left.
        x, y = self.viewer.screen_position(self.frames[self.viewer.index].particles[0].x, 0)
        self.assertNotEqual(surface.get_at((x - 12, y))[:3], BACKGROUND)
        self.viewer.show_trails = False
        self.viewer.draw(surface, 60)
        self.assertEqual(surface.get_at((x - 12, y))[:3], BACKGROUND)

    def test_true_sizes_scale_with_zoom(self):
        frame = Frame(0, 0, (Particle(0, 1, 0, 0, radius=0.5),
                             Particle(1, 1, 10, 10, radius=0.5)))
        viewer = Viewer([frame], (1100, 750), 1)
        radius, marker = viewer.draw_radius(0, 0.5, 1)
        self.assertFalse(marker)
        self.assertEqual(radius, round(0.5 * viewer.scale))
        viewer.zoom(2, viewer.screen_position(0, 0))
        self.assertEqual(viewer.draw_radius(0, 0.5, 1)[0], round(0.5 * viewer.scale))
        surface = pygame.Surface(viewer.size)
        viewer.draw(surface, 60)
        center = viewer.screen_position(0, 0)
        edge = (center[0] + radius - 2, center[1])
        self.assertEqual(surface.get_at(edge)[:3], viewer.colors[0])
        viewer.true_sizes = False
        self.assertTrue(viewer.draw_radius(0, 0.5, 1)[1])

    def test_rendering_zoom_anchor_and_pan(self):
        surface = pygame.Surface(self.viewer.size)
        self.viewer.draw(surface, 60)
        position = self.viewer.screen_position(0, 0)
        self.assertEqual(surface.get_at(position)[:3], (235, 245, 255))
        self.viewer.zoom(2, position)
        self.assertFalse(self.viewer.auto_fit)
        self.assertEqual(self.viewer.screen_position(0, 0), position)
        self.viewer.pan((20, -10))
        self.assertEqual(self.viewer.screen_position(0, 0),
                         (position[0] + 20, position[1] - 10))

    def test_camera_follows_playback_until_manually_moved(self):
        self.viewer.update(1)
        self.assertEqual(self.viewer.center, (0.4, 0, 0))
        self.viewer.pan((20, 0))
        center = self.viewer.center
        self.viewer.update(1)
        self.assertEqual(self.viewer.center, center)
        self.viewer.restart()
        self.assertTrue(self.viewer.auto_fit)
        self.assertEqual(self.viewer.center, (0, 0, 0))

    def test_main_event_loop_renders_and_quits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            path.write_text("step,time,id,mass,radius,x,y,z\n0,0,0,10,0.1,0,0,0\n"
                            "0,0,1,10,0.1,1,1,1\n", encoding="utf-8")
            events = [
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE),
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT),
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r),
                pygame.event.Event(pygame.MOUSEMOTION, rel=(10, 5), buttons=(1, 0, 0)),
                pygame.event.Event(pygame.MOUSEMOTION, rel=(10, 5), buttons=(0, 0, 1)),
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v),
                pygame.event.Event(pygame.VIDEORESIZE, w=900, h=600),
                pygame.event.Event(pygame.QUIT),
            ]
            with patch("sys.argv", ["visualize.py", str(path)]), \
                    patch("pygame.event.get", return_value=events), \
                    patch("pygame.display.flip", wraps=pygame.display.flip) as flip:
                main()
                flip.assert_called_once()

    def test_solar_labels_and_colors_render(self):
        frame = Frame(0, 0, tuple(Particle(i, 1, i, 0) for i in range(9)))
        viewer = Viewer([frame], (1100, 750), 1, solar_system=True)
        self.assertEqual(len(viewer.labels), 9)
        self.assertNotEqual(viewer.color(0), viewer.color(3))
        surface = pygame.Surface(viewer.size)
        viewer.draw(surface, 60)
        self.assertEqual(surface.get_at(viewer.screen_position(0, 0))[:3], (235, 245, 255))

    def test_solar_labels_reject_wrong_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            path.write_text("step,time,id,mass,x,y\n0,0,0,10,0,0\n", encoding="utf-8")
            with patch("sys.argv", ["visualize.py", str(path), "--solar-system"]), \
                    self.assertRaises(SystemExit) as result:
                main()
            self.assertEqual(result.exception.code, 1)


class Viewer3DTests(unittest.TestCase):
    def setUp(self):
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def cube(self) -> Viewer:
        corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        frame = Frame(0, 0, tuple(Particle(i, 1, *c, radius=0.1) for i, c in enumerate(corners)))
        return Viewer([frame], (1100, 750), 1)

    def test_3d_data_starts_tilted_and_fits_on_screen(self):
        viewer = self.cube()
        self.assertTrue(viewer.is_3d)
        self.assertNotEqual(viewer.pitch, 0)
        screen = viewer.to_screen(viewer.current_positions())
        self.assertTrue((screen[:, 0] >= 40).all() and (screen[:, 0] <= 1060).all())
        self.assertTrue((screen[:, 1] >= 90).all() and (screen[:, 1] <= 750 - 30).all())

    def test_rotation_moves_points_and_reset_restores(self):
        viewer = self.cube()
        before = viewer.screen_position(1, 1, 1)
        viewer.rotate((60, 0))
        self.assertNotEqual(viewer.screen_position(1, 1, 1), before)
        self.assertTrue(viewer.auto_fit)
        viewer.reset_view()
        self.assertEqual(viewer.screen_position(1, 1, 1), before)

    def test_nearer_bodies_are_drawn_larger_and_on_top(self):
        # Two equal bodies on the line of sight, viewed from straight above (+z).
        frame = Frame(0, 0, (Particle(0, 1, 0, 0, z=-1, radius=0.2),
                             Particle(1, 1, 0, 0, z=1, radius=0.2),
                             Particle(2, 1, 1, 1, z=0, radius=0.2)))
        viewer = Viewer([frame], (1100, 750), 1)
        viewer.yaw, viewer.pitch = 0.0, 0.0
        viewer.fit()
        _, magnification, _ = viewer.project(viewer.current_positions())
        far = viewer.draw_radius(0, 0.2, 1, float(magnification[0]))[0]
        near = viewer.draw_radius(1, 0.2, 1, float(magnification[1]))[0]
        self.assertGreater(near, far)
        surface = pygame.Surface(viewer.size)
        viewer.draw(surface, 60)
        center = viewer.screen_position(0, 0, 1)
        self.assertEqual(surface.get_at((center[0] + near - 2, center[1]))[:3], viewer.colors[1])

    def test_merged_bodies_disappear_from_view(self):
        frames = [
            Frame(0, 0, (Particle(0, 1, 0, 0, z=0, radius=0.1),
                         Particle(1, 1, 1, 0, z=1, radius=0.1))),
            Frame(1, 1, (Particle(0, 2, 0.5, 0, z=0.5, radius=0.126),)),
        ]
        viewer = Viewer(frames, (1100, 750), 1)
        viewer.step_forward()
        self.assertEqual(len(viewer.current_positions()), 1)
        surface = pygame.Surface(viewer.size)
        viewer.draw(surface, 60)  # must not trip over the missing body or its trail

    def test_camera_can_follow_a_black_hole(self):
        # A black hole drifting along x, with a few stars around it.
        frames = [Frame(f, f, (Particle(0, 10, f * 3.0, 0, z=0.5, radius=0.1, type=BLACK_HOLE),)
                        + tuple(Particle(i, 1, f * 3.0 + i, 1, z=0.2 * i) for i in range(1, 6)))
                  for f in range(4)]
        viewer = Viewer(frames, (1100, 750), 1)
        self.assertTrue(viewer.has_black_hole)
        viewer.toggle_follow()
        self.assertTrue(viewer.follow_black_hole)
        self.assertEqual(viewer.center, (0.0, 0.0, 0.5))
        viewer.step_forward()
        self.assertEqual(viewer.center, (3.0, 0.0, 0.5))
        viewer.zoom(2, (300, 300))  # zooming by hand keeps following
        viewer.step_forward()
        self.assertEqual(viewer.center, (6.0, 0.0, 0.5))
        viewer.pan((10, 0))  # panning lets go
        self.assertFalse(viewer.follow_black_hole)


class GlowTests(unittest.TestCase):
    """Large simulations are drawn as a glowing density image."""

    def setUp(self):
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def galaxy_frame(self) -> Frame:
        rng = np.random.default_rng(0)
        stars = [Particle(i + 1, 1e-4, *rng.normal(0, 1, 3), type=STAR) for i in range(6000)]
        dark = [Particle(6001 + i, 1e-3, *rng.normal(0, 5, 3), type=DARK_MATTER)
                for i in range(500)]
        hole = Particle(0, 1, 0, 0, 0, radius=0.05, type=BLACK_HOLE)
        return Frame(0, 0, tuple([hole] + stars + dark))

    def test_big_simulations_glow_and_hide_dark_matter(self):
        viewer = Viewer([self.galaxy_frame()], (1100, 750), 1)
        self.assertTrue(viewer.glow)
        self.assertTrue(viewer.has_dark_matter)
        self.assertEqual(len(viewer.visible_columns()), 6001)  # stars + black hole
        viewer.show_dark_matter = True
        self.assertEqual(len(viewer.visible_columns()), 6501)
        viewer.show_dark_matter = False
        viewer.fit()
        surface = pygame.Surface(viewer.size)
        viewer.draw(surface, 60)
        hole = viewer.screen_position(0, 0, 0)
        self.assertEqual(surface.get_at(hole)[:3], (0, 0, 0))  # black hole core
        # The dense middle of the star cloud glows brightly around the black hole.
        glow = surface.get_at((hole[0] + 15, hole[1]))[:3]
        self.assertGreater(sum(glow), 3 * 120)
        viewer.glow = False
        viewer.draw(surface, 60)  # dot mode still works with typed bodies


ROOT = Path(__file__).resolve().parent
EXECUTABLE = next((path for path in (
    ROOT / "build" / "nbody_simulation.exe",
    ROOT / "build" / "Release" / "nbody_simulation.exe",
    ROOT / "build" / "nbody_simulation",
) if path.is_file()), None)


def radius_from_density(mass: float, density: float) -> float:
    return (3 * mass / (4 * math.pi * density)) ** (1 / 3)


@unittest.skipUnless(EXECUTABLE, "Build the C++ simulator to run integration tests")
class SimulatorTests(unittest.TestCase):
    def run_sim(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(EXECUTABLE), *arguments],
                              capture_output=True, text=True, check=True)

    def simulate_input(self, bodies: str, *arguments: str) -> list[Frame]:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bodies.csv"
            source.write_text(bodies, encoding="utf-8")
            output = Path(directory) / "out.csv"
            self.run_sim("--input", str(source), "--output", str(output), *arguments)
            return load_trajectory(output)

    def test_export_sampling_final_frame_and_unchanged_console(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            baseline = self.run_sim("--steps", "12", "--seed", "42")
            exported = self.run_sim("--steps", "12", "--seed", "42", "--sample-every", "5",
                                    "--output", str(path))
            self.assertEqual(exported.stdout, baseline.stdout)
            self.assertIn("Seed: 42", exported.stdout)
            default_path = Path(directory) / "explicit-default.csv"
            explicit = self.run_sim("--preset", "default", "--steps", "12", "--seed", "42",
                                    "--sample-every", "5", "--output", str(default_path))
            self.assertEqual(explicit.stdout, exported.stdout)
            self.assertEqual(default_path.read_bytes(), path.read_bytes())
            frames = load_trajectory(path)
            self.assertEqual([frame.step for frame in frames], [0, 5, 10, 12])
            self.assertEqual([frame.time for frame in frames], [0, 0.005, 0.01, 0.012])
            self.assertTrue(all(len(frame.particles) == 1000 for frame in frames))
            first = frames[0].particles
            # Masses vary, and every radius follows from the default density of 300.
            self.assertGreater(max(p.mass for p in first) / min(p.mass for p in first), 10)
            for p in first:
                self.assertAlmostEqual(p.radius, radius_from_density(p.mass, 300), places=12)
            self.assertGreater(max(abs(p.z) for p in first), 1)  # genuinely 3D
            self.assertNotEqual(frames[0].particles, frames[-1].particles)

    def test_barnes_hut_tracks_direct_gravity(self):
        with tempfile.TemporaryDirectory() as directory:
            results = {}
            for method in ("direct", "barnes-hut"):
                path = Path(directory) / f"{method}.csv"
                self.run_sim("--seed", "7", "--particles", "300", "--steps", "200",
                             "--sample-every", "200", "--gravity", method,
                             "--collisions", "none", "--output", str(path))
                results[method] = load_trajectory(path)[-1].particles
            drift = max(math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
                        for a, b in zip(results["direct"], results["barnes-hut"]))
            self.assertLess(drift, 0.01)

    def test_input_file_sizes_and_flat_setups(self):
        frames = self.simulate_input(
            "# a flat two-body setup with every way of giving a size\n"
            "mass,x,y,vx,vy,density\n"
            "1,0,0,0,0,10\n"
            "2,5,0,0,0.4,20\n",
            "--steps", "50", "--sample-every", "50",
        )
        first = frames[0].particles
        self.assertAlmostEqual(first[0].radius, radius_from_density(1, 10), places=12)
        self.assertAlmostEqual(first[1].radius, radius_from_density(2, 20), places=12)
        # Without z columns everything stays in the z = 0 plane.
        self.assertTrue(all(p.z == 0 for frame in frames for p in frame.particles))
        explicit = self.simulate_input("mass,x,y,z,vx,vy,vz,radius\n1,0,0,0,0,0,0,0.3\n",
                                       "--steps", "1")
        self.assertEqual(explicit[0].particles[0].radius, 0.3)
        default = self.simulate_input("mass,x,y,z,vx,vy,vz\n2,0,0,0,0,0,0\n",
                                      "--steps", "1", "--density", "5")
        self.assertAlmostEqual(default[0].particles[0].radius, radius_from_density(2, 5),
                               places=12)

    def test_inelastic_bounce_separates_and_sticks(self):
        # Head-on along z with e = 0: the bodies end up touching and moving together.
        frames = self.simulate_input(
            "mass,x,y,z,vx,vy,vz,radius\n"
            "1e-9,0,0,0,0,0,1,0.1\n"
            "3e-9,0,0,0.25,0,0,0,0.1\n",
            "--steps", "200", "--sample-every", "200", "--e", "0",
        )
        a, b = frames[-1].particles
        self.assertAlmostEqual(b.z - a.z, 0.2, places=6)
        # They touch at t = 0.05 (a at z = 0.05), then share momentum 1e-9 / 4e-9 = 0.25.
        self.assertAlmostEqual(a.z, 0.05 + 0.25 * (0.2 - 0.05), delta=0.002)

    def test_merging_conserves_mass_momentum_and_volume(self):
        frames = self.simulate_input(
            "mass,x,y,z,vx,vy,vz,radius\n"
            "1e-9,0,0,0,1,0,0,0.1\n"
            "3e-9,0.3,0,0,0,0,0,0.2\n"
            "1e-9,5,5,5,0,0,0,0.1\n",
            "--steps", "200", "--sample-every", "10", "--collisions", "merge",
        )
        self.assertEqual(len(frames[0].particles), 3)
        last = frames[-1].particles
        self.assertEqual([p.id for p in last], [1, 2])  # the heavier body keeps its ID
        merged = last[0]
        self.assertAlmostEqual(merged.mass, 4e-9, delta=1e-20)
        self.assertAlmostEqual(merged.radius, (0.1**3 + 0.2**3) ** (1 / 3), places=12)
        # Momentum 1e-9 * 1 shared by mass 4e-9 -> the merged body drifts at 0.25 along x.
        times = [(f.time, f.particles[0].x) for f in frames if len(f.particles) == 2]
        (t0, x0), (t1, x1) = times[0], times[-1]
        self.assertAlmostEqual((x1 - x0) / (t1 - t0), 0.25, places=6)

    def test_collisions_can_be_disabled(self):
        frames = self.simulate_input(
            "mass,x,y,z,vx,vy,vz,radius\n"
            "1e-9,0,0,0,1,0,0,0.1\n"
            "1e-9,0.3,0,0,0,0,0,0.1\n",
            "--steps", "1000", "--sample-every", "1000", "--collisions", "none",
        )
        a, b = frames[-1].particles
        self.assertAlmostEqual(a.x, 1.0, places=6)  # passed straight through
        self.assertAlmostEqual(b.x, 0.3, places=6)

    def test_black_holes_swallow_bodies_and_stars_are_collisionless(self):
        frames = self.simulate_input(
            "mass,x,y,z,vx,vy,vz,radius,type\n"
            "1,0,0,0,0,0,0,0.2,bh\n"            # black hole at rest
            "1e-6,0.5,0,0,-5,0,0,0,star\n"      # falls in
            "1e-9,10,0,0,0,0,0,0.5,star\n"      # two overlapping stars far away:
            "1e-9,10.3,0,0,0,0,0,0.5,star\n",   # they must not bounce or merge
            "--steps", "200", "--sample-every", "200", "--collisions", "sinks",
        )
        last = {p.id: p for p in frames[-1].particles}
        self.assertEqual(sorted(last), [0, 2, 3])
        hole = last[0]
        self.assertEqual(hole.type, BLACK_HOLE)
        self.assertAlmostEqual(hole.mass, 1 + 1e-6, places=12)
        self.assertAlmostEqual(hole.radius, 0.2, places=12)  # capture radius stays fixed
        self.assertAlmostEqual(last[3].x - last[2].x, 0.3, places=4)

    def test_black_holes_merge_into_the_heavier_one(self):
        frames = self.simulate_input(
            "mass,x,y,z,vx,vy,vz,radius,type\n"
            "1,0,0,0,0,0,0,0.1,bh\n"
            "2,0.25,0,0,0,0,0,0.2,bh\n",
            "--steps", "1", "--collisions", "sinks",
        )
        (merged,) = frames[-1].particles
        self.assertEqual(merged.id, 1)
        self.assertAlmostEqual(merged.mass, 3, places=12)
        self.assertAlmostEqual(merged.radius, (0.1**3 + 0.2**3) ** (1 / 3), places=12)

    def test_massless_test_particles_feel_but_do_not_exert_gravity(self):
        bodies = ("mass,x,y,z,vx,vy,vz,radius,type\n"
                  "1,0,0,0,0,0,0,0.01,bh\n"
                  "0,1,0,0,0,1,0,0,star\n")
        results = {}
        for method in ("direct", "barnes-hut"):
            frames = self.simulate_input(bodies, "--steps", "1000", "--sample-every", "1000",
                                         "--collisions", "none", "--gravity", method)
            hole, star = frames[-1].particles
            self.assertEqual((hole.x, hole.y, hole.z), (0, 0, 0))  # never pulled
            self.assertAlmostEqual(math.hypot(star.x, star.y), 1, places=3)  # still orbiting
            results[method] = (star.x, star.y)
        self.assertEqual(results["direct"], results["barnes-hut"])

    def test_binary_output_matches_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            arguments = ["--seed", "4", "--particles", "300", "--steps", "60",
                         "--sample-every", "20", "--density", "2", "--collisions", "merge"]
            csv_path, binary_path = Path(directory) / "a.csv", Path(directory) / "a.nbody"
            self.run_sim(*arguments, "--output", str(csv_path))
            self.run_sim(*arguments, "--output", str(binary_path))
            text, binary = open_trajectory(csv_path), open_trajectory(binary_path)
            self.assertEqual(list(text.times), list(binary.times))
            self.assertEqual(list(text.steps), list(binary.steps))
            last = len(text) - 1
            self.assertLess(text.alive(last).sum(), 300)  # some bodies merged away
            np.testing.assert_array_equal(text.alive(last), binary.alive(last))
            np.testing.assert_allclose(binary.positions(0, len(binary)),
                                       text.positions(0, len(text)), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(binary.radii(last), text.radii(last), rtol=1e-6)
            binary.close()  # release the memory-mapped file so it can be deleted

    def test_galaxy_generator_produces_runnable_setups(self):
        script = ROOT / "scenarios" / "galaxy_collision.py"
        with tempfile.TemporaryDirectory() as directory:
            for restricted in (False, True):
                setup = Path(directory) / f"galaxies{int(restricted)}.csv"
                subprocess.run([sys.executable, str(script), str(setup), "--stars", "300",
                                "--halo", "200", *(["--restricted"] if restricted else [])],
                               capture_output=True, text=True, check=True)
                output = Path(directory) / f"galaxies{int(restricted)}.nbody"
                self.run_sim("--input", str(setup), "--gravity", "barnes-hut",
                             "--collisions", "sinks", "--dt", "0.01", "--softening", "0.05",
                             "--steps", "20", "--sample-every", "10", "--output", str(output))
                trajectory = open_trajectory(output)
                types = list(trajectory.types)
                self.assertEqual(types.count(BLACK_HOLE), 2)
                self.assertEqual(types.count(STAR), 600)
                self.assertEqual(types.count(DARK_MATTER), 0 if restricted else 400)
                stars = trajectory.types == STAR
                masses = trajectory.masses(0)[stars]
                self.assertTrue((masses == 0).all() if restricted else (masses > 0).all())
                self.assertEqual(len(trajectory), 3)
                trajectory.close()

    def test_paczynski_wiita_orbits(self):
        # Black hole of mass 1 with c = sqrt(2), so r_s = 2GM/c^2 = 1; capture radius 2 r_s.
        light = ["--light-speed", str(math.sqrt(2)), "--collisions", "sinks", "--softening", "0"]

        def orbit(radius: float, speed_factor: float, steps: int, dt: float) -> list[Frame]:
            speed = math.sqrt(radius) / (radius - 1) * speed_factor  # PW circular speed
            return self.simulate_input(
                "mass,x,y,z,vx,vy,vz,radius,type\n1,0,0,0,0,0,0,2,bh\n"
                f"0,{radius},0,0,0,{speed},0,0,star\n",
                *light, "--dt", str(dt), "--steps", str(steps), "--sample-every", "100")

        # A circular orbit at 10 r_s stays circular for a whole period.
        frames = orbit(10, 1.0, int(2 * math.pi * 10 / (math.sqrt(10) / 9) / 0.01), 0.01)
        radii = [math.hypot(f.particles[1].x, f.particles[1].y) for f in frames]
        self.assertLess(max(abs(r - 10) for r in radii), 0.01)
        # Circular orbits are unstable inside 3 r_s: nudged slightly, an orbit at 2.7 r_s
        # plunges into the black hole while one at 3.6 r_s carries on.
        self.assertEqual(len(orbit(2.7, 0.998, 100000, 0.002)[-1].particles), 1)
        self.assertEqual(len(orbit(3.6, 0.998, 100000, 0.002)[-1].particles), 2)

    def test_tidal_disruption_generator_produces_runnable_setup(self):
        script = ROOT / "scenarios" / "tidal_disruption.py"
        with tempfile.TemporaryDirectory() as directory:
            setup = Path(directory) / "tde.csv"
            printed = subprocess.run([sys.executable, str(script), str(setup),
                                      "--particles", "500"],
                                     capture_output=True, text=True, check=True).stdout
            light_speed = printed.split("--light-speed ")[1].split()[0]
            output = Path(directory) / "tde.nbody"
            self.run_sim("--input", str(setup), "--gravity", "barnes-hut", "--collisions",
                         "sinks", "--light-speed", light_speed, "--dt", "0.005",
                         "--steps", "100", "--sample-every", "50", "--output", str(output))
            trajectory = open_trajectory(output)
            self.assertEqual(list(trajectory.types).count(BLACK_HOLE), 1)
            self.assertEqual(list(trajectory.types).count(STAR), 500)
            masses = trajectory.masses(0)
            self.assertAlmostEqual(float(masses[trajectory.types == STAR].sum()), 1, places=5)
            # The capture radius is the marginally bound orbit, 2 r_s = 4 G M / c^2.
            hole = trajectory.types == BLACK_HOLE
            expected = 4 * float(masses[hole][0]) / float(light_speed) ** 2
            self.assertAlmostEqual(float(trajectory.radii(0)[hole][0]), expected, places=4)
            # The star starts 3 tidal radii (30) away and is still in one piece.
            stars = trajectory.positions(0, 1)[0][trajectory.types == STAR]
            self.assertAlmostEqual(float(np.linalg.norm(stars.mean(axis=0))), 30, places=3)
            self.assertLess(float(np.linalg.norm(stars - stars.mean(axis=0), axis=1).max()), 1.01)
            trajectory.close()

    def test_parallel_contact_detection_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"run{k}.csv" for k in range(2)]
            for path in paths:
                self.run_sim("--seed", "3", "--particles", "3000", "--steps", "300",
                             "--sample-every", "300", "--density", "20",
                             "--collisions", "merge", "--output", str(path))
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
            frames = load_trajectory(paths[0])
            self.assertLess(len(frames[-1].particles), 3000)  # some bodies merged
            self.assertAlmostEqual(sum(p.mass for p in frames[-1].particles),
                                   sum(p.mass for p in frames[0].particles), places=9)

    def test_invalid_arguments_and_unwritable_output_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            def input_file(contents: str) -> str:
                path = Path(directory) / f"in{abs(hash(contents))}.csv"
                path.write_text(contents, encoding="utf-8")
                return str(path)

            for arguments in (
                ["--steps", "0"], ["--sample-every", "3bad"], ["--output"], ["--unknown"],
                ["--output", str(ROOT / "build")], ["--preset", "invalid"], ["--preset"],
                ["--seed", "-1"], ["--seed", "x"], ["--particles", "0"],
                ["--gravity", "fmm"], ["--theta", "0"], ["--theta", "3"], ["--e", "1.5"],
                ["--density", "0"], ["--collisions", "explode"],
                ["--input", str(Path(directory) / "missing.csv")],
                ["--input", input_file("mass,x,y,vx,vy\n1,0,0,0,0\n"), "--preset", "default"],
                ["--input", input_file("mass,x,vx,vy\n1,0,0,0\n")],
                ["--input", input_file("mass,x,y,vx,vy,colour\n1,0,0,0,0,3\n")],
                ["--input", input_file("mass,x,y,vx,vy,radius,density\n1,0,0,0,0,1,1\n")],
                ["--input", input_file("mass,x,y,vx,vy\n-1,0,0,0,0\n")],
                ["--input", input_file("mass,x,y,vx,vy\n1,0,0,0\n")],
                ["--input", input_file("mass,x,y,vx,vy\n1,0,abc,0,0\n")],
                ["--input", input_file("mass,x,y,vx,vy\n")],
                ["--dt", "0"], ["--softening", "-1"], ["--light-speed", "0"],
                ["--input", input_file("mass,x,y,vx,vy,type\n1,0,0,0,0,planet\n")],
                ["--input", input_file("mass,x,y,vx,vy\n0,0,0,0,0\n"), "--collisions", "bounce"],
            ):
                with self.subTest(arguments=arguments):
                    result = subprocess.run(
                        [str(EXECUTABLE), *arguments, "--steps", "1"],
                        capture_output=True, text=True
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Error:", result.stderr)

    def test_solar_system_has_approximate_orbits_and_center_of_mass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "solar.csv"
            self.run_sim("--preset", "solar-system", "--steps", "6283",
                         "--sample-every", "100", "--output", str(path))
            frames = load_trajectory(path)
            self.assertTrue(all(len(frame.particles) == 9 for frame in frames))
            initial = frames[0].particles
            self.assertEqual([p.id for p in initial], list(range(9)))
            self.assertEqual(initial[0].mass, 1)
            self.assertAlmostEqual(initial[3].mass, 3.003e-6)
            self.assertAlmostEqual(sum(p.mass * p.x for p in initial), 0, places=14)
            self.assertAlmostEqual(sum(p.mass * p.y for p in initial), 0, places=14)
            final = frames[-1].particles
            self.assertAlmostEqual(sum(p.mass * p.x for p in final), 0, places=12)
            self.assertAlmostEqual(sum(p.mass * p.y for p in final), 0, places=12)
            self.assertTrue(all(p.z == 0 for frame in frames for p in frame.particles))
            for frame in frames:
                sun = frame.particles[0]
                for planet_id, expected_radius in ((1, 0.387), (3, 1.0), (5, 5.203)):
                    planet = frame.particles[planet_id]
                    radius = math.hypot(planet.x - sun.x, planet.y - sun.y)
                    self.assertLess(abs(radius - expected_radius), 0.02 * expected_radius)
            sun, earth = frames[-1].particles[0], frames[-1].particles[3]
            start_sun, start_earth = initial[0], initial[3]
            self.assertLess(math.hypot(
                (earth.x - sun.x) - (start_earth.x - start_sun.x),
                (earth.y - sun.y) - (start_earth.y - start_sun.y)
            ), 0.08)


if __name__ == "__main__":
    unittest.main()
