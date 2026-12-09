"""Replay trajectories produced by the C++ N-body simulator (.csv or binary .nbody)."""

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame

SOLAR_NAMES = ("Sun", "Mercury", "Venus", "Earth", "Mars",
               "Jupiter", "Saturn", "Uranus", "Neptune")
SOLAR_COLORS = (
    (255, 215, 90), (190, 185, 175), (235, 190, 120), (90, 165, 255),
    (235, 110, 75), (220, 180, 145), (230, 210, 155), (130, 225, 225),
    (95, 135, 255),
)
BACKGROUND = (8, 12, 24)
TRAIL_LENGTH = 80
MAX_TRAIL_POINTS = 40
# Above this many bodies the viewer starts in glow mode (density image instead of dots).
GLOW_THRESHOLD = 5000
GLOW_DOWNSAMPLE = 2

# Body types (match the simulator)
STAR, BLACK_HOLE, DARK_MATTER, REMOVED = 0, 1, 2, -1
TYPE_NAMES = {"star": STAR, "bh": BLACK_HOLE, "dark": DARK_MATTER}

HEADER = ["step", "time", "id", "mass", "radius", "x", "y", "z", "type"]
# Older formats are still accepted (type = star, z = 0 and radius = 0 when missing).
HEADER_3D = ["step", "time", "id", "mass", "radius", "x", "y", "z"]
HEADER_2D = ["step", "time", "id", "mass", "radius", "x", "y"]
LEGACY_HEADER = ["step", "time", "id", "mass", "x", "y"]

# Default camera angle for 3D data: tilted ~57 degrees from looking straight down z.
DEFAULT_YAW, DEFAULT_PITCH = 0.5, -1.0
AXIS_COLORS = ((235, 110, 110), (110, 220, 130), (110, 160, 255))

# Binary .nbody format (see BinaryTrajectoryWriter in nbody_simulation.cpp)
BINARY_MAGIC = b"NBODYBIN"
BINARY_HEADER_BYTES = 32
BODY_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("mass", "<f4"),
                       ("radius", "<f4"), ("type", "i1"), ("padding", "V3")])


@dataclass(frozen=True)
class Particle:
    id: int
    mass: float
    x: float
    y: float
    z: float = 0.0
    radius: float = 0.0
    type: int = STAR


@dataclass(frozen=True)
class Frame:
    step: int
    time: float
    particles: tuple[Particle, ...]


def load_trajectory(path: Path) -> list[Frame]:
    """Load a trajectory CSV. Bodies may disappear between frames (merged into another
    body) and their mass/radius may change, but no new IDs may appear."""
    frames: list[Frame] = []
    particles: dict[int, Particle] = {}
    step = -1
    time = 0.0
    previous_ids: set[int] | None = None

    def finish_frame() -> None:
        nonlocal previous_ids
        ids = set(particles)
        if previous_ids is not None and not ids <= previous_ids:
            new = sorted(ids - previous_ids)
            raise ValueError(f"Step {step}: particle IDs {new[:5]} appeared after the first frame")
        previous_ids = ids
        frames.append(Frame(step, time, tuple(particles[key] for key in sorted(particles))))

    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames not in (HEADER, HEADER_3D, HEADER_2D, LEGACY_HEADER):
            raise ValueError(f"Expected CSV header: {','.join(HEADER)}")
        has_radius = "radius" in reader.fieldnames
        has_z = "z" in reader.fieldnames
        has_type = "type" in reader.fieldnames
        for line, row in enumerate(reader, start=2):
            try:
                row_step = int(row["step"])
                row_time = float(row["time"])
                particle = Particle(
                    int(row["id"]), float(row["mass"]), float(row["x"]), float(row["y"]),
                    z=float(row["z"]) if has_z else 0.0,
                    radius=float(row["radius"]) if has_radius else 0.0,
                    type=int(row["type"]) if has_type else STAR,
                )
                if None in row or not all(
                    math.isfinite(value) for value in (row_time, particle.mass, particle.x,
                                                       particle.y, particle.z, particle.radius)
                ):
                    raise ValueError("extra columns or non-finite values")
                if (row_step < 0 or row_time < 0 or particle.id < 0 or particle.mass < 0
                        or particle.radius < 0):
                    raise ValueError("negative step/time/ID/mass/radius")
                if particle.type not in (STAR, BLACK_HOLE, DARK_MATTER):
                    raise ValueError(f"unknown body type {particle.type}")
            except (ValueError, TypeError) as error:
                raise ValueError(f"Line {line}: invalid trajectory row ({error})") from error
            if row_step != step:
                if particles:
                    finish_frame()
                    if row_step <= step or row_time <= time:
                        raise ValueError(f"Line {line}: frames must increase in step and time")
                particles = {}
                step, time = row_step, row_time
            elif row_time != time:
                raise ValueError(f"Line {line}: inconsistent time within step {step}")
            if particle.id in particles:
                raise ValueError(f"Line {line}: duplicate particle ID {particle.id}")
            particles[particle.id] = particle
    if not particles:
        raise ValueError("Trajectory contains no particles")
    finish_frame()
    return frames


class Trajectory:
    """Frame-indexed body data, as arrays. Column k is the body with ID `ids[k]`;
    bodies that no longer exist have NaN positions."""

    def __init__(self, steps, times, ids, types, position_source, radius_source,
                 mass_source, type_source):
        self.steps = np.asarray(steps)
        self.times = np.asarray(times, dtype=float)
        self.ids = list(ids)
        self.types = np.asarray(types, dtype=int)  # type of each body in the first frame
        self._positions = position_source  # callable(start, stop) -> (L, N, 3)
        self._radii = radius_source        # callable(frame) -> (N,)
        self._masses = mass_source
        self._types = type_source          # callable(frame) -> (N,), REMOVED when gone
        self._cached_frame = -1
        self._cached = None

    def __len__(self) -> int:
        return len(self.times)

    def close(self) -> None:
        """Release the file behind a binary trajectory (Windows keeps memory-mapped files
        locked until every reference to them is gone)."""
        self._positions = self._radii = self._masses = self._types = None
        self._cached = None
        self._cached_frame = -1

    def positions(self, start: int, stop: int) -> np.ndarray:
        if stop == start + 1:
            # The current frame is read several times per draw; keep the last one.
            if self._cached_frame != start:
                self._cached = self._positions(start, stop)
                self._cached_frame = start
            return self._cached
        return self._positions(start, stop)

    def radii(self, frame: int) -> np.ndarray:
        return self._radii(frame)

    def masses(self, frame: int) -> np.ndarray:
        return self._masses(frame)

    def alive(self, frame: int) -> np.ndarray:
        return self._types(frame) != REMOVED

    @classmethod
    def from_frames(cls, frames: list[Frame]) -> "Trajectory":
        ids = [p.id for p in frames[0].particles]
        column = {particle_id: k for k, particle_id in enumerate(ids)}
        positions = np.full((len(frames), len(ids), 3), np.nan)
        radii = np.zeros((len(frames), len(ids)))
        masses = np.zeros((len(frames), len(ids)))
        types = np.full((len(frames), len(ids)), REMOVED)
        for f, frame in enumerate(frames):
            for p in frame.particles:
                k = column[p.id]
                positions[f, k] = (p.x, p.y, p.z)
                radii[f, k] = p.radius
                masses[f, k] = p.mass
                types[f, k] = p.type
        return cls([f.step for f in frames], [f.time for f in frames], ids, types[0],
                   lambda a, b: positions[a:b], lambda f: radii[f], lambda f: masses[f],
                   lambda f: types[f])

    @classmethod
    def from_binary(cls, path: Path) -> "Trajectory":
        with path.open("rb") as source:
            header = source.read(BINARY_HEADER_BYTES)
        if len(header) < BINARY_HEADER_BYTES or header[:8] != BINARY_MAGIC:
            raise ValueError(f"{path} is not a .nbody trajectory")
        version, count, record_bytes, frame_header_bytes = np.frombuffer(header[8:24], "<u4")
        if version != 1 or record_bytes != BODY_DTYPE.itemsize or frame_header_bytes != 16:
            raise ValueError(f"Unsupported .nbody version or layout in {path}")
        frame_dtype = np.dtype([("step", "<i8"), ("time", "<f8"),
                                ("bodies", BODY_DTYPE, (int(count),))])
        frame_count = (path.stat().st_size - BINARY_HEADER_BYTES) // frame_dtype.itemsize
        if count == 0 or frame_count == 0:
            raise ValueError(f"{path} contains no frames")
        # Memory-mapped: frames are read from disk only when they are drawn. A partly
        # written last frame (simulation still running) is ignored.
        data = np.memmap(path, dtype=frame_dtype, mode="r", offset=BINARY_HEADER_BYTES,
                         shape=(int(frame_count),))
        bodies = data["bodies"]

        def positions(start: int, stop: int) -> np.ndarray:
            chunk = bodies[start:stop]
            return np.stack([chunk["x"], chunk["y"], chunk["z"]], axis=-1).astype(float)

        return cls(np.array(data["step"]), np.array(data["time"]), range(int(count)),
                   np.array(bodies[0]["type"], dtype=int), positions,
                   lambda f: bodies[f]["radius"].astype(float),
                   lambda f: bodies[f]["mass"].astype(float),
                   lambda f: np.asarray(bodies[f]["type"], dtype=int))


def open_trajectory(path: Path) -> Trajectory:
    if path.suffix == ".nbody":
        return Trajectory.from_binary(path)
    return Trajectory.from_frames(load_trajectory(path))


def particle_colors(ids) -> np.ndarray:
    """A distinct, stable pastel color per ID (golden-angle hue steps)."""
    hue = (np.asarray(ids, dtype=float) * 137.508) % 360 / 60
    saturation, value = 0.55, 1.0
    chroma = value * saturation
    x = chroma * (1 - np.abs(hue % 2 - 1))
    zero = np.zeros_like(hue)
    sector = hue.astype(int) % 6
    rgb = np.select(
        [sector[:, None] == s for s in range(6)],
        [np.stack(c, axis=1) for c in ((chroma + zero, x, zero), (x, chroma + zero, zero),
                                       (zero, chroma + zero, x), (zero, x, chroma + zero),
                                       (x, zero, chroma + zero), (chroma + zero, zero, x))],
    ) + (value - chroma)
    return np.rint(rgb * 255).astype(int)


def gradient(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """256-entry color lookup table interpolated between (position, color) stops."""
    positions = [p for p, _ in stops]
    return np.stack([np.interp(np.linspace(0, 1, 256), positions, [c[i] for _, c in stops])
                     for i in range(3)], axis=1)


# Stars glow from deep blue through violet and orange to white; dark matter is a faint blue.
STAR_GLOW = gradient([(0.0, BACKGROUND), (0.2, (35, 30, 95)), (0.45, (140, 70, 175)),
                      (0.7, (255, 150, 90)), (0.88, (255, 225, 170)), (1.0, (255, 255, 250))])
DARK_GLOW = gradient([(0.0, (0, 0, 0)), (0.5, (15, 35, 70)), (1.0, (40, 90, 160))])
STAR_GLOW_BYTES = np.rint(STAR_GLOW).astype(np.uint8)
DARK_GLOW_BYTES = np.rint(DARK_GLOW).astype(np.uint8)


class Viewer:
    """Plays back frames through an orbiting perspective camera.

    The camera looks at `center` from `camera_distance` away. `yaw` spins the view around
    the world z axis and `pitch` tilts it; yaw = pitch = 0 looks straight down z, so flat
    (2D) simulations look exactly like a plain top-down plot. `scale` is pixels per world
    unit for points at the depth of `center`; nearer points are drawn larger.

    Small simulations are drawn as individual dots with trails. Large ones (galaxies) are
    drawn in glow mode: bodies are counted per pixel and the counts are colored on a log
    scale, which looks like a long-exposure photo and stays fast with 100k+ bodies.
    """

    def __init__(self, trajectory: "Trajectory | list[Frame]", size: tuple[int, int],
                 speed: float, solar_system: bool = False):
        if not isinstance(trajectory, Trajectory):
            trajectory = Trajectory.from_frames(trajectory)
        self.trajectory = trajectory
        self.size = size
        self.speed = speed
        self.index = 0
        self.play_time = float(trajectory.times[0])
        self.paused = False
        self.show_trails = True
        self.auto_fit = True
        self.center = (0.0, 0.0, 0.0)
        self.scale = 1.0
        self.camera_distance = 1.0
        self.title = "N-BODY / TRAJECTORY VIEWER"
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 20)
        self.solar_system = solar_system
        # Real planet radii are far too small to see, so the solar system starts with markers.
        self.true_sizes = not solar_system
        self.labels = [
            self.small_font.render(name, True, color)
            for name, color in zip(SOLAR_NAMES, SOLAR_COLORS)
        ] if solar_system else []

        self.ids = trajectory.ids
        self.glow = len(self.ids) > GLOW_THRESHOLD
        self.has_dark_matter = bool((trajectory.types == DARK_MATTER).any())
        self.show_dark_matter = False
        self.glow_surface: pygame.Surface | None = None
        self.follow_black_hole = False
        self.has_black_hole = bool((trajectory.types == BLACK_HOLE).any())

        z = trajectory.positions(0, 1)[0, :, 2]
        self.is_3d = bool(np.nanmax(z) - np.nanmin(z) > 0)
        self.yaw, self.pitch = (DEFAULT_YAW, DEFAULT_PITCH) if self.is_3d else (0.0, 0.0)

        if solar_system:
            self.colors = [SOLAR_COLORS[i] for i in self.ids]
        else:
            self.colors = [tuple(c) for c in particle_colors(self.ids).tolist()]
        self.trail_colors = [tuple(c // 3 for c in color) for color in self.colors]
        self.fit()

    # -- camera --------------------------------------------------------------------

    def rotation(self) -> np.ndarray:
        """World -> camera rotation. Rows are the screen-right, screen-up and
        towards-viewer directions in world coordinates."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        spin = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        tilt = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        return tilt @ spin

    def camera_space(self, points: np.ndarray) -> np.ndarray:
        return (points - np.asarray(self.center)) @ self.rotation().T

    def perspective(self, depth: np.ndarray) -> np.ndarray:
        """Magnification of points `depth` units in front of the center plane. Points at or
        behind the camera are clamped instead of flipping."""
        distance = self.camera_distance
        return distance / np.maximum(distance - depth, 0.01 * distance)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Screen positions (float, (..., 2)), magnification and depth of (..., 3) points."""
        camera = self.camera_space(points)
        magnification = self.perspective(camera[..., 2])
        width, height = self.size
        screen = np.empty(camera.shape[:-1] + (2,))
        screen[..., 0] = width / 2 + camera[..., 0] * self.scale * magnification
        screen[..., 1] = (height + 90) / 2 - camera[..., 1] * self.scale * magnification
        return screen, magnification, camera[..., 2]

    def to_screen(self, points: np.ndarray) -> np.ndarray:
        screen, _, _ = self.project(points)
        # Bound off-screen coordinates before handing them to SDL's integer drawing API.
        return np.rint(np.clip(screen, -1_000_000, 1_000_000)).astype(np.int64)

    def screen_position(self, x: float, y: float, z: float = 0.0) -> tuple[int, int]:
        sx, sy = self.to_screen(np.array([x, y, z], dtype=float)).tolist()
        return sx, sy

    def visible_columns(self) -> np.ndarray:
        """Bodies to draw this frame: alive, and not dark matter unless it is shown."""
        visible = self.trajectory.alive(self.index)
        if self.has_dark_matter and not self.show_dark_matter:
            visible &= self.trajectory.types != DARK_MATTER
        return np.flatnonzero(visible)

    def current_positions(self) -> np.ndarray:
        frame = self.trajectory.positions(self.index, self.index + 1)[0]
        return frame[self.visible_columns()]

    def black_hole_position(self) -> np.ndarray | None:
        """Position of the heaviest black hole still alive in this frame, if any."""
        holes = np.flatnonzero((self.trajectory.types == BLACK_HOLE)
                               & self.trajectory.alive(self.index))
        if holes.size == 0:
            return None
        heaviest = holes[np.argmax(self.trajectory.masses(self.index)[holes])]
        return self.trajectory.positions(self.index, self.index + 1)[0, heaviest]

    def fit(self) -> None:
        points = self.current_positions()
        if len(points) == 0:
            return
        hole = self.black_hole_position() if self.follow_black_hole else None
        if hole is not None:
            # Center on the black hole and frame the nearest half of the bodies: in a tidal
            # disruption that is the bound debris, while the escaping half flies off.
            self.center = tuple(hole.tolist())
            camera = self.camera_space(points)
            self.camera_distance = 4 * max(float(np.percentile(np.abs(camera), 50)) * 2, 0.1)
            magnification = self.perspective(camera[..., 2])
            reach = np.abs(camera[:, :2] * magnification[:, None])
            reach_x, reach_y = (np.percentile(reach, 50, axis=0) * 1.6).tolist()
            width, height = self.size
            self.scale = min((width - 80) / 2 / max(reach_x, 0.05),
                             (height - 180) / 2 / max(reach_y, 0.05))
            self.scale = max(1e-9, min(1e9, self.scale))
            return
        if len(points) > 2000:
            # Big simulations fling a few bodies far away; frame the bulk of them instead.
            low, high = np.percentile(points, [1, 99], axis=0)
        else:
            low, high = points.min(axis=0), points.max(axis=0)
        self.center = tuple(((low + high) / 2).tolist())
        self.camera_distance = 4 * max(float((high - low).max()), 0.1)
        camera = self.camera_space(points)
        magnification = self.perspective(camera[..., 2])
        reach = np.abs(camera[:, :2] * magnification[:, None])
        if len(points) > 2000:
            reach_x, reach_y = np.percentile(reach, 99, axis=0).tolist()
        else:
            reach_x, reach_y = reach.max(axis=0).tolist()
        width, height = self.size
        self.scale = min((width - 80) / 2 / max(reach_x, 0.05),
                         (height - 180) / 2 / max(reach_y, 0.05))
        self.scale = max(1e-9, min(1e9, self.scale))

    def move_center(self, right: float, up: float) -> None:
        """Move the look-at point by world distances along the screen axes."""
        rotation = self.rotation()
        self.center = tuple((np.asarray(self.center) + right * rotation[0]
                             + up * rotation[1]).tolist())

    def zoom(self, factor: float, position: tuple[int, int]) -> None:
        """Zoom so the point under the cursor (at the center's depth) stays put."""
        self.auto_fit = False
        old_scale = self.scale
        self.scale = max(1e-9, min(1e9, self.scale * factor))
        dx = position[0] - self.size[0] / 2
        dy = position[1] - (self.size[1] + 90) / 2
        self.move_center(dx / old_scale - dx / self.scale, -dy / old_scale + dy / self.scale)

    def pan(self, relative: tuple[int, int]) -> None:
        self.auto_fit = False
        self.follow_black_hole = False
        self.move_center(-relative[0] / self.scale, relative[1] / self.scale)

    def toggle_follow(self) -> None:
        self.follow_black_hole = not self.follow_black_hole
        self.auto_fit = True
        self.fit()

    def frame_changed(self) -> None:
        """Re-aim the camera after playback moves to another frame."""
        if self.auto_fit:
            self.fit()
        elif self.follow_black_hole:
            # Zoomed in by hand: keep the zoom, just stay centered on the black hole.
            hole = self.black_hole_position()
            if hole is not None:
                self.center = tuple(hole.tolist())

    def rotate(self, relative: tuple[int, int]) -> None:
        self.yaw = (self.yaw + relative[0] * 0.008) % (2 * math.pi)
        self.pitch = max(-math.pi, min(0.0, self.pitch + relative[1] * 0.008))
        if self.auto_fit:
            self.fit()

    def reset_view(self) -> None:
        self.yaw, self.pitch = (DEFAULT_YAW, DEFAULT_PITCH) if self.is_3d else (0.0, 0.0)
        self.auto_fit = True
        self.fit()

    # -- playback ------------------------------------------------------------------

    def trail_length(self) -> int:
        """Frames in the trail. Playback only moves forward or restarts, so a trail is
        always the most recent TRAIL_LENGTH frames up to the current one."""
        return min(self.index + 1, TRAIL_LENGTH)

    def restart(self) -> None:
        self.index = 0
        self.play_time = float(self.trajectory.times[0])
        self.auto_fit = True
        self.fit()

    def step_forward(self) -> None:
        if self.index < len(self.trajectory) - 1:
            self.index += 1
        self.play_time = float(self.trajectory.times[self.index])
        self.frame_changed()

    def update(self, elapsed: float) -> None:
        if self.paused:
            return
        times = self.trajectory.times
        previous_index = self.index
        self.play_time = min(float(times[-1]), self.play_time + elapsed * self.speed)
        while self.index + 1 < len(times) and times[self.index + 1] <= self.play_time:
            self.index += 1
        if self.index != previous_index:
            self.frame_changed()

    # -- drawing -------------------------------------------------------------------

    def trail_stride(self, world: np.ndarray) -> int:
        """Skip trail points that are closer than ~3 px apart on screen, and draw at most
        MAX_TRAIL_POINTS per trail. Converting points for pygame dominates the frame time,
        and a few short segments look the same as one longer straight segment."""
        recent = world[-min(len(world), 8):]
        step_px = float(np.abs(np.diff(recent, axis=0)).sum(axis=2).mean()) * self.scale
        by_spacing = round(3.0 / max(step_px, 1e-9))
        by_count = math.ceil(len(world) / MAX_TRAIL_POINTS)
        return max(1, min(8, max(by_spacing, by_count)))

    def draw_radius(self, k: int, radius: float, mass: float,
                    magnification: float = 1.0) -> tuple[int, bool]:
        """Pixel radius for the body in column k, and whether it is a fixed-size marker."""
        if self.true_sizes and radius > 0:
            # Physical size on screen, kept at least 1 px so tiny bodies stay visible.
            return max(1, min(100_000, round(radius * self.scale * magnification))), False
        if self.solar_system:
            return (7 if self.ids[k] == 0 else 4), True
        return max(2, min(8, round(math.sqrt(mass)))), True

    def color(self, particle_id: int) -> tuple[int, int, int]:
        if self.solar_system:
            return SOLAR_COLORS[particle_id]
        return tuple(particle_colors([particle_id])[0].tolist())

    def draw_black_hole(self, surface: pygame.Surface, position: tuple[int, int],
                        radius: float, magnification: float) -> None:
        """A black disk (at least 5 px) ringed by a hot glow."""
        size = max(5, min(100_000, round(radius * self.scale * magnification)))
        pygame.draw.circle(surface, (255, 170, 80), position, size + 4, 2)
        pygame.draw.circle(surface, (255, 235, 200), position, size + 1, 1)
        pygame.draw.circle(surface, (0, 0, 0), position, size)

    def draw_glow(self, surface: pygame.Surface, clip: pygame.Rect,
                  columns: np.ndarray, screen: np.ndarray) -> None:
        """Count bodies per pixel and color the counts on a log scale."""
        # The density image is built at 1/GLOW_DOWNSAMPLE resolution and smoothly scaled
        # up: 4x fewer pixels to process, and the upscaling adds a soft glow.
        width, height = clip.width // GLOW_DOWNSAMPLE, clip.height // GLOW_DOWNSAMPLE
        x = ((screen[:, 0] - clip.left) / GLOW_DOWNSAMPLE).astype(np.int64)
        y = ((screen[:, 1] - clip.top) / GLOW_DOWNSAMPLE).astype(np.int64)
        inside = ((screen[:, 0] >= clip.left) & (screen[:, 1] >= clip.top)
                  & (x < width) & (y < height))
        types = self.trajectory.types[columns]
        image = None
        for kind, palette in ((STAR, STAR_GLOW_BYTES), (DARK_MATTER, DARK_GLOW_BYTES)):
            chosen = inside & (types == kind)
            if not chosen.any():
                continue
            counts = np.bincount(x[chosen] * height + y[chosen], minlength=width * height)
            counts = counts.reshape(width, height).astype(np.float32)
            # A small blur makes single bodies a soft dot instead of a hard pixel.
            level = counts.copy()
            level[1:] += 0.35 * counts[:-1]
            level[:-1] += 0.35 * counts[1:]
            level[:, 1:] += 0.35 * counts[:, :-1]
            level[:, :-1] += 0.35 * counts[:, 1:]
            # Brightest 0.5% of lit pixels saturate; estimated from a sample for speed.
            lit = level[level > 0]
            peak = max(float(np.percentile(lit[::max(1, lit.size // 20000)], 99.5)), 2.0)
            np.log1p(level, out=level)
            level *= 255 / math.log1p(peak)
            np.minimum(level, 255, out=level)
            colored = palette[level.astype(np.uint8)]
            if image is None:
                image = colored
            else:
                image = np.minimum(image.astype(np.uint16) + colored, 255).astype(np.uint8)
        if image is None:
            image = np.broadcast_to(np.array(BACKGROUND, np.uint8), (width, height, 3))
        if self.glow_surface is None or self.glow_surface.get_size() != (width, height):
            self.glow_surface = pygame.Surface((width, height))
        pygame.surfarray.blit_array(self.glow_surface, image)
        surface.blit(pygame.transform.smoothscale(self.glow_surface, clip.size), clip.topleft)

    def draw_axes(self, surface: pygame.Surface) -> None:
        """Small x/y/z orientation indicator in the bottom-left corner."""
        origin = (46, self.size[1] - 82)
        rotation = self.rotation()
        for axis, (name, color) in enumerate(zip("xyz", AXIS_COLORS)):
            right, up = rotation[0, axis], rotation[1, axis]
            end = (origin[0] + 26 * right, origin[1] - 26 * up)
            pygame.draw.line(surface, color, origin, end, 2)
            label = self.small_font.render(name, True, color)
            surface.blit(label, (end[0] + 6 * right - 4, end[1] - 6 * up - 7))

    def draw(self, surface: pygame.Surface, fps: float | None) -> None:
        """Draw the current frame. fps=None draws for a video: no FPS or key hints."""
        surface.fill(BACKGROUND)
        width, height = self.size
        clip = pygame.Rect(0, 90, width, height - 120)
        surface.set_clip(clip)
        trajectory = self.trajectory
        columns = self.visible_columns()
        frame = trajectory.positions(self.index, self.index + 1)[0, columns]
        screen, magnification, depth = self.project(frame)
        radii = trajectory.radii(self.index)[columns]
        holes = trajectory.types[columns] == BLACK_HOLE

        if self.glow:
            self.draw_glow(surface, clip, columns, screen)
        else:
            if self.show_trails and self.trail_length() > 1:
                start = self.index + 1 - self.trail_length()
                stop = self.index + 1

                world = trajectory.positions(start, stop)[:, columns]
                frame_indices = np.arange(start, stop)

                # Activity mask: rows are frames, columns are currently visible bodies.
                active = np.stack([
                    trajectory.alive(f)[columns] for f in frame_indices
                ])

                for j, k in enumerate(columns.tolist()):
                    body_world = world[:, j, :]

                    valid = active[:, j] & np.isfinite(body_world).all(axis=1)
                    body_world = body_world[valid]

                    if len(body_world) < 2:
                        continue

                    stride = self.trail_stride(body_world[:, np.newaxis, :])
                    trail_world = body_world[::-1][::stride]
                    points = self.to_screen(trail_world).tolist()

                    if len(points) >= 2:
                        pygame.draw.lines(surface, self.trail_colors[k], False, points)
            self.draw_dots(surface, clip, columns, screen, magnification, depth, radii, holes)

        # Black holes go on top in both modes.
        for n in np.flatnonzero(holes).tolist():
            position = tuple(np.rint(np.clip(screen[n], -1_000_000, 1_000_000)).astype(int).tolist())
            self.draw_black_hole(surface, position, float(radii[n]), float(magnification[n]))
        if self.is_3d:
            self.draw_axes(surface)
        surface.set_clip(None)
        self.draw_overlay(surface, fps, len(columns))

    def draw_dots(self, surface, clip, columns, screen, magnification, depth, radii, holes):
        # Painter's algorithm: draw the farthest bodies first so near ones cover them.
        order = np.argsort(depth, kind="stable")
        order = order[~holes[order]]
        # Cheap vectorised cull of bodies that are clearly off-screen (markers are at most
        # 8 px; true-size bodies are culled by their projected radius).
        reach = np.maximum(radii * self.scale * magnification, 8) + 1
        visible = ((screen[:, 0] + reach >= clip.left) & (screen[:, 0] - reach < clip.right)
                   & (screen[:, 1] + reach >= clip.top) & (screen[:, 1] - reach < clip.bottom))
        order = order[visible[order]]
        masses = self.trajectory.masses(self.index)[columns]
        positions = np.rint(np.clip(screen[order], -1_000_000, 1_000_000)).astype(np.int64)
        for k, position, radius, mass, scale in zip(
            columns[order].tolist(), positions.tolist(), radii[order].tolist(),
            masses[order].tolist(), magnification[order].tolist(),
        ):
            radius, marker = self.draw_radius(k, radius, mass, scale)
            pygame.draw.circle(surface, self.colors[k], position, radius)
            if marker or radius >= 4:
                pygame.draw.circle(surface, (235, 245, 255), position, 1)
            if self.solar_system:
                surface.blit(self.labels[self.ids[k]], (position[0] + 8, position[1] - 8))

    def draw_overlay(self, surface: pygame.Surface, fps: float | None, body_count: int) -> None:
        width, height = self.size
        pygame.draw.rect(surface, (17, 25, 43), (0, 0, width, 90))
        if fps is None:
            # Video: just the title and where the simulation is
            surface.blit(self.font.render(self.title, True, (125, 210, 255)), (20, 20))
            step = int(self.trajectory.steps[self.index])
            time = float(self.trajectory.times[self.index])
            status = f"{body_count:,} bodies   |   step {step:,}   |   t = {time:.2f}"
            surface.blit(self.small_font.render(status, True, (205, 216, 235)), (20, 52))
            self.draw_progress(surface)
            return
        state = "PAUSED" if self.paused else (
            "FINISHED" if self.index == len(self.trajectory) - 1 else "PLAYING"
        )
        surface.blit(self.font.render("N-BODY / TRAJECTORY VIEWER", True, (125, 210, 255)),
                     (20, 14))
        step = int(self.trajectory.steps[self.index])
        time = float(self.trajectory.times[self.index])
        mode = ("glow" if self.glow else "dots") + (
            ", following black hole" if self.follow_black_hole else "")
        status = (f"{state}   |   {body_count} bodies   |   step {step}   |   t = {time:.3f}"
                  f"   |   {self.speed:g}x   |   {mode}   |   {fps:.0f} FPS")
        surface.blit(self.small_font.render(status, True, (205, 216, 235)), (20, 44))
        controls = ("Space: pause   Right: step   R: restart   T: trails   S: sizes   G: glow"
                    + ("   D: dark matter" if self.has_dark_matter else "")
                    + ("   B: follow black hole" if self.has_black_hole else "")
                    + "   V: reset view   F: auto-fit   +/-: speed")
        surface.blit(self.small_font.render(controls, True, (145, 162, 190)), (20, 68))
        footer = ("Left-drag: rotate   |   Right-drag: pan   |   Wheel: zoom at cursor"
                  "   |   Esc: quit")
        surface.blit(self.small_font.render(footer, True, (145, 162, 190)),
                     (20, height - 24))
        self.draw_progress(surface)

    def draw_progress(self, surface: pygame.Surface) -> None:
        width, height = self.size
        progress = self.index / max(1, len(self.trajectory) - 1)
        pygame.draw.rect(surface, (37, 51, 74), (0, height - 32, width, 3))
        pygame.draw.rect(surface, (125, 210, 255), (0, height - 32, int(width * progress), 3))


def positive_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Must be a finite positive number")
    return result


def video_size(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, e.g. 1920x1080") from None
    if width < 640 or height < 360 or width % 2 or height % 2:
        raise argparse.ArgumentTypeError("Need even sizes of at least 640x360")
    return width, height


def record_video(viewer: Viewer, path: Path, fps: int, duration: float | None) -> None:
    """Play the whole trajectory off-screen and save it as an MP4 (H.264 when available).
    Plays at viewer.speed like the live viewer, or fits the run into `duration` seconds,
    and holds the last frame for one second."""
    # OpenCV logs every encoder it tries before the one that works; keep that quiet.
    os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
    try:
        import cv2
    except ImportError:
        raise SystemExit("Saving a video needs OpenCV: pip install opencv-python") from None
    times = viewer.trajectory.times
    span = float(times[-1] - times[0])
    if duration:
        viewer.speed = max(span, 1e-12) / duration
    frame_count = math.ceil(span / viewer.speed * fps) + 1 + fps
    size = viewer.size
    writer = None
    for codec in ("avc1", "mp4v"):   # H.264 plays everywhere; MPEG-4 is the fallback
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            break
    if writer is None or not writer.isOpened():
        raise SystemExit(f"Could not open {path} for writing")

    surface = pygame.Surface(size)
    drawn = None
    image = None
    print(f"Writing {frame_count} frames ({frame_count / fps:.1f} s at {fps} fps) to {path}")
    try:
        for n in range(frame_count):
            if n > 0:
                viewer.update(1 / fps)
            if viewer.index != drawn:   # a saved frame can last several video frames
                viewer.draw(surface, None)
                rgb = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
                image = np.ascontiguousarray(rgb[:, :, ::-1])   # OpenCV wants BGR
                drawn = viewer.index
            writer.write(image)
            if n % max(1, frame_count // 10) == 0:
                print(f"  {100 * n // frame_count:3d}%", flush=True)
    finally:
        writer.release()
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, nargs="?", default=Path("trajectory.csv"))
    parser.add_argument("--speed", type=positive_float, default=1.0,
                        help="Simulation time units per wall-clock second (default: 1)")
    parser.add_argument("--follow-black-hole", action="store_true",
                        help="Keep the heaviest black hole centered (also: B key)")
    parser.add_argument("--solar-system", action="store_true",
                        help="Label and color IDs from the solar-system preset")
    parser.add_argument("--dark-matter", action="store_true",
                        help="Start with dark matter shown (also: D key)")
    video = parser.add_argument_group("saving a video instead of opening a window")
    video.add_argument("--video", type=Path, metavar="FILE.mp4",
                       help="Render the whole run to an MP4 file and exit")
    video.add_argument("--duration", type=positive_float,
                       help="Video length in seconds (default: play at --speed)")
    video.add_argument("--fps", type=int, default=30, help="Video frame rate (default: 30)")
    video.add_argument("--size", type=video_size, default=(1920, 1080),
                       help="Video size, WIDTHxHEIGHT (default: 1920x1080)")
    video.add_argument("--title", help="Title shown above the video")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be at least 1")
    try:
        trajectory = open_trajectory(args.trajectory)
        if args.solar_system and trajectory.ids != list(range(9)):
            raise ValueError("Solar-system labels require particle IDs 0 through 8")
    except (OSError, ValueError) as error:
        hint = ""
        if isinstance(error, FileNotFoundError):
            hint = ("\nRun nbody_simulation first to create it (the scenario scripts print "
                    "the exact command).")
        parser.exit(1, f"Error: {error}{hint}\n")

    if args.video:
        os.environ["SDL_VIDEODRIVER"] = "dummy"   # no window
        pygame.init()
        try:
            viewer = Viewer(trajectory, args.size, args.speed, args.solar_system)
            viewer.show_dark_matter = args.dark_matter
            if args.title:
                viewer.title = args.title
            if args.follow_black_hole:
                viewer.toggle_follow()
            elif args.dark_matter:
                viewer.fit()
            record_video(viewer, args.video, args.fps, args.duration)
        finally:
            pygame.quit()
            trajectory.close()
        return

    pygame.init()
    try:
        surface = pygame.display.set_mode((1100, 750), pygame.RESIZABLE)
        pygame.display.set_caption("N-body simulation")
        viewer = Viewer(trajectory, surface.get_size(), args.speed, args.solar_system)
        viewer.show_dark_matter = args.dark_matter
        if args.follow_black_hole:
            viewer.toggle_follow()
        elif args.dark_matter:
            viewer.fit()
        clock = pygame.time.Clock()
        running = True
        while running:
            elapsed = clock.tick(60) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    surface = pygame.display.set_mode(
                        (max(800, event.w), max(400, event.h)), pygame.RESIZABLE
                    )
                    viewer.size = surface.get_size()
                    if viewer.auto_fit:
                        viewer.fit()
                elif event.type == pygame.MOUSEWHEEL:
                    viewer.zoom(1.2 ** max(-20, min(20, event.y)), pygame.mouse.get_pos())
                elif event.type == pygame.MOUSEMOTION and event.buttons[0]:
                    viewer.rotate(event.rel)
                elif event.type == pygame.MOUSEMOTION and (event.buttons[1] or event.buttons[2]):
                    viewer.pan(event.rel)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        viewer.paused = not viewer.paused
                    elif event.key == pygame.K_RIGHT:
                        viewer.paused = True
                        viewer.step_forward()
                    elif event.key == pygame.K_r:
                        viewer.restart()
                    elif event.key == pygame.K_t:
                        viewer.show_trails = not viewer.show_trails
                    elif event.key == pygame.K_s:
                        viewer.true_sizes = not viewer.true_sizes
                    elif event.key == pygame.K_g:
                        viewer.glow = not viewer.glow
                    elif event.key == pygame.K_b:
                        viewer.toggle_follow()
                    elif event.key == pygame.K_d:
                        viewer.show_dark_matter = not viewer.show_dark_matter
                        if viewer.auto_fit:
                            viewer.fit()
                    elif event.key == pygame.K_v:
                        viewer.reset_view()
                    elif event.key == pygame.K_f:
                        viewer.auto_fit = True
                        viewer.fit()
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        viewer.speed = min(1024.0, viewer.speed * 2)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        viewer.speed = max(1 / 1024, viewer.speed / 2)
            viewer.update(elapsed)
            viewer.draw(surface, clock.get_fps())
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
