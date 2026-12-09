# NBodySimulation

![Two galaxies colliding: 80,002 bodies, simulated with Barnes-Hut and OpenMP](docs/galaxy_collision.gif)

_Two galaxies colliding (80,002 bodies), simulated with Barnes-Hut on all CPU cores._

A 3D gravitational N-body simulation in C++, with collisions and a Pygame viewer.
Gravity is computed either by direct summation or by the Barnes-Hut octree, both
parallelized with OpenMP. Bodies can bounce, merge, shatter into fragments, or be
swallowed by black holes. Scenario scripts set up a
[galaxy collision](#galaxy-collision-with-black-holes), a
[star torn apart by a black hole](#tidal-disruption-a-star-torn-apart-by-a-black-hole)
and a debris disk.

## Quick start

**You need:** Python 3.10+, CMake 3.10+, and a C++ compiler with OpenMP (Visual
Studio or MinGW on Windows, `g++` on Linux, `brew install libomp` on macOS).

**1. Set up (once)**

```bash
git clone https://github.com/AVolkanTuran/NBodySimulation.git
cd NBodySimulation
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cmake -S . -B build
cmake --build build --config Release
```

The simulator ends up in `build/Release/nbody_simulation.exe` (Visual Studio) or
`build/nbody_simulation` (`.exe` on Windows) with MinGW, Linux and macOS. The
commands below use `build/nbody_simulation`; adjust the path if yours differs.

**2. Run a simulation and watch it**

```bash
build/nbody_simulation --output trajectory.csv --steps 2000 --sample-every 5
python visualize.py trajectory.csv
```

**3. Run the galaxy collision** (about 10 minutes of computing on 8+ cores)

```bash
python scenarios/galaxy_collision.py galaxies.csv
build/nbody_simulation --input galaxies.csv --gravity barnes-hut --theta 0.7 --collisions sinks --dt 0.01 --softening 0.05 --steps 7000 --sample-every 20 --output galaxies.nbody
python visualize.py galaxies.nbody --speed 4
```

Every scenario script prints the exact simulator command to run next. Add
`--video galaxies.mp4` to the viewer command to save an mp4 instead of opening a
window.

## Build options

To select MinGW explicitly, configure with
`cmake -S . -B build -G "MinGW Makefiles"`. MinGW builds link the GCC/C++ runtimes
statically to avoid conflicting runtime DLLs on the system PATH.

Running without arguments simulates the `default` preset for 10,000 steps and
prints console diagnostics: 1000 bodies spread uniformly through a sphere of
radius 5 with small random velocities, so the cloud collapses under its own
gravity at around t ≈ 3. Masses are spread log-uniformly between 0.002 and 0.05,
so body sizes vary. `--output` additionally writes every body's position to
CSV; it does not change the physics.

```powershell
.\build\Release\nbody_simulation.exe --output trajectory.csv --steps 2000 --sample-every 5
```

In PowerShell, split long commands across lines with a backtick (`` ` ``) at the
end of each line, not a backslash.

| Option              | Default   | Meaning                                                                                                                                          |
| ------------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--steps`           | 10000     | Number of timesteps (positive integer)                                                                                                           |
| `--sample-every`    | 10        | Write every Nth step to the CSV (positive integer)                                                                                               |
| `--preset`          | `default` | `default` (random collapsing cloud) or `solar-system`                                                                                            |
| `--input`           |           | Read the starting bodies from a CSV file instead of a preset (see below)                                                                         |
| `--particles`       | 1000      | Number of bodies in the `default` preset                                                                                                         |
| `--seed`            | random    | Seed for the `default` preset (0 to 4294967295); the seed used is printed                                                                        |
| `--density`         | 300       | Density used to size bodies that don't give their own radius or density                                                                          |
| `--collisions`      | `bounce`  | `bounce`, `merge`, `fragment`, `sinks` (only black holes swallow bodies) or `none` (bodies pass through each other)                              |
| `--e`               | 1.0       | Coefficient of restitution for `bounce`: 1 = perfectly elastic, 0 = perfectly inelastic                                                          |
| `--gravity`         | `direct`  | `direct` (exact, O(N²)) or `barnes-hut` (approximate, O(N log N))                                                                                |
| `--theta`           | 0.5       | Barnes-Hut opening angle in (0, 2]; smaller is more accurate and slower                                                                          |
| `--dt`              | 0.001     | Timestep                                                                                                                                         |
| `--light-speed`     |           | Speed of light: black holes then use the Paczyński–Wiita potential (see [Tidal disruption](#tidal-disruption-a-star-torn-apart-by-a-black-hole)) |
| `--softening`       | 0.01      | Gravitational softening length ε: forces use (r² + ε²) so close passes stay finite                                                               |
| `--diag-every`      | 0         | Every Nth step, print total energy, relative energy drift (dE/E0), and momentum and angular momentum magnitudes. 0 = off                         |
| `--fragments`       | 6         | Pieces per destroyed pair (`fragment` mode, at least 2)                                                                                          |
| `--frag-threshold`  | 1.0       | A pair shatters when impact energy ≥ this × binding energy                                                                                       |
| `--frag-efficiency` | 0.5       | Fraction of impact energy that becomes fragment motion (0 to 1]                                                                                  |
| `--frag-min-mass`   | 3e-10     | Bodies lighter than this never shatter (they bounce instead). 0 = off                                                                            |
| `--max-bodies`      | 0         | Maximum number of bodies alive at once in `fragment` mode. 0 = 4× the initial count. No more shattering once it's reached                        |
| `--output`          |           | Trajectory file: CSV, or the compact binary format if the name ends in `.nbody`                                                                  |

Output includes the initial state, each sampled state, and the final state even
when the sampling interval does not divide the step count. The timestep is
0.001 in simulation units (G = 1), not physical seconds. Pass the same `--seed`
to get byte-identical runs, regardless of the number of threads.

### Your own starting conditions

`--input bodies.csv` reads one body per row. `z` and `vz` are optional (default
0), so a file without them is a flat 2D simulation that stays in the z = 0
plane. Each body's size comes from a `radius` column, a `density` column, or
otherwise `--density`. An optional `type` column marks each body as `star`
(the default), `bh` (black hole) or `dark` (dark matter); dark matter is only
drawn differently. A mass of 0 makes a massless _test particle_: it feels
gravity but exerts none, so it costs nothing as a source (this needs
`--collisions sinks` or `none`). Blank lines and lines starting with `#` are
ignored, and bodies get IDs 0, 1, 2, ... in file order. Coordinates are used as given (no
re-centering).

```csv
# mass, position, velocity, and optionally radius OR density
mass,x,y,z,vx,vy,vz,density
1.0,0,0,0,0,0,0,1000
0.001,1,0,0,0,1,0,300
0.001,0,2,0.3,-0.7,0,0,300
```

[examples/figure_eight.csv](examples/figure_eight.csv) is the famous
figure-eight three-body orbit:

```powershell
.\build\nbody_simulation.exe --input examples/figure_eight.csv --steps 20000 --output fig8.csv
python visualize.py fig8.csv
```

### Particle sizes

N-body codes treat size in one of two ways:

- **Collisionless** codes (galaxies, cosmology, dark matter) use particles that
  are samples of a smooth mass distribution, not real objects. They have no
  radius and never collide; only the softening length (`eps` here) limits close
  encounters. Use `--collisions none` for this.
- **Collisional** codes (planet formation, planetary rings, e.g. REBOUND) treat
  each particle as a real body. Most assume a constant density, so the radius
  follows from mass. That's what this simulator does:

  r = (3m / 4πρ)^(1/3)

  so a body 8× heavier is 2× wider. When bodies merge, the new body keeps the
  combined volume (r³ = r₁³ + r₂³), so merging bodies of one density keeps that
  density.

The default density of 300 (simulation units) gives the default preset radii
between about 0.012 and 0.034. The solar-system preset uses the real radii of
the Sun and planets.

### Gravity

`direct` sums every pair exactly. `barnes-hut` builds an octree each step: a
cube around all bodies is split into 8 smaller cubes, recursively, until each
cube holds one body, and every cube stores its total mass and center of mass.
Each body then walks the tree from the top. A cube that looks small from the
body (cube width / distance < `theta`) is treated as a single point mass at its
center of mass; otherwise it is opened and its 8 children are checked. With
`theta` = 0 every cube is opened, which is the same as `direct`. Tree
construction is serial; the force calculation is parallel. Measured on a
32-thread machine with the 3D default preset:

| Bodies | Direct       | Barnes-Hut θ = 0.5        | Barnes-Hut θ = 0.8      |
| ------ | ------------ | ------------------------- | ----------------------- |
| 1,000  | ~0.5 ms/step | ~0.8 ms/step (0.5% error) | ~0.4 ms/step (2% error) |
| 20,000 | ~150 ms/step | ~38 ms/step (0.5% error)  | ~13 ms/step (2% error)  |

Errors are the RMS force error against direct summation. Barnes-Hut only pays
off above a few thousand bodies, and its advantage grows with N; use `direct`
for exact results with small N. See [How to generate the plots](#how-to-generate-the-plots) to reproduce these
numbers.

### Collisions

With `--collisions bounce` (the default), overlapping bodies are pushed apart
along the line between their centers (lighter bodies move further) and receive
an impulse with restitution `e`, conserving momentum (and kinetic energy when
`e = 1`). With `--collisions merge`, the heavier body absorbs the lighter one
(keeping its ID): mass, momentum and volume are conserved and the new body sits
at the pair's center of mass. Merged-away bodies disappear from later frames.

Candidate pairs are found with a spatial hash grid whose cells are twice the
largest radius, so each body only checks its own and the 26 neighbouring cells
(roughly O(N) instead of O(N²)). Detection runs in parallel and only reads
positions; the overlapping pairs it finds are sorted and resolved serially,
because resolving a collision changes both bodies, and two threads handling
pairs that share a body would race. Resolution is cheap because there are only a
few contacts per step.

With `--collisions sinks`, only black holes (`type` = `bh`) collide; stars and
dark matter pass through each other, as they do in real galaxies. A black hole
swallows any body that comes within its radius, conserving mass and momentum,
and two black holes merge into the heavier one. As with the "sink particles" of
star-formation codes, this capture radius stays fixed as the black hole grows:
it stands for the simulation's resolution, not the far smaller event horizon.
(Growing it with mass is a runaway: a bigger black hole swallows faster and
soon eats its whole galaxy.) There are only a few black holes, so every body is
simply checked against each of them, in parallel.

## Solar-system demo

The optional `solar-system` preset models the Sun and eight planets interacting
through gravity, all in the z = 0 plane. Generate a roughly 16-year recording
and play it with labels:

```powershell
.\build\Release\nbody_simulation.exe --preset solar-system --steps 100000 --sample-every 100 --output solar-system.csv
python visualize.py solar-system.csv --solar-system --speed 5
```

Use `.\build\nbody_simulation.exe` with single-configuration generators.
Zoom around the Sun to see the inner planets; **F** restores the full view.
`--solar-system` in the viewer only adds labels and colors; use it for files
generated by that preset. IDs 0-8 represent the Sun, Mercury, Venus, Earth,
Mars, Jupiter, Saturn, Uranus and Neptune respectively.

Distances are approximately in astronomical units (AU), masses in solar
masses, and one simulation time unit is approximately 0.159 years. Initial
planetary distances and masses are approximate; their starting angles are
illustrative, and velocities are chosen for approximately circular orbits.
This is not a reconstruction of the planets at a real date. The existing
softened gravity (`eps = 0.01 AU`), fixed timestep and numerical integration
introduce error; moons, orbital inclinations and relativistic effects are not
modeled. Dot sizes are exaggerated markers by default; press **S** to see the
(tiny) true radii. At the example duration, Earth completes approximately 16
orbits, while Neptune completes only a small fraction of one. Smaller sampling
intervals produce smoother trails at the cost of larger files.

## Galaxy collision with black holes

[scenarios/galaxy_collision.py](scenarios/galaxy_collision.py) sets up two disk
galaxies on a collision course, the classic setup of Toomre & Toomre (1972),
"Galactic Bridges and Tails". Each galaxy has

- a supermassive black hole at its center (mass 0.1, capture radius 0.01; change
  it with `--bh-radius`: the swallow rate grows with its square),
- a thin rotating exponential disk of stars (total mass 1, scale length 1) on
  nearly circular orbits, with a little random motion, and
- a spherical Plummer halo of dark matter (mass 5) that holds the disk together,
  sampled in equilibrium with the method of Aarseth, Hénon & Wielen (1974).

The galaxies start 30 units apart on a parabolic orbit with a closest approach
of 3, tilted differently, so their tides pull long curved tails and bridges out
of each other's disks. The black holes then sink toward each other.

```powershell
python scenarios/galaxy_collision.py galaxies.csv
.\build\nbody_simulation.exe --input galaxies.csv --gravity barnes-hut --theta 0.7 --collisions sinks --dt 0.01 --softening 0.05 --steps 7000 --sample-every 20 --output galaxies.nbody
python visualize.py galaxies.nbody --speed 4
```

With the defaults (2 × 20,000 stars and 2 × 20,000 dark matter particles,
80,002 bodies) every body pulls on every other one: about 70 ms per step with
Barnes-Hut on 32 threads, so about 8 minutes for the whole collision (measured).
Direct summation would take several seconds per step. The galaxies pass each
other around t ≈ 23, throw out long tails and a bridge, fall back together and
merge by t ≈ 70 into one galaxy whose two black holes have merged too. About
2.5% of the bodies end up swallowed by the black holes. Use `--stars` and `--halo` to
change the size (the work grows a little faster than linearly), and
`--pericenter`, `--tilt1` and `--tilt2` to change the encounter.

`--restricted` makes the quick version Toomre & Toomre actually ran: only the
two black holes have mass (each carries its whole galaxy's mass) and the stars
are massless test particles. Each star then only feels two bodies, so it costs
O(N): 40,000 stars take about 10 seconds. It is good for trying out orbits, but
without halos to drag on each other the galaxies cannot slow down and merge:

```powershell
python scenarios/galaxy_collision.py restricted.csv --restricted --stars 50000
.\build\nbody_simulation.exe --input restricted.csv --collisions sinks --dt 0.01 --softening 0.05 --steps 7000 --sample-every 20 --output restricted.nbody
```

This is a toy model: there is no gas (so no star formation), the halos are cut
off at radius 12, and the disk velocities assume spherical symmetry, so the
disks settle a little at the start.

## Tidal disruption: a star torn apart by a black hole

[scenarios/tidal_disruption.py](scenarios/tidal_disruption.py) sends a star past
a supermassive black hole on a parabolic orbit. The star is a self-gravitating
ball of particles (an equilibrium Plummer sphere of mass 1 and radius 1). If it
passes inside the tidal radius

r_t = R_star · (M_bh / m_star)^(1/3)

the black hole's tide, the difference in its pull across the star, beats the
star's own gravity and stretches it into a long thin stream. Roughly half the
debris stays bound and falls back towards the black hole; the rest escapes.
`--beta` (default 2) is the penetration factor r_t / r_p: how deep the
pericenter is.

```powershell
python scenarios/tidal_disruption.py tde.csv
```

The script prints the matching simulator command (the speed of light, timestep,
softening and duration depend on the options), then:

```powershell
python visualize.py tde.nbody --follow-black-hole --speed 10
```

With the defaults (30,000 particles, simulated until t ≈ 175, 35,000 steps) the
run takes about 13 minutes on 32 threads (measured). The star is stretched into
a stream as it swings past at t ≈ 4; at the end 49.8% of the debris is bound to
the black hole (the textbook expectation is about half), and the returning
stream has looped around the black hole several times. `--follow-black-hole` (or **B**)
keeps the black hole centered and frames the nearest half of the bodies, the
bound debris, instead of following the escaping half out of view.

**The black hole.** With `--light-speed c`, black holes pull with the
Paczyński–Wiita potential Φ = −GM / (r − r_s), where r_s = 2GM/c² is the
Schwarzschild radius, instead of −GM / r. This one change reproduces the key
effects of a real non-spinning black hole:

- circular orbits are unstable inside 3 r_s, the innermost stable circular
  orbit: a slightly perturbed orbit at 2.7 r_s plunges in, one at 3.6 r_s
  survives (both are tests);
- orbits precess: a TDE-like orbit (pericenter 11.5 r_s, e = 0.9) swings
  around by about 21° per orbit, against about 25° from general relativity's
  formula. The integrator's own error is 0.03° per orbit, so the swing is
  physics, not numerical noise. The returning debris stream therefore swings
  around and crosses itself; in a real star this is where shocks heat the gas
  and power the flare that telescopes see.

The black hole's force is computed exactly (not softened, and not through the
Barnes-Hut tree) for every body, which is cheap because there is only one. Its
capture radius is 2 r_s, the marginally bound orbit, inside which nothing can
get away.

**Scale.** The defaults mimic a Sun-like star and a 10⁶ solar-mass black hole,
scaled down for speed: M_bh / m_star = 1000 (real: 10⁶), so r_t = 10, the
pericenter is 5, and r_s = r_t / 23 ≈ 0.43, which keeps the relativistic
effects at about the right strength (`--rs-fraction` changes that). The most
bound debris first returns after t ≈ 70.

This is a toy model: a real star is gas held up by pressure, not particles held
up by random motion, so there are no shocks, no heating and no flare, and the
debris cannot settle into a disk. Proper TDE simulations use smoothed-particle
or grid hydrodynamics.

## Animate with Pygame

Requires Python 3.10+:

```powershell
python -m pip install -r requirements.txt
python visualize.py trajectory.csv
```

Optional: `python visualize.py trajectory.csv --speed 0.25` for slower playback.
The viewer replays the C++ results; it does not recompute gravity in Python.
Playback follows recorded simulation timestamps, independently of the render
rate (capped at 60 FPS). The CSV is loaded into memory before playback.

| Control                     | Action                                                                               |
| --------------------------- | ------------------------------------------------------------------------------------ |
| Space                       | Pause/resume                                                                         |
| Right arrow                 | Pause and advance one recorded frame                                                 |
| R                           | Restart and reset the camera/trails (preserves pause state)                          |
| T                           | Toggle the last 80 recorded positions as trails                                      |
| S                           | Toggle true physical sizes / fixed-size markers                                      |
| V                           | Reset the camera angle                                                               |
| G                           | Toggle glow mode (density image) / individual dots                                   |
| D                           | Show/hide dark matter (only for files that contain some)                             |
| B                           | Follow the heaviest black hole (also `--follow-black-hole`); panning stops following |
| F                           | Re-enable automatic camera fitting                                                   |
| Left-drag                   | Rotate the camera around the scene                                                   |
| Right-drag (or middle-drag) | Pan; disable automatic fitting                                                       |
| Mouse wheel                 | Zoom at the cursor; disable automatic fitting                                        |
| + / -                       | Double/halve playback speed                                                          |
| Escape                      | Quit                                                                                 |

The viewer uses a perspective camera that orbits the scene: nearer bodies are
drawn larger and on top of farther ones, and an x/y/z indicator in the corner
shows the current orientation. 3D recordings start at a tilted angle; flat
recordings (all z = 0, including old 2D files) start looking straight down the
z axis, exactly like a 2D plot.

Colors identify particles consistently. Particles are drawn at their physical
radius (the collision boundary), scaled with the zoom and distance and at least
1 px so they stay visible; zoom in to see them clearly. Press **S** to switch to
fixed-size markers (scaled with the square root of mass). Files without a radius
column always use markers. The camera automatically fits the current particles
until you zoom or pan; use **F** to resume automatic fitting.

Trails stay fast with 1000+ particles: positions are kept in one numpy array
and projected for all particles at once, and trail points closer than about
3 px on screen are skipped (at most 40 points per trail are drawn).

Simulations with more than 5000 bodies start in **glow mode**: instead of
drawing every body as a circle, the viewer counts bodies per pixel (at half
resolution) and colors the counts on a log scale, from deep blue through violet
and orange to white, then smoothly scales the image up. This looks like a
long-exposure photo and runs at about 60 FPS with 40,000+ bodies. Dark matter
is hidden by default (**D** shows it as a faint blue haze), black holes are
drawn as black disks with a glowing ring, and the camera frames the middle 98%
of bodies so stars flung far away don't shrink the view.

### Trajectory format

```csv
step,time,id,mass,radius,x,y,z,type
0,0,0,0.0042,0.0149,-1.81,3.07,0.55,0
0,0,1,0.0310,0.0291,2.40,-0.93,-3.12,0
```

Each frame has one row per body, with stable nonnegative IDs, nonnegative
masses and radii, and a type (0 = star, 1 = black hole, 2 = dark matter). Bodies can disappear between frames (merged into another
body), and mass and radius can change, but no new IDs can appear after the
first frame. Older formats without `type`, `z` or `radius` are still accepted. Frames must increase in
step and time; every row in a frame has the same timestamp. Coordinates and
timestamps must be finite. The viewer reports invalid files rather than silently
dropping particles.

CSV is convenient for small runs but far too big for galaxies (80,000 bodies ×
350 frames is 28 million rows). An `--output` name ending in `.nbody` writes a
compact binary file instead (24 bytes per body per frame, all little-endian):

| Part                   | Layout                                                                                                                                           |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| File header (32 bytes) | `char[8]` "NBODYBIN", `uint32` version (1), `uint32` body count N, `uint32` record size (24), `uint32` frame header size (16), `uint64` reserved |
| Each frame             | `int64` step, `float64` time, then N records                                                                                                     |
| Record k (body ID k)   | `float32` x, y, z, mass, radius; `int8` type (−1 once the body has been swallowed or merged away); 3 padding bytes                               |

Every frame is the same size, so the viewer memory-maps the file and only reads
the frames it draws; even multi-gigabyte files open instantly. With numpy:

```python
import numpy as np
body = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("mass", "<f4"),
                 ("radius", "<f4"), ("type", "i1"), ("pad", "V3")])
n = int(np.fromfile("galaxies.nbody", "<u4", count=2, offset=12)[0])
frame = np.dtype([("step", "<i8"), ("time", "<f8"), ("bodies", body, (n,))])
frames = np.memmap("galaxies.nbody", frame, mode="r", offset=32)
```

## How to generate the plots

Every plot in `benchmarks/plots/` and `presentation/` comes from a script in this
repository, so you can regenerate them on your own computer. Do the
[Quick start](#quick-start) setup first (the plots need `matplotlib` and the build
in `build/`).

**All of them at once** (about an hour; add `--quick` for a rough version in a
few minutes):

```bash
python benchmarks/run_benchmarks.py --all
```

**Or one at a time:** each benchmark saves its measurements to
`benchmarks/results/<date>_<commit>_<suite>.csv`, then a plot script draws the
newest results file of each suite.

| Plot                                                                               | Measure with                               | Then draw with                              |
| ---------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------- |
| `benchmarks/plots/gravity_vs_n.png`: direct vs Barnes-Hut vs collisions as N grows | `python benchmarks/run_benchmarks.py`      | `python benchmarks/plot_benchmarks.py`      |
| `benchmarks/plots/theta_tradeoff.png`: speed vs accuracy for each θ                | (same as above)                            | `python benchmarks/plot_benchmarks.py`      |
| `benchmarks/plots/thread_scaling.png`: speedup vs number of threads                | `python benchmarks/bench_scaling.py`       | `python benchmarks/plot_benchmarks.py`      |
| `benchmarks/plots/scenarios.png`: each scenario, 1 thread vs all                   | `python benchmarks/bench_scenarios.py`     | `python benchmarks/plot_benchmarks.py`      |
| `benchmarks/plots/thread_phases.png`: speedup of each phase of a step              | `python benchmarks/bench_threads.py`       | `python benchmarks/plot_parallel.py`        |
| `benchmarks/plots/schedules.png`: OpenMP loop schedules for the tree walk          | `python benchmarks/bench_schedules.py`     | `python benchmarks/plot_parallel.py`        |
| `benchmarks/plots/fragmentation.png`: cost of each collision mode                  | `python benchmarks/bench_fragmentation.py` | `python benchmarks/plot_parallel.py`        |
| `presentation/scenario_runtime.png`: direct vs Barnes-Hut, per step and full run   | `python benchmarks/bench_runtime.py`       | `python presentation/scenario_runtime.py`   |
| `presentation/barnes_hut_diagram.png`: 2D Barnes-Hut explained                     | (no measurement)                           | `python presentation/barnes_hut_diagram.py` |
| `presentation/octree_diagram.png`: 3D Barnes-Hut explained                         | (no measurement)                           | `python presentation/octree_diagram.py`     |

Every results row records the commit, CPU and thread count, so results from
different machines can be compared. To plot an older file, pass it explicitly, e.g.
`python benchmarks/plot_benchmarks.py --scaling benchmarks/results/<file>.csv`.
The plots in the repository were measured on a 22-thread Intel CPU, except
`scenario_runtime.png` (32 threads).

**Hybrid CPUs on Windows.** Windows 11 runs background processes on the slow
efficiency cores of Intel 12th-gen-and-later chips, which would make every 1-thread
measurement ~3× too slow. The benchmark scripts opt out of this throttling
(`full_speed()` in `benchmarks/common.py`).

## Tests

```powershell
python -m unittest -v test_visualize
```

Rendering tests use SDL's headless driver. Simulator integration tests also run
when a compiled executable exists in `build` or `build\Release`.
