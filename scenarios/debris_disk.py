"""Generate a collisional cascade: a ring of rocky bodies around a star, smashing each
other to pieces (the fragmentation collision mode).

Thousands of bodies of different sizes orbit a central star in a thin ring. Their orbits
are slightly eccentric and tilted (--dispersion), so neighbouring bodies cross each
other's paths at a speed well above the speed needed to break them apart. Whenever two
bodies touch with more impact energy than their gravitational binding energy, both are
replaced by fragments (--fragments of them) with a power-law mass spectrum. The
fragments are smaller, so they collide with each other and break again: a cascade
towards dust, as in real debris disks.

What to look for:
  * The number of bodies in the progress lines grows, quickly at first.
  * The viewer shows the ring thickening into a fuzzier, denser band, with the largest
    bodies slowly disappearing.
  * The cascade accelerates instead of slowing down. Smaller fragments are easier to break
    (the speed needed to break a body falls with its size) and there are more of them, so
    collisions come faster and faster. The ring does cool, because each shattering
    removes part of the impact energy (--frag-efficiency), but not fast enough to stop it.
  * Without a floor the run ends when the pool of body IDs is used up (--max-bodies): a
    pair that would need an ID beyond the limit bounces instead of shattering.
  * A minimum mass (--min-mass, the simulator's --frag-min-mass) ends the cascade earlier
    and cleanly: bodies lighter than the floor are "dust" that only bounces. The run then
    ends with about 3 x (typical mass / floor) x the starting number of bodies, so the
    script picks the floor that leaves room in the ID pool. That also means a deeper
    cascade needs fewer starting bodies (the default is 5,000) or a larger pool.

The script estimates how violent the collisions are and how fast the IDs run out, and
prints it below, so you can tune the run before starting it.

Units: G = 1, central mass = 1, the ring is at about 1 (one orbit = 2 pi time units).
The ring's own mass is only a few percent of the star's, so the star dominates gravity.

Usage:
    python scenarios/debris_disk.py disk.csv
    python scenarios/debris_disk.py disk.csv --particles 50000 --orbits 6

The script prints the matching nbody_simulation command at the end.
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np

EXE = r".\build\Release\nbody_simulation.exe"

CENTRAL_MASS = 1.0
CENTRAL_RADIUS = 0.02


def round_down(value: float) -> float:
    """Round down to one significant digit (0.0046 -> 0.004)."""
    exponent = math.floor(math.log10(value))
    return math.floor(value / 10**exponent) * 10**exponent


def predict_final(masses, floor: float, pieces: int, seed: int) -> int:
    """Final number of bodies of a cascade with a mass floor, in a simple model: any two
    bodies at or above the floor collide and shatter, until at most one is left; lighter
    bodies never shatter. Fragment masses follow the simulator's power law. Real runs
    stop earlier (collisions need time and enough energy), so this is an upper bound."""
    pick = random.Random(seed)
    big = [m for m in masses if m >= floor]
    dust = len(masses) - len(big)
    for _ in range(2_000_000):
        if len(big) < 2:
            break
        total = 0.0
        for _ in range(2):  # remove two random bodies
            i = pick.randrange(len(big))
            big[i], big[-1] = big[-1], big[i]
            total += big.pop()
        weights = sorted(((0.05 + 0.95 * pick.random()) ** -1.2 for _ in range(pieces)),
                         reverse=True)
        scale = total / sum(weights)
        for weight in weights:
            if weight * scale >= floor:
                big.append(weight * scale)
            else:
                dust += 1
    return dust + len(big)


def choose_floor(masses, typical: float, pieces: int, target: float, seed: int):
    """The floor that leaves about `target` bodies at the end. The final number is roughly
    proportional to typical/floor (about 2.9 x that x the starting number for 6 pieces),
    so a few corrections of the guess are enough."""
    ratio = target / (2.9 * len(masses))
    for _ in range(5):
        ratio = max(ratio, 0.05)
        floor = typical / ratio
        final = predict_final(masses, floor, pieces, seed)
        if abs(final / target - 1) < 0.1:
            break
        ratio *= target / final
    return floor, final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="CSV file to write (input for --input)")
    parser.add_argument("--particles", type=int, default=5000, help="Bodies in the ring")
    parser.add_argument("--mass", type=float, default=1e-6,
                        help="Typical body mass (geometric mean, default: 1e-6)")
    parser.add_argument("--mass-spread", type=float, default=10.0,
                        help="Ratio of the heaviest to the lightest body (default: 10)")
    parser.add_argument("--density", type=float, default=100.0,
                        help="Density of the bodies; sets their radius, so a lower density "
                             "means bigger bodies and more collisions (default: 100)")
    parser.add_argument("--inner", type=float, default=0.8, help="Inner edge of the ring")
    parser.add_argument("--outer", type=float, default=1.2, help="Outer edge of the ring")
    parser.add_argument("--dispersion", type=float, default=0.08,
                        help="Random velocity as a fraction of the circular speed; sets the "
                             "collision speed (default: 0.08)")
    parser.add_argument("--softening", type=float, default=0.001,
                        help="Softening the simulation will use (default: 0.001)")
    parser.add_argument("--fragments", type=int, default=6, help="Fragments per shattered pair")
    parser.add_argument("--frag-threshold", type=float, default=1.0,
                        help="Shatter when impact energy >= this x binding energy")
    parser.add_argument("--frag-efficiency", type=float, default=0.5,
                        help="Fraction of the impact energy that becomes fragment motion")
    parser.add_argument("--max-bodies", type=int,
                        help="Limit on body IDs (default: 20 x the number of bodies)")
    parser.add_argument("--min-mass", type=float,
                        help="Floor mass: bodies lighter than this never shatter. Default: "
                             "chosen so the run ends with about 60%% of the ID pool used. "
                             "0 means no floor.")
    parser.add_argument("--orbits", type=float, default=4.0, help="Orbits to simulate")
    parser.add_argument("--frames", type=int, default=100,
                        help="Frames to record for the viewer (default: 100)")
    parser.add_argument("--theta", type=float, default=0.5, help="Barnes-Hut opening angle")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exe", default=EXE, help="Executable path shown in the printed command")
    args = parser.parse_args()
    if args.particles < 2 or args.mass <= 0 or args.mass_spread < 1 or args.density <= 0:
        parser.error("need particles >= 2, mass > 0, mass-spread >= 1 and density > 0")
    if not 0 < args.inner < args.outer or args.dispersion < 0 or args.softening < 0:
        parser.error("need 0 < inner < outer, dispersion >= 0 and softening >= 0")
    if args.fragments < 2 or not 0 < args.frag_efficiency <= 1 or args.frag_threshold <= 0:
        parser.error("need fragments >= 2, 0 < frag-efficiency <= 1 and frag-threshold > 0")

    rng = np.random.default_rng(args.seed)
    n = args.particles
    eps = args.softening

    # Masses log-uniform around --mass; radii from the density (a uniform sphere).
    mass = args.mass * np.exp(rng.uniform(-0.5, 0.5, n) * math.log(args.mass_spread))
    radius = np.cbrt(3 * mass / (4 * math.pi * args.density))

    # Ring: uniform in area between inner and outer, circular orbits plus random motion.
    r = np.sqrt(rng.uniform(args.inner**2, args.outer**2, n))
    phi = rng.uniform(0, 2 * math.pi, n)
    circular = np.sqrt(CENTRAL_MASS * r**2 / (r**2 + eps**2) ** 1.5)  # softened, as in the code
    sigma = args.dispersion * circular
    # Radial : tangential : vertical random speeds are 1 : 1/2 : 1/2 (epicycle ratio), and
    # the thickness is the vertical speed divided by the orbital frequency.
    z = rng.normal(0, 0.5 * args.dispersion * r)
    position = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    tangent = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(n)])
    outward = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(n)])
    velocity = (tangent * (circular + 0.5 * sigma * rng.normal(size=n))[:, None]
                + outward * (sigma * rng.normal(size=n))[:, None])
    velocity[:, 2] = 0.5 * sigma * rng.normal(size=n)

    # The star sits at the center of mass, so the whole system does not drift.
    star_position = -(mass[:, None] * position).sum(axis=0) / CENTRAL_MASS
    star_velocity = -(mass[:, None] * velocity).sum(axis=0) / CENTRAL_MASS

    with args.output.open("w", encoding="utf-8", newline="") as out:
        out.write(f"# Collisional cascade: {n} bodies, density {args.density:g}, "
                  f"ring {args.inner:g}-{args.outer:g}, dispersion {args.dispersion:g}\n")
        out.write("mass,x,y,z,vx,vy,vz,radius,type\n")
        out.write(f"{CENTRAL_MASS:.9g},{star_position[0]:.9g},{star_position[1]:.9g},"
                  f"{star_position[2]:.9g},{star_velocity[0]:.9g},{star_velocity[1]:.9g},"
                  f"{star_velocity[2]:.9g},{CENTRAL_RADIUS:.9g},star\n")
        for k in range(n):
            out.write(f"{mass[k]:.9g},{position[k, 0]:.9g},{position[k, 1]:.9g},"
                      f"{position[k, 2]:.9g},{velocity[k, 0]:.9g},{velocity[k, 1]:.9g},"
                      f"{velocity[k, 2]:.9g},{radius[k]:.9g},star\n")

    # --- estimates for a typical body at the middle of the ring ---
    middle = 0.5 * (args.inner + args.outer)
    typical_radius = (3 * args.mass / (4 * math.pi * args.density)) ** (1 / 3)
    escape = math.sqrt(2 * args.mass / typical_radius)
    relative = math.sqrt(3) * args.dispersion * math.sqrt(CENTRAL_MASS / middle)
    # Two equal bodies shatter when 1/2 mu v^2 >= 0.6 (m^2/r + m^2/r), i.e. v^2 >= 2.4 v_esc^2.
    energy_ratio = relative**2 / (2.4 * escape**2)
    period = 2 * math.pi * math.sqrt(middle**3 / CENTRAL_MASS)
    optical_depth = n * typical_radius**2 / (args.outer**2 - args.inner**2)
    collisions_per_orbit = 2 * math.pi * n * optical_depth

    dt = min(0.01, round_down(0.3 * 2 * typical_radius / relative)) if relative > 0 else 0.01
    steps = math.ceil(args.orbits * period / dt)
    sample_every = max(1, steps // args.frames)
    capacity = args.max_bodies or 20 * (n + 1)
    free_ids = capacity - (n + 1)
    new_ids_per_collision = args.fragments - 2
    trajectory = args.output.with_suffix(".nbody")

    floor, predicted_final = args.min_mass, None
    if args.fragments > 2:
        if floor is None:
            floor, predicted_final = choose_floor(mass, args.mass, args.fragments,
                                                  0.6 * capacity, args.seed)
        elif floor > 0:
            predicted_final = predict_final(mass, floor, args.fragments, args.seed)
    floor = floor or 0.0

    print(f"Wrote {n + 1} bodies to {args.output}")
    print(f"  typical body: radius {typical_radius:.3g}, escape speed {escape:.3g}; "
          f"typical collision speed {relative:.3g}")
    print(f"  impact energy / binding energy ~ {energy_ratio:.2g} "
          f"({'bodies shatter' if energy_ratio >= args.frag_threshold else 'mostly bounce'}"
          f" with --frag-threshold {args.frag_threshold:g})")
    print(f"  about {collisions_per_orbit:,.0f} collisions per orbit (order of magnitude); "
          f"one orbit = {period:.3g} time units = {period / dt:,.0f} steps")
    if floor > 0 and predicted_final is not None:
        relative = args.mass / floor
        compared = (f"{relative:.2g}x lighter than" if relative >= 1
                    else f"{1 / relative:.2g}x heavier than")
        print(f"  mass floor {floor:.3g} ({compared} a typical body): "
              f"lighter bodies only bounce; the run ends with at most about "
              f"{predicted_final:,} bodies (pool of {capacity:,})")
        if args.mass / floor < 2:
            print("  warning: the pool is small compared with the number of bodies, so the "
                  "cascade can only go about one step deep; use fewer --particles or a "
                  "larger --max-bodies")
    elif new_ids_per_collision > 0 and collisions_per_orbit > 0:
        lasts = free_ids / (new_ids_per_collision * collisions_per_orbit)
        print(f"  {free_ids:,} spare IDs would last about {lasts:.1f} orbits at the initial rate, "
              f"but the cascade accelerates, so expect well under half of that "
              f"(after that pairs bounce instead of shattering)")
    if energy_ratio < args.frag_threshold:
        print("  warning: collisions are too gentle to break bodies; raise --dispersion "
              "or lower --density")
    if relative * dt > 0.5 * 2 * typical_radius:
        print("  warning: bodies move more than half a diameter per step, so some "
              "collisions will be missed; use a smaller dt")
    size_mb = capacity * 24 * (steps // sample_every + 1) / 1e6
    print(f"  the recording has {capacity:,} slots per frame: about {size_mb:,.0f} MB "
          f"for {steps // sample_every + 1} frames")
    print("Run it with:")
    print(f"  {args.exe} --input {args.output} --gravity barnes-hut --theta {args.theta:g} "
          f"--collisions fragment --fragments {args.fragments} "
          f"--frag-threshold {args.frag_threshold:g} --frag-efficiency {args.frag_efficiency:g} "
          f"--max-bodies {capacity} "
          f"{f'--frag-min-mass {floor:.3g} ' if floor > 0 else ''}--dt {dt:.3g} --softening {eps:g} --steps {steps} "
          f"--sample-every {sample_every} --output {trajectory}")
    print(f"  python visualize.py {trajectory}")
    print("  (add --diag-every N for energy and momentum lines; the O(N^2) energy sum is "
          "slow above ~20,000 bodies)")


if __name__ == "__main__":
    main()
