"""Generate initial conditions for two colliding disk galaxies with central black holes.

Each galaxy is
  * a supermassive black hole at the center (type "bh"),
  * a thin rotating exponential disk of stars on nearly circular orbits, and
  * (full mode only) a spherical Plummer halo of dark matter that holds the disk together.

The two galaxies start far apart on a parabolic orbit (the classic Toomre & Toomre 1972
setup), tilted relative to each other, and pass close enough to rip long tidal tails
and bridges out of each other's disks. Their black holes then sink together and merge.

Two modes:
  full        (default) every particle has mass and pulls on every other one. This is
              the expensive, self-consistent simulation: use --gravity barnes-hut.
  restricted  only the two black holes have mass (each carries its whole galaxy's
              mass); stars are massless test particles. Very cheap (O(N)), good for
              quickly trying out orbits, but the galaxies can't merge properly.

Units: G = 1, disk scale length = 1, galaxy mass ~6. One time unit is roughly the time a
star at the disk's edge takes to move one disk scale length.

Usage:
    python scenarios/galaxy_collision.py galaxies.csv
    python scenarios/galaxy_collision.py galaxies.csv --restricted --stars 50000

The script prints the matching nbody_simulation command at the end.
"""

import argparse
import math
from pathlib import Path

import numpy as np

# Galaxy model (simulation units)
DISK_MASS = 1.0
DISK_SCALE = 1.0          # exponential scale length of the disk
DISK_INNER = 0.15         # no stars closer than this to the black hole
DISK_OUTER = 5.0          # disk truncation radius
DISK_THICKNESS = 0.08     # vertical scale height
DISPERSION = 0.08         # random velocity as a fraction of the circular speed
HALO_MASS = 5.0
HALO_SCALE = 3.0          # Plummer scale radius of the dark matter halo
HALO_CUTOFF = 12.0        # halo particles are drawn only within this radius
BH_MASS = 0.1
BH_RADIUS = 0.01          # default capture radius: anything closer is swallowed
GALAXY_MASS = DISK_MASS + HALO_MASS + BH_MASS


def plummer_enclosed(r: np.ndarray, mass: float, scale: float) -> np.ndarray:
    return mass * r**3 / (r**2 + scale**2) ** 1.5


def plummer_halo(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities of an isotropic Plummer sphere in equilibrium, sampled
    with the method of Aarseth, Henon & Wielen (1974)."""
    # Radius from the inverse of the cumulative mass profile, truncated at the cutoff.
    max_fraction = plummer_enclosed(np.array(HALO_CUTOFF), 1.0, HALO_SCALE)
    fraction = rng.uniform(0, max_fraction, count)
    r = HALO_SCALE / np.sqrt(fraction ** (-2 / 3) - 1)
    position = random_directions(rng, count) * r[:, None]

    # Speed as a fraction q of the local escape speed, by rejection sampling of
    # g(q) = q^2 (1 - q^2)^3.5 (its maximum is just below 0.1).
    q = np.empty(count)
    filled = 0
    while filled < count:
        x = rng.uniform(0, 1, 2 * (count - filled))
        y = rng.uniform(0, 0.1, x.size)
        accepted = x[y < x**2 * (1 - x**2) ** 3.5][: count - filled]
        q[filled:filled + accepted.size] = accepted
        filled += accepted.size
    # The black hole and disk deepen the potential a little; include them so the halo
    # doesn't start out slightly too cold in the middle.
    potential_mass = HALO_MASS + BH_MASS * np.sqrt(r**2 + HALO_SCALE**2) / np.sqrt(r**2 + 0.05**2)
    escape = np.sqrt(2 * potential_mass / np.sqrt(r**2 + HALO_SCALE**2))
    velocity = random_directions(rng, count) * (q * escape)[:, None]
    return position, velocity


def random_directions(rng: np.random.Generator, count: int) -> np.ndarray:
    v = rng.normal(size=(count, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def disk_enclosed(r: np.ndarray) -> np.ndarray:
    """Disk mass inside radius r (treated as spherical, which is a fair approximation
    for the circular speed)."""
    x = r / DISK_SCALE
    return DISK_MASS * (1 - (1 + x) * np.exp(-x))


def exponential_disk(rng: np.random.Generator, count: int, softening: float,
                     restricted: bool) -> tuple[np.ndarray, np.ndarray]:
    # Surface density ~ exp(-R / scale): R follows a Gamma(2, scale) distribution.
    radius = np.empty(0)
    while radius.size < count:
        r = -DISK_SCALE * np.log(rng.uniform(size=2 * count) * rng.uniform(size=2 * count))
        radius = np.concatenate([radius, r[(r > DISK_INNER) & (r < DISK_OUTER)]])
    radius = radius[:count]
    angle = rng.uniform(0, 2 * math.pi, count)
    height = rng.normal(0, DISK_THICKNESS, count)
    position = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), height])

    # Circular speed from all mass inside R, with the simulator's softening.
    if restricted:
        enclosed = np.full(count, GALAXY_MASS)  # the black hole stands in for everything
    else:
        enclosed = BH_MASS + disk_enclosed(radius) + plummer_enclosed(radius, HALO_MASS, HALO_SCALE)
    speed = np.sqrt(enclosed * radius**2 / (radius**2 + softening**2) ** 1.5)

    tangent = np.column_stack([-np.sin(angle), np.cos(angle), np.zeros(count)])
    outward = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(count)])
    velocity = tangent * speed[:, None]
    if not restricted:
        # A little random motion keeps a self-gravitating disk from fragmenting at once.
        sigma = DISPERSION * speed
        velocity += outward * (rng.normal(size=count) * sigma)[:, None]
        velocity[:, 2] += rng.normal(size=count) * sigma * 0.5
    return position, velocity


def rotation(inclination_deg: float, node_deg: float) -> np.ndarray:
    """Tilt a disk by `inclination` around the x axis, then turn it by `node` around z."""
    i, w = math.radians(inclination_deg), math.radians(node_deg)
    tilt = np.array([[1, 0, 0], [0, math.cos(i), -math.sin(i)], [0, math.sin(i), math.cos(i)]])
    turn = np.array([[math.cos(w), -math.sin(w), 0], [math.sin(w), math.cos(w), 0], [0, 0, 1]])
    return turn @ tilt


def parabolic_orbit(total_mass: float, pericenter: float, separation: float):
    """Relative position and velocity of galaxy 2 around galaxy 1, approaching on a
    parabolic orbit in the x-y plane."""
    cos_f = 2 * pericenter / separation - 1
    f = -math.acos(max(-1.0, min(1.0, cos_f)))  # negative true anomaly: still approaching
    r = 2 * pericenter / (1 + math.cos(f))
    position = np.array([r * math.cos(f), r * math.sin(f), 0.0])
    scale = math.sqrt(total_mass / (2 * pericenter))
    radial = scale * math.sin(f)
    tangential = scale * (1 + math.cos(f))
    velocity = (radial * np.array([math.cos(f), math.sin(f), 0])
                + tangential * np.array([-math.sin(f), math.cos(f), 0]))
    return position, velocity


def galaxy(rng, stars, halo, softening, restricted, tilt, center, velocity,
           bh_radius=BH_RADIUS):
    """Rows for one galaxy: (mass, position(3), velocity(3), radius, type)."""
    rows = []
    turn = rotation(*tilt)
    bh_mass = GALAXY_MASS if restricted else BH_MASS
    rows.append((np.array([bh_mass]), center[None, :], velocity[None, :],
                 np.array([bh_radius]), ["bh"]))

    position, speed = exponential_disk(rng, stars, softening, restricted)
    star_mass = 0.0 if restricted else DISK_MASS / stars
    rows.append((np.full(stars, star_mass), position @ turn.T + center,
                 speed @ turn.T + velocity, np.zeros(stars), ["star"] * stars))

    if halo and not restricted:
        position, speed = plummer_halo(rng, halo)
        rows.append((np.full(halo, HALO_MASS / halo), position + center, speed + velocity,
                     np.zeros(halo), ["dark"] * halo))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="CSV file to write (input for --input)")
    parser.add_argument("--stars", type=int, default=20000, help="Disk stars per galaxy")
    parser.add_argument("--halo", type=int, default=20000,
                        help="Dark matter particles per galaxy (full mode only)")
    parser.add_argument("--restricted", action="store_true",
                        help="Massless stars orbiting two point-mass black holes (cheap)")
    parser.add_argument("--pericenter", type=float, default=3.0,
                        help="Closest approach of the two galaxy centers (default: 3)")
    parser.add_argument("--separation", type=float, default=30.0,
                        help="Starting distance between the galaxy centers (default: 30)")
    parser.add_argument("--tilt1", type=float, nargs=2, default=(15.0, 0.0),
                        metavar=("INCLINATION", "NODE"), help="Galaxy 1 tilt in degrees")
    parser.add_argument("--tilt2", type=float, nargs=2, default=(60.0, 45.0),
                        metavar=("INCLINATION", "NODE"), help="Galaxy 2 tilt in degrees")
    parser.add_argument("--softening", type=float, default=0.05,
                        help="Softening the simulation will use (default: 0.05)")
    parser.add_argument("--bh-radius", type=float, default=BH_RADIUS,
                        help="Black hole capture radius: how close a body must come to be "
                             f"swallowed (default: {BH_RADIUS}); the swallow rate grows "
                             "with its square")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.stars < 1 or args.halo < 0 or args.pericenter <= 0 or args.separation <= args.pericenter:
        parser.error("need stars >= 1, halo >= 0 and separation > pericenter > 0")
    if args.bh_radius < 0:
        parser.error("--bh-radius must not be negative")

    rng = np.random.default_rng(args.seed)
    relative_position, relative_velocity = parabolic_orbit(
        2 * GALAXY_MASS, args.pericenter, args.separation)
    # Equal masses: each galaxy sits half the separation from the center of mass.
    rows = (galaxy(rng, args.stars, args.halo, args.softening, args.restricted, args.tilt1,
                   -relative_position / 2, -relative_velocity / 2, args.bh_radius)
            + galaxy(rng, args.stars, args.halo, args.softening, args.restricted, args.tilt2,
                     relative_position / 2, relative_velocity / 2, args.bh_radius))

    mass = np.concatenate([r[0] for r in rows])
    position = np.concatenate([r[1] for r in rows])
    velocity = np.concatenate([r[2] for r in rows])
    radius = np.concatenate([r[3] for r in rows])
    types = [t for r in rows for t in r[4]]

    with args.output.open("w", encoding="utf-8", newline="") as out:
        out.write(f"# Two colliding galaxies, generated by {Path(__file__).name}\n")
        out.write("mass,x,y,z,vx,vy,vz,radius,type\n")
        for k in range(mass.size):
            out.write(f"{mass[k]:.9g},{position[k, 0]:.9g},{position[k, 1]:.9g},"
                      f"{position[k, 2]:.9g},{velocity[k, 0]:.9g},{velocity[k, 1]:.9g},"
                      f"{velocity[k, 2]:.9g},{radius[k]:.9g},{types[k]}\n")

    total = mass.size
    print(f"Wrote {total} bodies to {args.output}")
    trajectory = args.output.with_suffix(".nbody")
    if args.restricted:
        command = (f"--input {args.output} --gravity direct --collisions sinks "
                   f"--dt 0.01 --softening {args.softening} --steps 7000 --sample-every 20 "
                   f"--output {trajectory}")
    else:
        command = (f"--input {args.output} --gravity barnes-hut --theta 0.7 --collisions sinks "
                   f"--dt 0.01 --softening {args.softening} --steps 7000 --sample-every 20 "
                   f"--output {trajectory}")
    print("Run it with:")
    print(f"  .\\build\\nbody_simulation.exe {command}")
    print(f"  python visualize.py {trajectory}")


if __name__ == "__main__":
    main()
