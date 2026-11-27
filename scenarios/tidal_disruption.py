"""Generate initial conditions for a star torn apart by a black hole (a tidal disruption event).

The star is a self-gravitating ball of particles (an equilibrium Plummer sphere) on a
parabolic orbit around a supermassive black hole. It is ripped apart if it passes
inside the tidal radius

    r_t = R_star * (M_bh / m_star)^(1/3)

where the black hole's tide (the difference in its pull across the star) beats the
star's own gravity. The penetration factor beta = r_t / r_p says how deep the pericenter
r_p is: beta < ~1 grazes the star, beta >= 1 disrupts it. Roughly half the debris is
left bound and falls back onto the black hole in a long thin stream; the rest escapes.

The black hole uses the Paczynski-Wiita potential (the simulator's --light-speed
option), so its orbits precess like those around a real black hole and the returning
stream swings around and crosses itself, and debris that loses too much angular
momentum plunges in. Its capture radius is 2 r_s, the radius of the marginally bound
orbit: anything that gets closer cannot escape.

The default sizes follow a Sun-like star and a 10^6 solar-mass black hole scaled down
to keep run times reasonable: M_bh / m_star = 1000 (real: 10^6) and r_t = 23 r_s
(real: ~23 r_s for that black hole, so the relativistic effects are about right).

Units: G = 1, star mass = 1, star radius = 1. One time unit is about the time the star
takes to respond to a change in its own gravity.

This is a toy model: a real star is gas held up by pressure, not a cluster of
particles held up by random motion, so no shocks, no heating and no flare.

Usage:
    python scenarios/tidal_disruption.py tde.csv
    python scenarios/tidal_disruption.py tde.csv --beta 3 --particles 50000

The script prints the matching nbody_simulation command at the end.
"""

import argparse
import math
from pathlib import Path

import numpy as np

STAR_MASS = 1.0
STAR_RADIUS = 1.0
PLUMMER_SCALE = 0.3   # Plummer scale radius of the star; it is truncated at STAR_RADIUS


def plummer_sphere(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrium Plummer sphere of total mass STAR_MASS truncated at STAR_RADIUS,
    sampled with the method of Aarseth, Henon & Wielen (1974)."""
    a = PLUMMER_SCALE
    inside = STAR_RADIUS**3 / (STAR_RADIUS**2 + a**2) ** 1.5  # mass fraction within R
    total = STAR_MASS / inside  # mass of the untruncated sphere with the same core
    fraction = rng.uniform(0, inside, count)
    r = a / np.sqrt(fraction ** (-2 / 3) - 1)
    position = random_directions(rng, count) * r[:, None]

    q = np.empty(count)
    filled = 0
    while filled < count:
        x = rng.uniform(0, 1, 2 * (count - filled))
        y = rng.uniform(0, 0.1, x.size)
        accepted = x[y < x**2 * (1 - x**2) ** 3.5][: count - filled]
        q[filled:filled + accepted.size] = accepted
        filled += accepted.size
    escape = np.sqrt(2 * total / np.sqrt(r**2 + a**2))
    velocity = random_directions(rng, count) * (q * escape)[:, None]
    # Remove the sample's net drift so the star as a whole moves exactly as intended.
    position -= position.mean(axis=0)
    velocity -= velocity.mean(axis=0)
    return position, velocity


def random_directions(rng: np.random.Generator, count: int) -> np.ndarray:
    v = rng.normal(size=(count, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def parabolic_orbit(bh_mass: float, rs: float, pericenter: float, start: float):
    """Position and velocity at distance `start` on an orbit with zero energy (just
    unbound) and pericenter `pericenter` in the Paczynski-Wiita potential
    -M / (r - rs), approaching in the x-y plane."""
    angular_momentum = pericenter * math.sqrt(2 * bh_mass / (pericenter - rs))
    speed = math.sqrt(2 * bh_mass / (start - rs))
    tangential = angular_momentum / start
    radial = -math.sqrt(max(speed**2 - tangential**2, 0.0))
    # Start on the -x side, moving towards the black hole and curving counterclockwise.
    position = np.array([-start, 0.0, 0.0])
    velocity = np.array([-radial, -tangential, 0.0])
    return position, velocity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="CSV file to write (input for --input)")
    parser.add_argument("--particles", type=int, default=30000, help="Particles in the star")
    parser.add_argument("--mass-ratio", type=float, default=1000.0,
                        help="Black hole mass / star mass (default: 1000)")
    parser.add_argument("--beta", type=float, default=2.0,
                        help="Penetration factor r_t / r_p (default: 2)")
    parser.add_argument("--rs-fraction", type=float, default=1 / 23,
                        help="Schwarzschild radius as a fraction of the tidal radius "
                             "(default: 1/23, as for a Sun-like star and a 10^6 solar-mass "
                             "black hole); sets the speed of light")
    parser.add_argument("--start", type=float, default=3.0,
                        help="Starting distance in tidal radii (default: 3)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.particles < 2 or args.mass_ratio <= 1 or args.beta <= 0 or args.start <= 1:
        parser.error("need particles >= 2, mass ratio > 1, beta > 0 and start > 1")

    bh_mass = args.mass_ratio * STAR_MASS
    tidal_radius = STAR_RADIUS * args.mass_ratio ** (1 / 3)
    pericenter = tidal_radius / args.beta
    rs = args.rs_fraction * tidal_radius
    capture = 2 * rs  # marginally bound orbit
    if pericenter <= capture:
        parser.error(f"pericenter {pericenter:.3g} is inside the capture radius {capture:.3g}: "
                     "the star would just be swallowed; use a smaller --beta")
    light_speed = math.sqrt(2 * bh_mass / rs)
    start = args.start * tidal_radius

    rng = np.random.default_rng(args.seed)
    star_position, star_velocity = plummer_sphere(rng, args.particles)
    orbit_position, orbit_velocity = parabolic_orbit(bh_mass, rs, pericenter, start)
    position = star_position + orbit_position
    velocity = star_velocity + orbit_velocity
    particle_mass = STAR_MASS / args.particles
    # Softening a little below the typical spacing between the star's particles.
    softening = 0.5 * STAR_RADIUS * args.particles ** (-1 / 3)

    with args.output.open("w", encoding="utf-8", newline="") as out:
        out.write(f"# Tidal disruption: beta={args.beta:g}, M_bh/m_star={args.mass_ratio:g}, "
                  f"r_t={tidal_radius:.4g}, r_p={pericenter:.4g}, r_s={rs:.4g}, "
                  f"c={light_speed:.6g}\n")
        out.write("mass,x,y,z,vx,vy,vz,radius,type\n")
        out.write(f"{bh_mass:.9g},0,0,0,0,0,0,{capture:.9g},bh\n")
        for p, u in zip(position, velocity):
            out.write(f"{particle_mass:.9g},{p[0]:.9g},{p[1]:.9g},{p[2]:.9g},"
                      f"{u[0]:.9g},{u[1]:.9g},{u[2]:.9g},0,star\n")

    # Time to reach pericenter from `start` is ~ start / speed; the most bound debris
    # returns after roughly 2 pi sqrt(a^3 / M) with a = r_t^2 / (2 R_star).
    most_bound = tidal_radius**2 / (2 * STAR_RADIUS)
    fallback = 2 * math.pi * math.sqrt(most_bound**3 / bh_mass)
    duration = 2.5 * fallback
    dt = 0.005 * (pericenter / 5) ** 1.5  # keeps ~the same number of steps per pericenter passage
    steps = int(duration / dt)
    trajectory = args.output.with_suffix(".nbody")
    print(f"Wrote {args.particles + 1} bodies to {args.output}")
    print(f"  tidal radius {tidal_radius:.3g}, pericenter {pericenter:.3g}, "
          f"r_s {rs:.3g} (capture radius {capture:.3g}), c = {light_speed:.4g}")
    print(f"  most bound debris first returns after t ~ {fallback:.0f}; simulating to t ~ {duration:.0f}")
    print("Run it with:")
    print(f"  .\\build\\nbody_simulation.exe --input {args.output} --gravity barnes-hut "
          f"--theta 0.7 --collisions sinks --light-speed {light_speed:.6g} --dt {dt:.3g} "
          f"--softening {softening:.3g} --steps {steps} --sample-every {max(1, steps // 500)} "
          f"--output {trajectory}")
    print(f"  python visualize.py {trajectory} --follow-black-hole --speed 10")


if __name__ == "__main__":
    main()
