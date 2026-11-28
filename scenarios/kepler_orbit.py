"""Generate a two-body Kepler orbit: the standard test of an N-body integrator.

A small body orbits a heavy one on an ellipse of chosen eccentricity. The exact orbit is
periodic, so after every full period the bodies are back where they started and the
energy is what it was at the start. Any difference is integration error.

What to look for (run the three printed commands, which differ only in dt):
  * |P| and |L| stay at roundoff (~1e-16) for the whole run. Leapfrog conserves both
    exactly for a pair of bodies, whatever the step size.
  * dE/E0 shrinks by about 4x each time dt is halved. That is second order. If it only
    halves, the integrator is first order.
  * The first energy printed matches the exact value below (E = -G M m / 2a).
  * High eccentricity is a harder test than a circle: the pericenter passage is fast, so
    the step has to be small compared with the pericenter time. The script picks dt from
    --accuracy for that reason. A fixed step wastes most of its work at apocenter, which
    is the argument for adaptive time steps.

Units: G = 1, primary mass = 1. Use --softening 0 so the force is the exact Newtonian
one. The radius is 0, so there are no collisions.

Usage:
    python scenarios/kepler_orbit.py kepler.csv
    python scenarios/kepler_orbit.py kepler.csv --eccentricity 0.9 --orbits 50

The script prints the matching nbody_simulation commands at the end.
"""

import argparse
import math
from pathlib import Path

EXE = r".\build\Release\nbody_simulation.exe"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="CSV file to write (input for --input)")
    parser.add_argument("--eccentricity", type=float, default=0.7,
                        help="0 is a circle, closer to 1 is more elongated (default: 0.7)")
    parser.add_argument("--mass-ratio", type=float, default=0.01,
                        help="Secondary mass / primary mass (default: 0.01)")
    parser.add_argument("--semi-major", type=float, default=1.0,
                        help="Semi-major axis of the relative orbit (default: 1)")
    parser.add_argument("--orbits", type=int, default=20, help="Orbits to simulate (default: 20)")
    parser.add_argument("--accuracy", type=float, default=0.02,
                        help="dt as a fraction of the pericenter time sqrt(r_p^3 / M_total) "
                             "(default: 0.02, smaller is more accurate)")
    parser.add_argument("--exe", default=EXE, help="Executable path shown in the printed commands")
    args = parser.parse_args()
    if not 0.0 <= args.eccentricity < 1.0:
        parser.error("--eccentricity must be in [0, 1)")
    if args.mass_ratio <= 0 or args.semi_major <= 0 or args.orbits < 1 or args.accuracy <= 0:
        parser.error("need positive --mass-ratio, --semi-major, --accuracy and --orbits >= 1")

    primary = 1.0
    secondary = args.mass_ratio
    total = primary + secondary
    a, e = args.semi_major, args.eccentricity
    pericenter = a * (1 - e)
    period = 2 * math.pi * math.sqrt(a**3 / total)
    speed = math.sqrt(total * (1 + e) / (a * (1 - e)))          # relative speed at pericenter
    pericenter_time = math.sqrt(pericenter**3 / total)
    per_orbit = max(20, math.ceil(period / (args.accuracy * pericenter_time)))
    dt = period / per_orbit

    # Start at pericenter on the +x axis, moving in +y (counterclockwise), in the center
    # of mass frame so the pair does not drift.
    rows = [
        (primary, -secondary / total * pericenter, -secondary / total * speed),
        (secondary, primary / total * pericenter, primary / total * speed),
    ]
    with args.output.open("w", encoding="utf-8", newline="") as out:
        out.write(f"# Kepler orbit: e={e:g}, m/M={args.mass_ratio:g}, a={a:g}, "
                  f"period={period:.10g}\n")
        out.write("mass,x,y,z,vx,vy,vz,radius,type\n")
        for mass, x, vy in rows:
            out.write(f"{mass:.17g},{x:.17g},0,0,0,{vy:.17g},0,0,star\n")

    reduced = primary * secondary / total
    energy = -primary * secondary / (2 * a)
    angular_momentum = reduced * math.sqrt(total * a * (1 - e * e))
    print(f"Wrote 2 bodies to {args.output}")
    print(f"  period {period:.8g}, pericenter {pericenter:.4g}, apocenter {a * (1 + e):.4g}")
    print(f"  exact E = {energy:.10g}, exact |L| = {angular_momentum:.10g}, P = 0")
    print(f"  {per_orbit} steps per orbit (dt = {dt:.4g}, {dt / pericenter_time:.3g} of the "
          f"pericenter time)")
    print("Run it with (each line halves dt; dE/E0 should fall about 4x per line):")
    for factor in (1, 2, 4):
        steps_per_orbit = per_orbit * factor
        print(f"  {args.exe} --input {args.output} --collisions none --gravity direct "
              f"--softening 0 --dt {period / steps_per_orbit:.12g} "
              f"--steps {steps_per_orbit * args.orbits} --diag-every {steps_per_orbit}")
    print("  (add --output kepler.nbody --sample-every N to record frames for visualize.py)")


if __name__ == "__main__":
    main()
