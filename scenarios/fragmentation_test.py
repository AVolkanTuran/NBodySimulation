
import argparse
import csv
import math
import numpy as np


G = 1.0


def generate_particles(
    pairs,
    mass=1.0,
    body_radius=0.1,
    gap=0.5,
    collision_speed_factor=1.7,
    pair_spacing=8.0,
    seed=1,
):
    rng = np.random.default_rng(seed)
    n = 2 * pairs

    # Arrange pair centers on a jittered 3D grid.
    # This spreads pairs out and reduces unintended cross-pair collisions.
    side = math.ceil(pairs ** (1.0 / 3.0))
    grid = np.indices((side, side, side)).reshape(3, -1).T[:pairs]

    grid = grid.astype(float)
    grid += rng.uniform(-0.25, 0.25, size=grid.shape)
    centers = grid * pair_spacing

    # Center the entire grid around the origin.
    centers -= centers.mean(axis=0)

    # Random orientations for collision pairs.
    directions = rng.normal(size=(pairs, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # Initial distance between the two bodies in each pair.
    separation = 2.0 * body_radius + gap

    # Calculate mutual escape velocity for equal-mass, equal-radius bodies.
    v_escape = math.sqrt(
        2.0 * G * (2.0 * mass) / (2.0 * body_radius)
    )

    # Set collision speed above the fragmentation threshold.
    relative_speed = collision_speed_factor * v_escape

    # Pair members start on opposite sides of their center.
    positions = np.empty((n, 3))
    velocities = np.empty((n, 3))

    positions[0::2] = centers - 0.5 * separation * directions
    positions[1::2] = centers + 0.5 * separation * directions

    # Each pair moves toward its partner.
    velocities[0::2] = 0.5 * relative_speed * directions
    velocities[1::2] = -0.5 * relative_speed * directions

    # Small random center-of-mass velocities for the pairs.
    # Both members of a pair receive the same additional velocity.
    center_velocities = rng.normal(
        scale=0.1 * v_escape,
        size=(pairs, 3),
    )

    velocities[0::2] += center_velocities
    velocities[1::2] += center_velocities

    # Construct CSV rows.
    rows = []

    for i in range(n):
        rows.append([
            mass,
            positions[i, 0],
            positions[i, 1],
            positions[i, 2],
            velocities[i, 0],
            velocities[i, 1],
            velocities[i, 2],
            body_radius,
            "star",
        ])

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Generate a dispersed fragmentation benchmark."
    )

    parser.add_argument("output", help="Output CSV filename")
    parser.add_argument("--pairs", type=int, default=5000,
                        help="Number of collision pairs")
    parser.add_argument("--mass", type=float, default=1.0)
    parser.add_argument("--body-radius", type=float, default=0.1)
    parser.add_argument("--gap", type=float, default=0.5,
                        help="Initial gap between surfaces")
    parser.add_argument("--speed-factor", type=float, default=1.7,
                        help="Collision speed relative to mutual escape speed")
    parser.add_argument("--spacing", type=float, default=8.0,
                        help="Spacing between pair centers")
    parser.add_argument("--seed", type=int, default=1)

    args = parser.parse_args()

    if args.pairs < 1:
        parser.error("--pairs must be at least 1")
    if args.mass <= 0:
        parser.error("--mass must be positive")
    if args.body_radius <= 0:
        parser.error("--body-radius must be positive")
    if args.gap <= 0:
        parser.error("--gap must be positive")
    if args.speed_factor <= 0:
        parser.error("--speed-factor must be positive")
    if args.spacing <= 0:
        parser.error("--spacing must be positive")

    rows = generate_particles(
        pairs=args.pairs,
        mass=args.mass,
        body_radius=args.body_radius,
        gap=args.gap,
        collision_speed_factor=args.speed_factor,
        pair_spacing=args.spacing,
        seed=args.seed,
    )

    header = [
        "mass", "x", "y", "z",
        "vx", "vy", "vz",
        "radius", "type",
    ]

    with open(args.output, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Generated {2 * args.pairs} bodies ({args.pairs} pairs)")
    print(f"Output: {args.output}")
    print(f"Mutual escape velocity: {math.sqrt(2 * G * (2 * args.mass) / (2 * args.body_radius)):.6f}")
    print(f"Relative collision velocity: {args.speed_factor * math.sqrt(2 * G * (2 * args.mass) / (2 * args.body_radius)):.6f}")


if __name__ == "__main__":
    main()
