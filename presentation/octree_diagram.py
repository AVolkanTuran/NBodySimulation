"""Draw the 3D Barnes-Hut (octree) diagram for the presentation.

Builds a real octree from a set of bodies and runs the same opening test as the
simulator (cell size / distance < theta) for one target body:

  left:  one level of the octree, pulled apart: every cube splits into 8 children,
         and each body belongs to exactly one of them
  right: the force on the target body. Far cubes are treated as a single mass at
         their center of mass (blue); nearby bodies are summed directly (green).

    python presentation/octree_diagram.py [--theta 0.5] [--output file.png]
"""

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, LINE, FAINT = "#191919", "#666666", "#9a9a9a", "#bdbdbd"
OCTANT_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]


class Node:
    def __init__(self, corner, size, indices, positions):
        self.corner, self.size = np.asarray(corner, float), size
        self.indices = indices
        self.children = []
        if indices:
            self.com = positions[indices].mean(axis=0)   # equal masses
        if len(indices) > 1:
            half = size / 2
            for offset in itertools.product((0, half), repeat=3):
                low = self.corner + offset
                inside = [i for i in indices
                          if np.all(positions[i] >= low) and np.all(positions[i] < low + half)]
                self.children.append(Node(low, half, inside, positions))


def walk(node, target, positions, theta, far, near):
    """Sort the tree into cubes approximated as one mass (far) and direct bodies (near)."""
    if not node.indices or node.indices == [target]:
        return
    if len(node.indices) == 1:
        near.append(node.indices[0])
        return
    if node.size / np.linalg.norm(node.com - positions[target]) < theta:
        far.append(node)
    else:
        for child in node.children:
            walk(child, target, positions, theta, far, near)


def bodies(seed=7):
    rng = np.random.default_rng(seed)
    # One cluster around the target, the others in far corners of the box
    # (centered in level-2 cubes, so each far cluster becomes a single far cube)
    clumps = [((0.875, 0.875, 0.875), 0.03, 12), ((0.875, 0.125, 0.875), 0.03, 9),
              ((0.125, 0.875, 0.875), 0.03, 9), ((0.875, 0.875, 0.125), 0.03, 8),
              ((0.22, 0.22, 0.22), 0.07, 9)]
    points = [rng.normal(center, spread, (count, 3)) for center, spread, count in clumps]
    points.append(rng.uniform(0.1, 0.9, (3, 3)))
    points = np.clip(np.vstack(points), 0.03, 0.97)
    target = int(np.argmin(np.linalg.norm(points - (0.22, 0.22, 0.22), axis=1)))
    return points, target


def cube_faces(corner, size):
    x, y, z = corner
    v = np.array([[x + dx, y + dy, z + dz] for dx in (0, size) for dy in (0, size)
                  for dz in (0, size)])
    # vertex index = 4*dx + 2*dy + dz
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4),
             (1, 3, 7, 5)]
    return [v[list(face)] for face in faces]


def add_cube(ax, corner, size, face, edge, alpha, width):
    ax.add_collection3d(Poly3DCollection(cube_faces(corner, size), facecolor=face,
                                         edgecolor=edge, linewidths=width, alpha=alpha))


def style(ax, title, low=0.0, high=1.0):
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_zlim(low, high)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-58)
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=15, color=TEXT, fontweight="bold", pad=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "octree_diagram.png")
    args = parser.parse_args()

    positions, target = bodies()
    n = len(positions)
    root = Node((0, 0, 0), 1.0, list(range(n)), positions)
    far, near = [], []
    walk(root, target, positions, args.theta, far, near)
    approximated = {i for cell in far for i in cell.indices}

    fig = plt.figure(figsize=(14, 7.4))
    fig.patch.set_facecolor("white")
    left = fig.add_axes([0.0, 0.12, 0.5, 0.74], projection="3d")
    right = fig.add_axes([0.5, 0.12, 0.5, 0.74], projection="3d")

    # Left: the root cube pulled apart into its 8 children
    spread = 0.5
    style(left, "1. Each cube splits into 8", -spread / 2 - 0.02, 1 + spread / 2 + 0.02)
    center = np.full(3, 0.5)
    for child in root.children:
        offset = (child.corner + child.size / 2 - center) * spread / 0.5
        empty = not child.indices
        add_cube(left, child.corner + offset, child.size, "#e3eefb" if not empty else "white",
                 LINE, 0.25 if not empty else 0.05, 0.9)
        if child.indices:
            moved = positions[child.indices] + offset
            left.scatter(*moved.T, s=22, color=TEXT, depthshade=False, edgecolor="white",
                         linewidth=0.6)

    # Right: the force on one body
    style(right, "2. Compute the force on one body")
    right.computed_zorder = False   # draw in plotting order: centers of mass on top
    add_cube(right, (0, 0, 0), 1.0, "white", LINE, 0.0, 0.8)
    point = positions[target]
    for cell in far:
        add_cube(right, cell.corner, cell.size, BLUE, BLUE, 0.07, 1.0)
        right.plot(*zip(point, cell.com), color=BLUE, lw=2)
    for i in near:
        right.plot(*zip(point, positions[i]), color=GREEN, lw=1.3)
    faded = sorted(approximated)
    right.scatter(*positions[faded].T, s=14, color=FAINT, depthshade=False,
                  zorder=3)
    right.scatter(*positions[near].T, s=30, color=GREEN, edgecolor="white", linewidth=0.8,
                  depthshade=False, zorder=4)
    coms = np.array([cell.com for cell in far])
    right.scatter(*coms.T, s=130, color=BLUE, edgecolor="white", linewidth=1.5,
                  depthshade=False, zorder=5)
    right.scatter(*point, s=320, marker="*", color=ORANGE, edgecolor="white", linewidth=1.2,
                  depthshade=False, zorder=6)

    fig.text(0.06, 0.1, "In 3D each cube has 8 children instead of 4 (an octree).\n"
             "Empty children are skipped; the rest keep splitting until\n"
             "every cube holds at most one body.", va="top", fontsize=11.5, color=MUTED)
    handles = [
        plt.Line2D([], [], marker="*", ls="", ms=15, color=ORANGE, mec="white",
                   label="body whose force we compute"),
        plt.Line2D([], [], marker="o", ls="-", ms=9, color=BLUE, mec="white", lw=2,
                   label="far cube, treated as one mass at its center of mass"),
        plt.Line2D([], [], marker="o", ls="-", ms=7, color=GREEN, mec="white", lw=1.3,
                   label="nearby body, summed directly"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.56, 0.115),
               frameon=False, fontsize=11, labelcolor=TEXT, handlelength=2.4)

    interactions = len(far) + len(near)
    fig.suptitle(f"Barnes-Hut in 3D: {interactions} force calculations instead of {n - 1} "
                 f"(θ = {args.theta})", x=0.06, y=0.96, ha="left", fontsize=18,
                 color=TEXT, fontweight="bold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor="white")
    print(f"{n} bodies: {len(far)} far cubes + {len(near)} direct = {interactions} "
          f"interactions (direct sum: {n - 1})")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
