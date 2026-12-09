"""Draw the Barnes-Hut diagram for the presentation (slide 4).

Builds a real quadtree from a set of bodies and runs the same opening test as the
simulator (cell size / distance < theta) for one target body:

  left:  the quadtree, subdivided until every cell holds at most one body
  right: the force on the target body. Far cells are treated as a single mass at
         their center of mass (blue); nearby bodies are summed directly (green).

    python presentation/barnes_hut_diagram.py [--theta 0.5] [--output file.png]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, LINE, FAINT = "#191919", "#666666", "#c8c8c8", "#bdbdbd"


class Node:
    def __init__(self, x, y, size, indices, positions):
        self.x, self.y, self.size = x, y, size
        self.indices = indices
        self.children = []
        if len(indices):
            self.com = positions[indices].mean(axis=0)   # equal masses
        if len(indices) > 1:
            half = size / 2
            for dx in (0, half):
                for dy in (0, half):
                    inside = [i for i in indices
                              if x + dx <= positions[i, 0] < x + dx + half
                              and y + dy <= positions[i, 1] < y + dy + half]
                    self.children.append(Node(x + dx, y + dy, half, inside, positions))

    def cells(self):
        yield self
        for child in self.children:
            yield from child.cells()


def walk(node, target, positions, theta, far, near):
    """Sort the tree into cells approximated as one mass (far) and direct bodies (near)."""
    if not node.indices or node.indices == [target]:
        return
    if len(node.indices) == 1:
        near.append(node.indices[0])
        return
    distance = np.linalg.norm(node.com - positions[target])
    if node.size / distance < theta:
        far.append(node)
    else:
        for child in node.children:
            walk(child, target, positions, theta, far, near)


def bodies(seed=4):
    rng = np.random.default_rng(seed)
    clumps = [((0.78, 0.76), 0.06, 16), ((0.80, 0.24), 0.05, 10), ((0.30, 0.80), 0.05, 9),
              ((0.24, 0.26), 0.10, 12)]
    points = [rng.normal(center, spread, (count, 2)) for center, spread, count in clumps]
    points.append(rng.uniform(0.05, 0.95, (7, 2)))
    points = np.clip(np.vstack(points), 0.02, 0.98)
    target = int(np.argmin(np.linalg.norm(points - (0.2, 0.22), axis=1)))
    return points, target


def style(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LINE)
    ax.set_title(title, loc="left", fontsize=15, color=TEXT, pad=12, fontweight="bold")


def draw_tree(ax, root, color, width):
    for cell in root.cells():
        if cell.children:
            half = cell.size / 2
            ax.plot([cell.x + half] * 2, [cell.y, cell.y + cell.size], color=color, lw=width,
                    zorder=1)
            ax.plot([cell.x, cell.x + cell.size], [cell.y + half] * 2, color=color, lw=width,
                    zorder=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "barnes_hut_diagram.png")
    args = parser.parse_args()

    positions, target = bodies()
    root = Node(0.0, 0.0, 1.0, list(range(len(positions))), positions)
    far, near = [], []
    walk(root, target, positions, args.theta, far, near)
    approximated = {i for cell in far for i in cell.indices}
    n = len(positions)

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 7.4))
    fig.patch.set_facecolor("white")

    # Left: the tree
    style(left, "1. Build the tree")
    draw_tree(left, root, LINE, 1.2)
    left.scatter(*positions.T, s=46, color=TEXT, edgecolor="white", linewidth=1.5, zorder=3)
    left.text(0, -0.05, "Split each square into 4 until every cell holds at most one body.\n"
              "Each cell stores its total mass and center of mass.",
              transform=left.transAxes, va="top", fontsize=11.5, color=MUTED)

    # Right: the force on one body
    style(right, "2. Compute the force on one body")
    draw_tree(right, root, "#e6e6e6", 1.0)
    target_point = positions[target]
    for cell in far:
        gap = 0.006   # keeps neighbouring far cells visibly separate
        right.add_patch(Rectangle((cell.x + gap, cell.y + gap), cell.size - 2 * gap,
                                  cell.size - 2 * gap, facecolor="#e3eefb",
                                  edgecolor=BLUE, linewidth=1.4, zorder=2))
        right.plot(*zip(target_point, cell.com), color=BLUE, lw=2, zorder=3)
    for i in near:
        right.plot(*zip(target_point, positions[i]), color=GREEN, lw=1.4, zorder=3)
    faded = [i for i in range(n) if i in approximated]
    right.scatter(*positions[faded].T, s=30, color=FAINT, edgecolor="white", linewidth=1,
                  zorder=4)
    right.scatter(*positions[near].T, s=46, color=GREEN, edgecolor="white", linewidth=1.5,
                  zorder=5)
    coms = np.array([cell.com for cell in far])
    right.scatter(*coms.T, s=150, marker="o", color=BLUE, edgecolor="white", linewidth=2,
                  zorder=6)
    right.scatter(*target_point, s=260, marker="*", color=ORANGE, edgecolor="white",
                  linewidth=1.5, zorder=7)

    # Label one big far cell with the opening test, along its bottom edge (the lowest of
    # the biggest cells, whose bottom is usually empty in this layout)
    big = max(far, key=lambda cell: (cell.size, -cell.y))
    right.text(big.x + big.size / 2, big.y + 0.045,
               f"{len(big.indices)} bodies → 1 mass\nsize / distance < θ", ha="center",
               va="center", fontsize=10.5, color=TEXT, zorder=8,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=BLUE))

    handles = [
        plt.Line2D([], [], marker="*", ls="", ms=15, color=ORANGE, mec="white",
                   label="body whose force we compute"),
        plt.Line2D([], [], marker="o", ls="-", ms=9, color=BLUE, mec="white", lw=2,
                   label="far cell, treated as one mass at its center of mass"),
        plt.Line2D([], [], marker="o", ls="-", ms=7, color=GREEN, mec="white", lw=1.4,
                   label="nearby body, summed directly"),
    ]
    right.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.02), frameon=False,
                 fontsize=11, labelcolor=TEXT, handlelength=2.4)

    interactions = len(far) + len(near)
    fig.suptitle(f"Barnes-Hut: {interactions} force calculations instead of {n - 1} "
                 f"(θ = {args.theta})", x=0.06, ha="left", fontsize=18, color=TEXT,
                 fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.17, wspace=0.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor="white")
    print(f"{n} bodies: {len(far)} far cells + {len(near)} direct = {interactions} "
          f"interactions (direct sum: {n - 1})")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
