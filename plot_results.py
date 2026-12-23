"""Render the two README figures from the complex fields saved by reference.py."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def finish(fig, path):
    fig.savefig(path, dpi=175, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def simulation(path, output):
    with np.load(path, allow_pickle=False) as data:
        fields = (data["truth"], data["field"])
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.2), layout="constrained")
    for ax, title in zip(axes[0], ("Ground truth", "Batch-FPM")):
        ax.set_title(title, fontsize=16, fontweight="bold", pad=10)
    rows = [
        ("Amplitude", np.abs, (0, 255), [0, 64, 128, 192, 255]),
        ("Phase (rad)", np.angle, (-np.pi, np.pi), np.linspace(-np.pi, np.pi, 5)),
    ]
    for pair, (name, transform, bounds, ticks) in zip(axes, rows):
        pair[0].set_ylabel(name, fontsize=14, labelpad=10)
        for ax, field in zip(pair, fields):
            image = ax.imshow(transform(field), cmap="gray", vmin=bounds[0], vmax=bounds[1],
                              interpolation="nearest")
            ax.set(xticks=[], yticks=[])
        bar = fig.colorbar(image, ax=pair, ticks=ticks, shrink=0.9, aspect=26, pad=0.025)
        if transform is np.angle:
            bar.set_ticklabels(["−π", "−π/2", "0", "π/2", "π"])
    finish(fig, output / "simulation.png")


def usaf(path, output):
    with np.load(path, allow_pickle=False) as data:
        amplitude = np.abs(data["field"])
    # The detail panel uses the same pixels and display limits as the full field.
    x, y, size = 300, 38, 480
    detail = amplitude[y:y + size, x:x + size]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), layout="constrained")
    for ax, array, title in zip(axes, (amplitude, detail), ("Reconstructed amplitude", "Detail")):
        ax.set_title(title, fontsize=15, fontweight="bold", pad=10)
        image = ax.imshow(array, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
    axes[0].add_patch(Rectangle((x - 0.5, y - 0.5), size, size, fill=False,
                                edgecolor="#007e83", linewidth=1.8))
    fig.colorbar(image, ax=axes, ticks=[0, 64, 128, 192, 255], shrink=0.88, aspect=28, pad=0.02)
    finish(fig, output / "usaf.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path)
    parser.add_argument("--usaf", type=Path)
    parser.add_argument("--out", type=Path, default=Path("plots"))
    args = parser.parse_args()
    if not (args.simulation or args.usaf):
        parser.error("Supply --simulation or --usaf with a reconstruction file")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.simulation:
        simulation(args.simulation, args.out)
    if args.usaf:
        usaf(args.usaf, args.out)
