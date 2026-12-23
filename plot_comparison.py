"""Plot the complex fields saved by demo.py using a shared scale for each row."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    with np.load(folder / "example.npz", allow_pickle=False) as data:
        truth = data["field"]
    with np.load(folder / "result.npz", allow_pickle=False) as data:
        recovered = data["field"]
    if truth.shape != recovered.shape or truth.ndim != 2:
        raise ValueError("Expected two complex fields with matching 2D shapes")

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 8), layout="constrained")
    for ax, title in zip(axes[0], ("Ground truth", "Reconstruction")):
        ax.set_title(title, fontsize=16, weight="bold", pad=10)
    rows = [
        ("Amplitude", np.abs, "gray", 0, 1.2, 0.2),
        ("Phase (rad)", np.angle, "viridis", -0.25, 1, 0.25),
    ]
    for pair, (label, transform, cmap, low, high, step) in zip(axes, rows):
        values = [transform(field) for field in (truth, recovered)]
        # Expand the shared bounds if another run exceeds the demo range.
        low = min(low, np.floor(np.min(values) / step) * step)
        high = max(high, np.ceil(np.max(values) / step) * step)
        pair[0].set_ylabel(label, fontsize=15, labelpad=10)
        for ax, array in zip(pair, values):
            image = ax.imshow(array, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        bar = fig.colorbar(image, ax=pair, shrink=0.94, pad=0.025, aspect=24)
        if high - low <= 7 * step:
            bar.set_ticks(np.arange(low, high + step / 2, step))
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=11)
    fig.savefig(folder / "comparison.png", dpi=180, facecolor="white", metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("examples/synthetic"))
    plot(parser.parse_args().folder)
