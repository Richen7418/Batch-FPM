"""Generate a synthetic object, simulate LED measurements and run Batch-FPM."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from batch_fpm import FPMN, Optics, reconstruct


def phantom(n, device):
    """An analytic test object with rings, bars and a smooth phase feature."""
    axis = torch.linspace(-1, 1, n, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    radius = ((x + 0.34)**2 + (y + 0.18)**2).sqrt()
    rings = (radius < 0.45) * (torch.cos(95 * radius) > 0)
    bars = (x > 0.13) & (x < 0.78) & (y.abs() < 0.52) & (torch.sin(110 * x) > 0)
    amplitude = 0.95 - 0.4 * rings.float() - 0.6 * bars.float()
    phase = 0.85 * torch.exp(-10 * ((y - 0.38)**2 + (x + 0.18)**2))
    phase += 0.35 * ((x - 0.45).square() + (y + 0.4).square() < 0.1)
    return torch.polar(amplitude, phase)


@torch.no_grad()
def simulate(optics, device):
    centers = optics.led_centers()
    field = phantom(optics.size * optics.scale, device)
    model = FPMN(optics, centers, field)
    model.defocus.fill_(1.2e-6)
    model.pupil[4] = 0.12
    batches = torch.arange(len(centers), device=device).split(16)
    return field, centers, torch.cat([model(batch) for batch in batches])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64, help="LR frame width, e.g. 256")
    parser.add_argument("--steps", type=int, default=121)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    optics = Optics(size=args.size)
    field, centers, frames = simulate(optics, args.device)
    model, losses = reconstruct(frames, centers, optics, steps=args.steps,
                                batch_size=args.batch_size, seed=args.seed,
                                object_lr=8 * (args.size / 64)**2)
    recovered = model.object_field().detach()
    if not torch.isfinite(losses).all() or not torch.isfinite(recovered).all():
        raise RuntimeError("Non-finite reconstruction")
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(args.out / "example.npz", amplitudes=frames.cpu().numpy(),
             centers=centers.numpy(), field=field.cpu().numpy())
    np.savez(args.out / "result.npz", field=recovered.cpu().numpy(),
             pupil=model.pupil.detach().cpu().numpy(), defocus_m=model.defocus.item(),
             loss=losses.cpu().numpy())
    for label, obj in (("truth", field), ("reconstruction", recovered)):
        for name, values in (("amplitude", obj.abs()), ("phase", obj.angle() / (2 * torch.pi) + 0.5)):
            pixels = (255 * values.clamp(0, 1)).round().byte().cpu().numpy()
            Image.fromarray(pixels).save(args.out / f"{label}_{name}.png")
    print(f"Saved {len(frames)} synthetic frames and reconstruction to {args.out}")
    print(f"First / last batch L1: {losses[0].item():.6g} / {losses[-1].item():.6g}")


if __name__ == "__main__":
    main()
