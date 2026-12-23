"""Run the archived single-LED simulation or USAF reconstruction on local inputs."""

import argparse
from math import pi
from pathlib import Path
import random
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from research_layers import (
    FPMN, LedArrayV4, Object, Optimization, add_gaussian_noise, zero_out_dark_pixels,
)


def configuration(steps, device):
    """Optical geometry of the 4x experiments, with lengths in SI except LED positions (mm)."""
    if steps < 1:
        raise ValueError("Specify a positive number of batch updates")
    cfg = SimpleNamespace(
        object_size=1024, capture_size=256, arraysize=11, led_gap=5, led_height=97,
        x_offset=0, y_offset=0, theta_offset=0, k0=2*pi/(470*1e-9),
        HR_pixel_size=2.4e-6/4, device=device, PARAM_CLASS=torch.float32,
        en_optim_object=True, en_optim_pupil=True, en_optim_defocus=True,
        parallel=True, batch_size=40, num_epoch=steps,
    )
    cfg.dkxy = 2*pi/(cfg.HR_pixel_size*(cfg.capture_size-1))
    cfg.CTFsize = round(2*0.13*cfg.k0/cfg.dkxy)
    return cfg


def read_image(path, size):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC).astype(float)


def build(cfg, led, obj, lr, simulation=False):
    model = FPMN(cfg).to(cfg.device)
    optimizer = torch.optim.Adam([
        {"params": model.Or.parameters(), "lr": lr},
        {"params": model.Oi.parameters(), "lr": lr},
        {"params": model.Pupil.parameters(), "lr": 1e5},
        {"params": model.Defocus.parameters(), "lr": 1e-5},
    ], lr)
    loop = Optimization(model, optimizer, cfg)
    pupil = SimpleNamespace(zernikecoefficient=[1.] + [0.] * (36 if simulation else 9))
    model.initModel(obj, pupil, led, 0., cfg.device)
    return model, loop


@torch.no_grad()
def simulate(cfg, led, amplitude, phase):
    truth = Object(cfg)
    truth.createObject(read_image(amplitude, 1024), read_image(phase, 1024))
    _, loop = build(cfg, led, truth, 1e6, simulation=True)
    frames = add_gaussian_noise(loop.test(led), std=5, device=cfg.device)
    first = frames[0].cpu().numpy()
    initial = Object(cfg)
    initial.createObject(first, first)
    return initial, frames, truth.complex_distribution


@torch.no_grad()
def prepare_usaf(cfg, led, folder, lr):
    """Rebuild the thresholded JPEG stack and apply per-frame peak correction."""
    images = []
    for i in range(121):
        img = zero_out_dark_pixels(str(folder / f"{i}.jpg"), 10)
        if img.shape != (256, 256):
            raise ValueError("Expected 256 x 256 USAF crops")
        ok, buf = cv2.imencode(".jpg", img)
        if not ok:
            raise ValueError("Could not encode thresholded frame")
        images.append(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY))
    # The archived target loader initializes from 1.jpg even though numbering starts at 0.
    first = cv2.resize(images[1], (1024, 1024), interpolation=cv2.INTER_CUBIC).astype(float)
    initial = Object(cfg)
    initial.createObject(first, first)
    _, loop = build(cfg, led, initial, lr, simulation=True)
    frames = []
    for frame, prediction in zip(images, loop.test(led)):
        if not frame.max():
            raise ValueError("An empty frame cannot be peak-corrected")
        corrected = np.max(prediction.cpu().numpy()) / np.max(frame) * frame
        frames.append(torch.tensor(corrected, device=cfg.device))
    return initial, frames


def run(steps, device, *, amplitude=None, phase=None, usaf=None, object_lr=None):
    sim = usaf is None
    if sim and (amplitude is None or phase is None):
        raise ValueError("Simulation requires both amplitude and phase")
    if not sim and (amplitude is not None or phase is not None or object_lr is None):
        raise ValueError("Use a USAF folder and an explicit object learning rate")
    seed = 3407 if sim else 1111
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = configuration(steps, device)
    led = LedArrayV4(cfg)
    led.createIlluminationAngle()
    if sim:
        initial, frames, truth = simulate(cfg, led, amplitude, phase)
        lr = 1e6
    else:
        lr = object_lr
        initial, frames = prepare_usaf(cfg, led, usaf, lr)
    model, loop = build(cfg, led, initial, lr)
    losses = loop.train_for_test(led, frames, parallel=True)
    spectrum = model.Or.weights.detach().cpu().numpy() + 1j*model.Oi.weights.detach().cpu().numpy()
    field = np.fft.ifft2(np.fft.ifftshift(spectrum))
    if not np.isfinite(field).all():
        raise RuntimeError("Non-finite reconstruction")
    result = dict(field=field, loss=np.asarray(losses), centers=np.asarray(led.numxy_center),
                  pupil=model.Pupil.weights.detach().cpu().numpy(), defocus_m=model.Defocus.weight.item())
    if sim:
        result["truth"] = truth
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/reference.npz"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulation", type=Path, nargs=2, metavar=("AMPLITUDE", "PHASE"))
    mode.add_argument("--usaf", type=Path)
    parser.add_argument("--object-lr", type=float, help="Required only for USAF")
    args = parser.parse_args()
    if args.simulation and args.object_lr is not None:
        parser.error("The simulation uses the archived object learning rate")
    amp, phase = args.simulation or (None, None)
    result = run(args.steps, args.device, amplitude=amp, phase=phase,
                 usaf=args.usaf, object_lr=args.object_lr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **result)
    print(f"Saved {args.out}")
