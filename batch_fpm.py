"""Batch-FPM reconstruction for single-LED, square amplitude frames."""

import math
import random
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Optics:
    """Lengths in metres. Pixel pitch is referred to the sample plane."""

    size: int = 64
    wavelength: float = 470e-9
    pixel_pitch: float = 2.4e-6 / 4
    na: float = 0.13
    scale: int = 4

    def __post_init__(self):
        if self.size < 4 or self.size % 2 or self.scale < 1:
            raise ValueError("Use an even frame size and a positive scale")
        if not (self.wavelength > 0 and self.pixel_pitch > 0 and 0 < self.na <= 1):
            raise ValueError("Invalid optical parameters")
        if not 3 <= self.pupil_size <= self.size:
            raise ValueError("Pupil is undersampled or exceeds the frame")

    @property
    def k0(self):
        return 2 * math.pi / self.wavelength

    @property
    def dk(self):
        return 2 * math.pi / (self.pixel_pitch * (self.size - 1))

    @property
    def pupil_size(self):
        return round(2 * self.na * self.k0 / self.dk)

    def led_centers(self, side=11, pitch=5e-3, height=97e-3):
        """Return zero-based (row, column) spectrum centers in grid order."""
        if side < 1 or side % 2 == 0 or height <= 0 or pitch <= 0:
            raise ValueError("Use an odd LED grid and positive pitch and height")
        positions = (torch.arange(side, dtype=torch.float64) - side // 2) * pitch
        shift = (self.k0 / self.dk * torch.sin(torch.atan(positions / height))).round().long()
        return torch.cartesian_prod(shift, -shift) + self.size * self.scale // 2


def balanced_sampling(total_numbers, batch_size, n_times, seed=0):
    """Shuffle once across all updates, preserving the original sampling rule."""
    if min(total_numbers, batch_size, n_times) < 1:
        raise ValueError("Frame count, batch size and number of updates must be positive")
    picks = n_times * batch_size
    numbers = list(range(total_numbers))
    extended_list = (numbers * math.ceil(picks / total_numbers))[:picks]
    random.Random(seed).shuffle(extended_list)
    return [extended_list[i:i + batch_size] for i in range(0, picks, batch_size)]


def zernike_surface(z, x, y):
    """Ten modes in the order used by the original pupil layer."""
    return (
        z[0] + z[1] * x + z[2] * y
        + z[3] * (2 * x**2 + 2 * y**2 - 1)
        + z[4] * (x**2 - y**2) + z[5] * (2 * x * y)
        + z[6] * (3 * x**3 + 3 * x * y**2 - 2 * x)
        + z[7] * (3 * x**2 * y + 3 * y**3 - 2 * y)
        + z[8] * (3 * x**2 * y - y**3)
        + z[9] * (x**3 - 3 * x * y**2)
    )


class FPMN(nn.Module):
    """Fit the complex object spectrum, pupil and defocus of one field of view."""

    def __init__(self, optics, centers, field):
        super().__init__()
        self.optics = optics
        m = optics.size
        n = m * optics.scale
        if field.shape != (n, n):
            raise ValueError(f"Expected an initial object of shape {(n, n)}")
        centers = torch.as_tensor(centers)
        if centers.ndim != 2 or centers.shape[1] != 2 or not len(centers):
            raise ValueError("Expected a nonempty [N, 2] array of centers")
        if centers.is_floating_point() and not torch.equal(centers, centers.round()):
            raise ValueError("Centers must be integer pixel indices")
        start = centers.long() - m // 2
        if (start < 0).any() or (start > n - m).any():
            raise ValueError("Fourier crop exceeds object support")
        self.register_buffer("start", start)
        self.register_buffer("offset", torch.arange(m))
        spectrum = torch.fft.fftshift(torch.fft.fft2(field.to(torch.complex64)))
        self.Or = nn.Parameter(spectrum.real.contiguous())
        self.Oi = nn.Parameter(spectrum.imag.contiguous())
        self.pupil = nn.Parameter(torch.tensor([1.] + [0.] * 9))
        self.defocus = nn.Parameter(torch.zeros(()))

        width = optics.pupil_size
        pad = (m - width) // 2
        self.pad = (pad, m - width - pad) * 2
        fxy = torch.linspace(-1, 1, width)
        x, y = torch.meshgrid(fxy, fxy, indexing="ij")
        self.register_buffer("x", x)
        self.register_buffer("y", y)
        self.register_buffer("window", F.pad((x**2 + y**2 < 1).float(), self.pad))
        kmax = math.pi / optics.pixel_pitch
        k = torch.linspace(-kmax, kmax, m)
        kx, ky = torch.meshgrid(k, k, indexing="ij")
        kz2 = torch.full_like(kx, optics.k0).square() - kx.square() - ky.square()
        self.register_buffer("kz", kz2.clamp_min(0).sqrt())
        self.register_buffer("propagating", kz2 > 0)
        self.to(field.device)

    def transfer(self):
        surface = zernike_surface(self.pupil, self.x, self.y)
        phase = F.pad(surface, self.pad) * self.window
        lo, hi = phase.min(), phase.max()
        phase = (phase - lo) / (hi - lo).clamp_min(1e-12) * math.pi / 2
        pupil = torch.complex(phase.cos(), phase.sin()) * self.window
        angle = self.kz * self.defocus
        return pupil * torch.complex(angle.cos(), angle.sin()) * self.propagating

    def forward(self, indices):
        """Predict amplitudes for a batch of LED indices."""
        row, col = self.start[indices].reshape(-1, 2).unbind(1)
        rows = row[:, None, None] + self.offset[None, :, None]
        cols = col[:, None, None] + self.offset[None, None, :]
        cropped = torch.complex(self.Or[rows, cols], self.Oi[rows, cols])
        field = torch.fft.ifft2(cropped * self.transfer())
        return field.abs() / self.optics.scale**2

    def object_field(self):
        spectrum = torch.complex(self.Or, self.Oi)
        return torch.fft.ifft2(torch.fft.ifftshift(spectrum))


def reconstruct(amplitudes, centers, optics, *, steps=121, batch_size=40,
                seed=0, object_lr=8., pupil_lr=0.002, defocus_lr=5e-8):
    """Return the fitted model and the mean absolute error for each update."""
    if amplitudes.shape != (len(centers), optics.size, optics.size) or not len(centers):
        raise ValueError("Expected one square amplitude frame per LED")
    if amplitudes.is_complex() or not torch.isfinite(amplitudes).all() or (amplitudes < 0).any():
        raise ValueError("Amplitudes must be real, finite and nonnegative")
    amplitudes = amplitudes.detach().float()
    centers = torch.as_tensor(centers, device=amplitudes.device)
    if centers.shape != (len(amplitudes), 2):
        raise ValueError("Expected centers of shape [N, 2]")
    center = optics.size * optics.scale // 2
    nearest = (centers.float() - center).square().sum(1).argmin()
    initial = F.interpolate(amplitudes[nearest][None, None], scale_factor=optics.scale,
                            mode="bilinear", align_corners=False)[0, 0]
    model = FPMN(optics, centers, initial)
    optimizer = torch.optim.Adam([
        {"params": [model.Or, model.Oi], "lr": object_lr},
        {"params": [model.pupil], "lr": pupil_lr},
        {"params": [model.defocus], "lr": defocus_lr},
    ])
    batches = balanced_sampling(len(centers), batch_size, steps, seed)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=math.ceil(len(centers) / batch_size), gamma=0.95
    )
    losses = []
    for indices in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = F.l1_loss(model(indices), amplitudes[indices])
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.detach())
    return model, torch.stack(losses)
