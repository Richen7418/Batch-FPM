# Batch-FPM

Official PyTorch implementation of [**Batch-FPM: Random Batch-Update Multi-Parameter Physical Fourier Ptychography Neural Network**](https://doi.org/10.1109/TCI.2025.3574887).

Ruiqing Sun, Delong Yang, Yiyan Su, Qun Hao and Shaohui Zhang<br>
*IEEE Transactions on Computational Imaging*, vol. 11, pp. 864–871, 2025 · [IEEE Xplore](https://ieeexplore.ieee.org/document/11017700)

Batch-FPM reconstructs a complex object from a stack of low-resolution images acquired under different LED illuminations. Each update fits a random batch of measurements in parallel. The object spectrum, ten Zernike pupil coefficients and defocus distance are optimized jointly.

## Synthetic reconstruction

[Input and ground truth](examples/synthetic/example.npz) · [Reconstruction and loss](examples/synthetic/result.npz) · [Full-size comparison](examples/synthetic/comparison.png)

![Ground truth on the left and Batch-FPM reconstruction on the right. Amplitude is shown above phase in radians.](examples/synthetic/comparison.png)

The demo reconstructs a 256 × 256 complex field from 121 synthetic 64 × 64 amplitude frames. Each row uses a shared color scale. Phase is the angle of the saved complex field in radians, with no offset correction. The rings are visible in the reconstruction, but the fine bars blur together and the smooth phase peak in the lower left is underestimated.

The bundled files come from the default CUDA demo with 121 updates, a batch size of 40 and seed 0. The simulated defocus is 1.2 µm and the pupil coefficient at index 4 is 0.12. All inputs are generated from analytic shapes. This example contains no microscope acquisitions.

## Quick start

Use Python 3.10+ in a clean environment. The demo uses CUDA when available and also runs on CPU. For a GPU build, install [PyTorch](https://pytorch.org/get-started/locally/) for your system first.

```bash
git clone https://github.com/Richen7418/Batch-FPM.git
cd Batch-FPM
python -m pip install -r requirements.txt
python demo.py
```

The demo generates its own inputs and requires no pretrained weights. Each run writes to `outputs/` by default. Use a different `--out` directory to keep previous results.

| Output | Contents |
| --- | --- |
| `example.npz` | Synthetic amplitudes, Fourier crop centers and ground-truth complex field |
| `result.npz` | Recovered complex field, pupil coefficients, defocus in metres and loss per update |
| `truth_*.png`, `reconstruction_*.png` | Amplitude and phase previews. Amplitude is clipped to [0, 1] and phase maps [−π, π] to grayscale. |

To redraw the figure from the bundled arrays or from a new demo run, install Matplotlib as an optional dependency. Each plotting command writes `comparison.png` in the selected directory.

```bash
python -m pip install "matplotlib>=3.6"
python plot_comparison.py
python plot_comparison.py outputs
```

To use the simulation dimensions in the paper (256 × 256 frames, 1024 × 1024 object), run

```bash
python demo.py --size 256 --batch-size 40 --steps 121 --seed 0 --out outputs/large
```

Both examples use a wavelength of 470 nm, a 2.4 µm sensor pitch at 4× magnification, NA 0.13 and an 11 × 11 LED grid with 5 mm pitch at 97 mm. The synthetic object and aberrations are illustrative. The examples do not reproduce the paper's figures or quantitative experiments.

## Reconstruct a stack

This example reads the bundled input directly after installation. To use your own measurements, replace the arrays and set the optical parameters for your system.

```python
import numpy as np
import torch
from batch_fpm import Optics, reconstruct

with np.load("examples/synthetic/example.npz", allow_pickle=False) as data:
    frames = torch.from_numpy(data["amplitudes"]).float()
    centers = torch.from_numpy(data["centers"])

optics = Optics(size=frames.shape[-1], wavelength=470e-9,
                pixel_pitch=2.4e-6 / 4, na=0.13, scale=4)
device = "cuda" if torch.cuda.is_available() else "cpu"
model, losses = reconstruct(frames.to(device), centers, optics,
                            steps=121, batch_size=40, seed=0)
field = model.object_field().detach().cpu()
amplitude, phase = field.abs(), field.angle()
```

- **Measurements** are finite, nonnegative amplitudes of shape `[N, m, m]` with even `m`. For linear intensity measurements, subtract the background, clamp at zero and take the square root once. Keep the relative brightness across frames.
- **Centers** are integer `[row, column]` pairs of shape `[N, 2]`, in the same order as the measurements. Coordinates are zero-based in the shifted high-resolution spectrum. The on-axis center is `[m * scale // 2, m * scale // 2]`. Every crop must fit inside the spectrum. Supply calibrated centers or use `optics.led_centers()` for the demo geometry.
- **Units** are metres for lengths and radians for phase. The sample-plane pixel pitch equals the camera pitch divided by magnification. Learning rates depend on frame size and amplitude scale. The defaults target the small demo.

## Implementation notes

This release isolates the single-LED reconstruction path from the research code. It uses batched tensor indexing for Fourier crops, a circular pupil with normalized Zernike phase, angular-spectrum propagation and an inverse FFT. Adam minimizes the mean absolute amplitude error. A bilinear upsample of the nearest on-axis frame initializes the object.

The sampler repeats the frame indices, trims the list to `steps × batch_size`, shuffles it once with the given seed and splits it into batches. Each step is one optimizer update. Counts differ by at most one across the run, and a batch can contain repeated indices. For equal counts, choose a total number of draws divisible by the frame count.

The public version uses explicit zero-based centers, masks evanescent frequencies before taking square roots and rounds the learning-rate decay interval up to a whole number of steps. Only the synthetic inputs and their reconstruction are included.

Run `python -m unittest -v` to check sampling, forward propagation and joint updates.

## Citation

```bibtex
@article{sun2025batchfpm,
  author  = {Sun, Ruiqing and Yang, Delong and Su, Yiyan and Hao, Qun and Zhang, Shaohui},
  title   = {{Batch-FPM}: Random Batch-Update Multi-Parameter Physical Fourier Ptychography Neural Network},
  journal = {IEEE Transactions on Computational Imaging},
  year    = {2025},
  volume  = {11},
  pages   = {864--871},
  doi     = {10.1109/TCI.2025.3574887}
}
```
