# Batch-FPM

Official PyTorch implementation of [**Batch-FPM: Random Batch-Update Multi-Parameter Physical Fourier Ptychography Neural Network**](https://doi.org/10.1109/TCI.2025.3574887).

Ruiqing Sun, Delong Yang, Yiyan Su, Qun Hao and Shaohui Zhang<br>
*IEEE Transactions on Computational Imaging*, vol. 11, pp. 864–871, 2025 · [IEEE Xplore](https://ieeexplore.ieee.org/document/11017700)

Batch-FPM reconstructs a complex object from a stack of low-resolution images acquired under different LED illuminations. Each update fits a random batch of measurements in parallel. The object spectrum, ten Zernike pupil coefficients and defocus distance are optimized jointly.

## Research code

Use [reference.py](reference.py) and [research_layers.py](research_layers.py) for the archived 4× single-LED path. The layer operations, spiral LED order, Fourier indexing, balanced sampler, amplitude L1 loss, Adam groups and learning-rate schedule come from the research code. The new entry point connects measurement generation to reconstruction and accepts local inputs. It omits machine-specific paths, debugger calls and intermediate cache writes.

The reference path was checked against the archived functions on both simulated measurements and a USAF target. With identical inputs and settings, both checks gave identical complex fields on the test system. This verifies code parity for those runs. The archive does not identify every setting behind each published data point.

### Install

Use Python 3.10+ and [PyTorch](https://pytorch.org/get-started/locally/) for your system. CUDA is recommended.

```bash
git clone https://github.com/Richen7418/Batch-FPM.git
cd Batch-FPM
python -m pip install -r requirements.txt
```

### Simulation

Supply an amplitude image and a phase image. Both are read as grayscale images, resized to 1024 × 1024 and converted to a complex field. The input phase is mapped to [−π/2, π/2]. The simulation generates 121 amplitude measurements of 256 × 256 pixels.

```bash
python reference.py --simulation amplitude.bmp phase.bmp --steps 100 --out outputs/simulation.npz
```

### USAF resolution target

Supply the original **unthresholded** 256 × 256 crops named `0.jpg` through `120.jpg` in acquisition order. This loader reconstructs the thresholded JPEG inputs in memory and applies the archived peak correction. The example uses 30 batch updates. Pass the object learning rate explicitly because the archived comparison driver also contains sequential settings.

```bash
python reference.py --usaf path/to/crops --object-lr 1e6 --steps 30 --out outputs/usaf.npz
```

Both commands save the complex `field`, batch `loss`, Fourier `centers`, `pupil` coefficients and `defocus_m`. The simulation also saves `truth`. The example commands give the settings used for the code checks. The original source images and acquisitions are excluded.

```python
import numpy as np

with np.load("outputs/simulation.npz", allow_pickle=False) as result:
    amplitude = np.abs(result["field"])
    phase_rad = np.angle(result["field"])
```

### Conventions that affect reproduction

| Setting | Archived parallel path |
| --- | --- |
| Optics | 470 nm, 2.4 µm camera pixels, 4×, NA 0.13 |
| Illumination | 11 × 11 LEDs, 5 mm pitch, 97 mm height, center first in spiral order |
| Indexing | Original rounding convention, first crop center (511, 511), pupil width 85 |
| Simulation | Seed 3407, flat initial pupil, zero defocus, grayscale amplitude units |
| Updates | 40 frames per step, one shuffle across all draws, separate real and imaginary Fourier parameters |
| Adam learning rates | Object 1e6 for simulation, pupil 1e5, defocus 1e-5 |
| Schedule | The original `StepLR` expression uses `121 / 40` and γ = 0.95. The interval is fractional. It produces no decay in the 100-update check. |

The paper describes bilinear initialization. The archived code uses OpenCV cubic interpolation and initializes both amplitude and phase from a low-resolution image. The simulation uses the center frame. The target loader reads frame 1 for initialization and starts the measurement stack at frame 0.

The archived Gaussian noise call uses `std=5`. Its helper multiplies standard normal samples by 0.1 times each frame's peak amplitude and clips to that frame's original range. This differs from interpreting the factor in the paper as a variance. The reference path follows the executable code here. It preserves the raw complex reconstruction before any display normalization.

## Standalone synthetic demo

The small example below is a separate tutorial. It uses analytic shapes, a different center convention, normalized amplitudes and a shorter optimization schedule. Use the research path above for comparisons with the paper.

[Input and ground truth](examples/synthetic/example.npz) · [Reconstruction and loss](examples/synthetic/result.npz) · [Full-size comparison](examples/synthetic/comparison.png)

![Ground truth on the left and Batch-FPM reconstruction on the right. Amplitude is shown above phase in radians.](examples/synthetic/comparison.png)

The demo reconstructs a 256 × 256 complex field from 121 synthetic 64 × 64 amplitude frames. Each row uses a shared color scale. Phase is the angle of the saved complex field in radians, with no offset correction. The rings are visible in the reconstruction, but the fine bars blur together and the smooth phase peak in the lower left is underestimated.

The bundled files come from the default CUDA demo with 121 updates, a batch size of 40 and seed 0. The simulated defocus is 1.2 µm and the pupil coefficient at index 4 is 0.12. All inputs are generated from analytic shapes. This example contains no microscope acquisitions.

### Run the small demo

```bash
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

### Reconstruct the bundled stack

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

### Small demo implementation notes

The demo isolates the single-LED reconstruction path from the research code. It uses batched tensor indexing for Fourier crops, a circular pupil with normalized Zernike phase, angular-spectrum propagation and an inverse FFT. Adam minimizes the mean absolute amplitude error. A bilinear upsample of the nearest on-axis frame initializes the object.

The sampler repeats the frame indices, trims the list to `steps × batch_size`, shuffles it once with the given seed and splits it into batches. Each step is one optimizer update. Counts differ by at most one across the run, and a batch can contain repeated indices. For equal counts, choose a total number of draws divisible by the frame count.

The demo uses explicit zero-based centers, masks evanescent frequencies before taking square roots and rounds the learning-rate decay interval up to a whole number of steps. Only the synthetic inputs and their reconstruction are included.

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
