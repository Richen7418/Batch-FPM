# Batch-FPM

Official PyTorch implementation of [**Batch-FPM: Random Batch-Update Multi-Parameter Physical Fourier Ptychography Neural Network**](https://doi.org/10.1109/TCI.2025.3574887).

Ruiqing Sun, Delong Yang, Yiyan Su, Qun Hao and Shaohui Zhang<br>
*IEEE Transactions on Computational Imaging*, vol. 11, pp. 864–871, 2025 · [IEEE Xplore](https://ieeexplore.ieee.org/document/11017700)

Batch-FPM reconstructs a complex object from a stack of low-resolution images acquired under different LED illuminations. Each update fits a random batch of measurements in parallel. The object spectrum, ten Zernike pupil coefficients and defocus distance are optimized jointly.

## Reconstruction results

These figures show **new runs of the archived 4× single-LED implementation** using the study inputs. The [paper](https://doi.org/10.1109/TCI.2025.3574887) reports the original experiments in Sections III-A and III-B. The archive does not preserve every setting for each point on the published curves. The update counts and results below refer to the reruns.

### Simulation · 100 batch updates

![Simulation ground truth and Batch-FPM reconstruction. Amplitude is shown above wrapped phase in radians.](figures/simulation.png)

The simulation uses the Cameraman amplitude and West Concord orthophoto phase inputs from the study (Figs. 3–4). Each row shares one grayscale range across both columns. Amplitude spans 0–255 and wrapped phase spans −π to π radians. The phase estimate is visibly noisier in low-amplitude regions.

### USAF resolution target · 30 batch updates

![Reconstructed USAF amplitude with a box around groups 8 and 9 and an enlarged view of that region.](figures/usaf.png)

This rerun uses 121 measured frames from the USAF experiment described in Section III-B (Figs. 5–6). The right panel enlarges the marked 480 × 480 region of the same amplitude reconstruction. Both panels use the same grayscale limits. The target has no measured phase ground truth.

## Run the code

[reference.py](reference.py) connects the archived measurement and reconstruction routines. [research_layers.py](research_layers.py) contains the optical layers, sampler and parallel optimization loop. Machine-specific paths, interactive breakpoints and intermediate cache writes have been removed.

The repository includes the rendered figures. The source images and microscope acquisitions are not bundled. You can run the tests without supplying any data.

```bash
git clone https://github.com/Richen7418/Batch-FPM.git
cd Batch-FPM
python -m pip install -r requirements.txt
python -m unittest -v
```

For GPU use, install [PyTorch](https://pytorch.org/get-started/locally/) for your CUDA environment first. The entry point selects CUDA when available and accepts `--device cpu`.

### Simulated measurements

Supply two grayscale images for amplitude and phase. The loader resizes them to 1024 × 1024 pixels and maps the input phase to [−π/2, π/2]. It simulates 121 noisy amplitude frames of 256 × 256 pixels.

```bash
python reference.py --simulation amplitude.bmp phase.bmp --steps 100 --out outputs/simulation.npz
```

### Measured USAF frames

Supply a directory of unthresholded 256 × 256 JPEG crops named `0.jpg` through `120.jpg` in the original spiral acquisition order. The loader rebuilds the thresholded JPEGs in memory using the 10th-percentile threshold from the preprocessing script, then applies per-frame peak correction. The archived comparison driver retained sequential settings, so the parallel object learning rate is an explicit argument.

```bash
python reference.py --usaf path/to/crops --object-lr 1e6 --steps 30 --out outputs/usaf.npz
```

### Inspect and plot the results

Both commands save the complex `field`, batch `loss`, Fourier `centers`, `pupil` coefficients and `defocus_m`. The simulation also saves `truth`.

```python
import numpy as np

with np.load("outputs/simulation.npz", allow_pickle=False) as result:
    amplitude = np.abs(result["field"])
    phase_rad = np.angle(result["field"])
```

[plot_results.py](plot_results.py) renders the figures directly from these arrays. Either input can be omitted to plot one result.

```bash
python -m pip install "matplotlib>=3.6"
python plot_results.py --simulation outputs/simulation.npz --usaf outputs/usaf.npz --out plots
```

## Reproduction notes

| Parameter | Settings used for the figures above |
| --- | --- |
| Optics | 470 nm illumination, 2.4 µm sensor pitch, 4× objective, NA 0.13 |
| Illumination | 11 × 11 LEDs, 5 mm pitch, 97 mm height, center first in spiral order |
| Fourier indexing | First crop center (511, 511) under the archived rounding convention, pupil width 85 pixels |
| Random seed | 3407 for simulation, 1111 for USAF |
| Optimization | Adam, amplitude L1 loss, 40 measurements per update, one shuffle across all draws |
| Learning rates | 1e6 for both object spectrum components, 1e5 for the pupil, 1e−5 for defocus |
| Schedule | The original `StepLR` uses a fractional interval of `121 / 40` and γ = 0.95. No decay occurred in these runs. |

**Initialization.** Section II-C describes bilinear interpolation. The archived code uses OpenCV cubic interpolation for both amplitude and phase initialization. Simulation starts from the center frame. The USAF loader initializes from frame 1 and reads measurements starting at frame 0.

**Noise.** Section III-A describes the noise factor in terms of variance. The archived helper with `std=5` uses a Gaussian standard deviation of 0.1 times each frame's peak amplitude and clips to that frame's original range. The simulation follows this code path. After JPEG encoding and decoding, the 121 simulated frames matched the archived measurement previews pixel for pixel. Reconstruction uses the floating-point measurements before JPEG encoding.

**Verification.** For both runs shown here, the public entry point and the original functions returned identical complex fields with matching inputs and settings on the same hardware. This check establishes agreement with the archived code for those runs. Historical reconstructions and timing curves can differ.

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
