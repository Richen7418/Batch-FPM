# Batch-FPM

Official PyTorch implementation of [**Batch-FPM: Random Batch-Update Multi-Parameter Physical Fourier Ptychography Neural Network**](https://doi.org/10.1109/TCI.2025.3574887).

Ruiqing Sun, Delong Yang, Yiyan Su, Qun Hao and Shaohui Zhang<br>
*IEEE Transactions on Computational Imaging*, vol. 11, pp. 864–871, 2025 · [IEEE Xplore](https://ieeexplore.ieee.org/document/11017700)

Batch-FPM reconstructs a complex field from low-resolution images acquired under different LED illuminations. Each update processes a random batch of measurements in parallel to jointly estimate the object spectrum, ten Zernike pupil coefficients and the defocus distance.

[Quick start](#quick-start) · [USAF dataset](data/usaf) · [Simulation](#simulation) · [Citation](#citation)

## Reconstruction results

### Simulation

![Ground truth and Batch-FPM reconstruction of amplitude and wrapped phase](figures/simulation.png)

Ground truth (left) and reconstruction after 100 batch updates (right). The simulation uses Cameraman for amplitude and the West Concord orthophoto for phase. Each row shares a grayscale range.

### USAF resolution target

![Reconstructed USAF target and enlarged detail of groups 8 and 9](figures/usaf.png)

Reconstructed amplitude after 30 batch updates using the [included measurements](data/usaf). The right panel shows the marked 480 × 480 region at the same grayscale limits.

## Quick start

Run the USAF example directly from the repository. For GPU acceleration, install [PyTorch](https://pytorch.org/get-started/locally/) for your CUDA environment first.

```bash
git clone https://github.com/Richen7418/Batch-FPM.git
cd Batch-FPM
python -m pip install -r requirements.txt
python reference.py --usaf data/usaf --object-lr 1e6 --steps 30 --out outputs/usaf.npz
```

[reference.py](reference.py) selects CUDA when available. Add `--device cpu` to run on CPU. Run `python -m unittest -v` to check LED ordering and a simulation update.

### USAF dataset

The [data/usaf](data/usaf) directory contains the 121 cropped inputs used to generate the USAF result above. Each file is a 256 × 256, 8-bit grayscale JPEG for one LED. Filenames `0.jpg` through `120.jpg` follow the spiral acquisition order, starting at the center LED. Keep the original numbering. The loader applies a 10th-percentile threshold and per-frame peak correction. Full-resolution camera files are not included.

| Optical parameter | Value |
| --- | --- |
| Wavelength | 470 nm |
| Objective | 4×, NA 0.13 |
| Sensor pixel pitch | 2.4 µm |
| LED array | 11 × 11, 5 mm pitch |
| LED-to-sample distance | 97 mm |
| Reconstructed field | 1024 × 1024 pixels |

### Run a simulation

Supply your own amplitude and phase images. The loader resizes both to 1024 × 1024 pixels using bicubic interpolation and maps the phase to [−π/2, π/2]. It simulates 121 low-resolution frames with Gaussian noise scaled to 10% of each frame’s peak amplitude.

```bash
python reference.py --simulation amplitude.bmp phase.bmp --steps 100 --out outputs/simulation.npz
```

### Inspect the output

Both commands save the complex `field`, batch `loss`, Fourier `centers`, `pupil` coefficients and `defocus_m`. The simulation also saves `truth`.

```python
import numpy as np

with np.load("outputs/usaf.npz", allow_pickle=False) as result:
    amplitude = np.abs(result["field"])
    phase_rad = np.angle(result["field"])
```

To generate a figure from the USAF reconstruction, run

```bash
python -m pip install "matplotlib>=3.6"
python plot_results.py --usaf outputs/usaf.npz --out plots
```

For the simulation figure, use `python plot_results.py --simulation outputs/simulation.npz --out plots`.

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
