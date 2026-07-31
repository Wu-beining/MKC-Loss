<p align="center">
  <img src="assets/mkc_banner.svg" alt="MKC-Loss — geometric supervision beyond pixel overlap" width="100%"/>
</p>

<h1 align="center">MKC-Loss</h1>

<p align="center">
  <strong>Morpho-Kinematic Constraint Loss for Sparse Curvilinear Structure Segmentation</strong>
</p>

<p align="center">
  A plug-and-play geometric loss that preserves connectivity, local caliber,<br/>
  and boundary regularity for thin structures across domains.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-Under%20Review-blue" alt="Paper under review"/>
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.1+"/>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+"/>
  <img src="https://img.shields.io/badge/2D%20%2B%203D-supported-6C63FF" alt="2D and 3D"/>
  <img src="https://img.shields.io/badge/Inference%20overhead-zero-16A085" alt="Zero inference overhead"/>
  <a href="https://github.com/Wu-beining/MKC-Loss/actions/workflows/tests.yml"><img src="https://github.com/Wu-beining/MKC-Loss/actions/workflows/tests.yml/badge.svg" alt="Tests"/></a>
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="MIT License"/>
</p>

<p align="center">
  <a href="#quick-usage"><strong>Quick usage</strong></a> ·
  <a href="#benchmark-suite"><strong>Benchmarks</strong></a> ·
  <a href="docs/DATASETS.md"><strong>Datasets</strong></a> ·
  <a href="docs/REPRODUCIBILITY.md"><strong>Reproducibility</strong></a>
</p>

<p align="center">
  <img src="assets/method_overview.png" alt="Overview of the MKC-Loss method" width="100%"/>
</p>

## Why MKC?

Thin structures are everywhere: **vessels, airways, roads, rivers, cracks, and leaf veins**. They occupy only a small fraction of an image, yet a single missing branch can change the meaning of the entire prediction.

Conventional region-based losses such as Dice and cross-entropy mainly optimize pixel overlap. They often struggle to preserve:

- ✅ long-range connectivity;
- ✅ fine and low-contrast branches;
- ✅ consistent local thickness;
- ✅ smooth geometric evolution along a structure.

> **MKC introduces geometric supervision beyond pixel overlap.**

## From Pixel Similarity to Geometric Consistency

MKC converts mask supervision into continuous geometric fields and optimizes three complementary geometric views:

| Component | Role |
|---|---|
| **Continuous Distance Potential Field (CDPF)** | Converts prediction probabilities into a differentiable, boundary-aware geometric field. |
| **Continuous Thickness Map (CTM)** | Encodes local caliber through skeleton-aware medial-axis radii. |
| **Morpho-Kinematic Constraints** | Protects fine branches and suppresses implausible axial deformation. |

The complete objective is

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{Dice}} + \alpha\mathcal{L}_{\mathrm{CE}} + \gamma\mathcal{L}_{\mathrm{SACMC}} + \beta\mathcal{L}_{\mathrm{OTGC}}.
$$

- **Spatially Adaptive Cross-Morphology Consistency (SACMC)** uses local thickness to strengthen supervision on delicate branches.
- **Orthogonal Tangential Gradient Consistency (OTGC)** encourages smooth evolution along curvilinear structures.

Label-side skeleton and thickness fields can be precomputed offline. MKC changes training supervision only and adds no parameters or operations at inference time.

## Highlights

| | |
|---|---|
| **🌐 Universal**<br/>One loss for 2D and 3D sparse structures across medical imaging, remote sensing, plant phenotyping, and industrial inspection. | **🔌 Plug-and-play**<br/>Compatible with existing segmentation architectures and usable as a drop-in PyTorch loss. |
| **⚡ Zero inference overhead**<br/>All geometric constraints are applied during training; the deployed network remains unchanged. | **🧪 Broad validation**<br/>Evaluated on 13 public datasets and 15 task-specific benchmarks. |

## Benchmark Suite

<table>
  <tr>
    <td align="center"><strong>13</strong><br/>public datasets</td>
    <td align="center"><strong>15</strong><br/>segmentation tasks</td>
    <td align="center"><strong>2D + 3D</strong><br/>unified formulation</td>
    <td align="center"><strong>4</strong><br/>application domains</td>
  </tr>
</table>

<p align="center">
  <img src="assets/benchmark_suite.png" alt="MKC benchmark suite across 13 public datasets" width="100%"/>
</p>

| Domain | Benchmarks |
|---|---|
| **Medical imaging** | RAVIR, FetReg2021, ATM22, KiPA artery/vein, HiPaS artery/vein, MSD Hepatic Vessel, SEG.A Aorta, SMILE-UHURA |
| **Remote sensing** | Global-Scale roads, RiverScope |
| **Industrial inspection** | DeepCrack, NCCD-PF |
| **Plant phenotyping** | HALVS leaf veins |

Detailed acquisition sources, split protocols, expected layouts, and patch settings are provided in [docs/DATASETS.md](docs/DATASETS.md).

## Representative Improvements

| Dataset | Metric | Dice/CE | MKC-S4 |
|---|---:|---:|---:|
| ATM22 | Dice ↑ | 0.8533 | **0.9472** |
| ATM22 | clDice ↑ | 0.8361 | **0.9315** |
| KiPA renal vein | Dice ↑ | 0.744 | **0.790** |
| SMILE-UHURA | Dice ↑ | 0.7926 | **0.8479** |

> MKC consistently improves thin-branch preservation while reducing topology-breaking artifacts.

<p align="center">
  <img src="assets/qualitative_results.png" alt="Qualitative comparison on representative 2D and 3D benchmarks" width="100%"/>
</p>

<details>
<summary><strong>Reported sensitivity variants</strong></summary>

| Variant | $\gamma$ (SACMC) | $\beta$ (OTGC) |
|---|---:|---:|
| MKC-S1 | 0.05 | 0.02 |
| MKC-S2 | 0.08 | 0.02 |
| MKC-S3 | 0.10 | 0.02 |
| MKC-S4 | 0.12 | 0.02 |

</details>

## Installation

```bash
git clone https://github.com/Wu-beining/MKC-Loss.git
cd MKC-Loss

conda create -n mkc python=3.9 -y
conda activate mkc
pip install -e .
```

Install a [PyTorch build](https://pytorch.org/get-started/locally/) matching your CUDA runtime before the final command when GPU acceleration is required. A complete environment is also available in [`environment.yml`](environment.yml).

Verify the installation:

```bash
python -m mkc_loss
```

For development and unit tests:

```bash
pip install -e ".[test]"
pytest -q
```

## Quick Usage

Adding MKC to an existing training loop requires only the loss import, construction, and call:

```python
from mkc_loss import MKCLoss2D

criterion = MKCLoss2D(num_classes=2, gamma=0.05, beta=0.02)
loss, stats = criterion(logits, target)
loss.backward()
```

For volumetric segmentation, replace `MKCLoss2D` with `MKCLoss3D`; the rest of the API is unchanged.

## Supported APIs

```text
MKCLoss
├── MKCLoss2D
└── MKCLoss3D
```

| API | Logits | Target |
|---|---|---|
| `MKCLoss2D` | `[N, C, H, W]` | `[N, H, W]` or `[N, 1, H, W]` |
| `MKCLoss3D` | `[N, C, D, H, W]` | `[N, D, H, W]` or `[N, 1, D, H, W]` |

Both APIs support binary or multi-class logits, optional class weights, background exclusion, configurable CDPF kernels, and cached label-side geometry. See [`mkc_loss/loss.py`](mkc_loss/loss.py) for the complete constructor interface.

## Reproducibility

This repository includes:

- ✅ dataset protocols and fixed case-level splits;
- ✅ training configurations for all reported tasks;
- ✅ training, inference, and evaluation code;
- ✅ standalone 2D and 3D unit tests;
- ✅ forward, backward, and gradient checks in CI;
- ✅ data-independent installation and smoke tests.

Dataset paths are configured through one environment variable:

```bash
export MKC_DATA_ROOT=/absolute/path/to/datasets
```

Example 2D run:

```bash
cd experiments/2d/deepcrack
python src/train.py \
  --config configs/formal_deepcrack_unet_mkc_g0.05_b0.02.yaml
```

Example 3D run with offline geometry caching:

```bash
cd experiments/3d/atm22
python src/precompute_mkc_cache.py \
  --config configs/formal_atm_unet3d_mkc_g0.05_b0.02.yaml
python src/train.py \
  --config configs/formal_atm_unet3d_mkc_g0.05_b0.02.yaml \
  --fold 0
```

See the full [reproducibility guide](docs/REPRODUCIBILITY.md) for cross-validation, evaluation, hardware-sensitive behavior, and configuration details.

## Repository Structure

```text
MKC-Loss/
├── mkc_loss/                # Standalone 2D/3D MKC implementation
├── experiments/
│   ├── 2d/                 # Seven 2D benchmark projects
│   └── 3d/                 # Six datasets, eight 3D tasks
├── assets/                  # Project identity and paper figures
├── docs/                    # Dataset and reproducibility guides
├── tests/                   # Core loss and gradient tests
├── environment.yml
└── pyproject.toml
```

Raw data, preprocessed caches, checkpoints, and training outputs are intentionally excluded from version control.

## Citation

If MKC-Loss is useful for your research, please cite the paper after it becomes publicly available. The complete BibTeX entry will be added after publication.

## License and Acknowledgements

This project is released under the [MIT License](LICENSE). Comparative loss implementations retain their upstream attribution; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
