<p align="center">
  <h1 align="center">One Loss for Thin Structures</h1>
</p>

<p align="center">
  <strong>Morpho-Kinematic Constraint Loss for Sparse Curvilinear Structure Segmentation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-2027-blue" alt="AAAI 2027"/>
  <img src="https://img.shields.io/badge/Python-3.9%2B-green" alt="Python 3.9+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-red" alt="PyTorch 2.1+"/>
  <img src="https://img.shields.io/badge/2D%20%2B%203D-supported-purple" alt="2D and 3D"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="MIT License"/>
</p>

## Overview

**MKC Loss** is a geometry-aware objective for segmenting sparse curvilinear and network-like structures such as vessels, airways, roads, rivers, leaf veins, and cracks. It converts binary-mask supervision into continuous geometric fields and jointly preserves connectivity, local caliber, and boundary regularity.

The loss combines the standard Dice and cross-entropy terms with two complementary constraints:

- **Spatially Adaptive Cross-Morphology Consistency (SACMC)** reweights skeleton supervision using local thickness, giving fine branches stronger protection.
- **Orthogonal Tangential Gradient Consistency (OTGC)** penalizes axial oscillation and implausible deformation along curvilinear structures.

Label-side geometry can be precomputed offline. MKC is backbone-agnostic, works for both 2D and 3D segmentation, and adds no inference-time computation.

## Method

<p align="center">
  <img src="assets/method_overview.png" alt="Overview of the MKC Loss" width="100%"/>
</p>

The total training objective is

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{Dice}} + \alpha\mathcal{L}_{\mathrm{CE}} + \gamma\mathcal{L}_{\mathrm{SACMC}} + \beta\mathcal{L}_{\mathrm{OTGC}}.
$$

The prediction-side **Continuous Distance Potential Field (CDPF)** provides differentiable boundary-aware geometry. The label-side **Continuous Thickness Map (CTM)** propagates medial-axis radii into the foreground and makes local structure caliber explicit.

## Benchmark Suite

We evaluate MKC on **15 tasks from 13 public datasets** across medical imaging, remote sensing, plant phenotyping, and industrial inspection.

<p align="center">
  <img src="assets/benchmark_suite.png" alt="Datasets used in the MKC benchmark" width="100%"/>
</p>

| Dimension | Tasks |
|---|---|
| 2D | DeepCrack, NCCD-PF, HALVS, RAVIR, FetReg2021, Global-Scale, RiverScope |
| 3D | ATM22, KiPA artery, KiPA vein, HiPaS artery, HiPaS vein, MSD Hepatic Vessel, SEG.A Aorta, SMILE-UHURA |

Dataset preparation, expected paths, split sizes, and patch settings are documented in [docs/DATASETS.md](docs/DATASETS.md).

## Qualitative Results

<p align="center">
  <img src="assets/qualitative_results.png" alt="Qualitative comparison on 2D and 3D tasks" width="100%"/>
</p>

MKC improves thin-branch continuity while reducing abnormal dilation, constriction, and jagged boundaries. The reported sensitivity variants correspond to the experiment records included in this repository:

| Variant | $\gamma$ (SACMC) | $\beta$ (OTGC) |
|---|---:|---:|
| MKC-S1 | 0.05 | 0.02 |
| MKC-S2 | 0.08 | 0.02 |
| MKC-S3 | 0.10 | 0.02 |
| MKC-S4 | 0.12 | 0.02 |

Representative improvements over Dice/CE include:

| Task | Metric | Dice/CE | MKC-S4 |
|---|---:|---:|---:|
| ATM22 | Dice | 0.8533 | **0.9472** |
| ATM22 | clDice | 0.8361 | **0.9315** |
| KiPA renal vein | Dice | 0.744 | **0.790** |
| SMILE-UHURA | Dice | 0.7926 | **0.8479** |

## Repository Structure

```text
MKC-Loss/
├── assets/                  # Figures used in this README
├── mkc_loss/                # Standalone 2D/3D MKC implementation
├── experiments/
│   ├── 2d/                 # Seven 2D benchmark projects
│   └── 3d/                 # Six 3D dataset projects (eight tasks)
├── docs/
│   ├── DATASETS.md          # Dataset layouts and benchmark settings
│   └── REPRODUCIBILITY.md   # End-to-end reproduction guide
├── tests/                   # Core loss smoke and gradient tests
├── environment.yml
├── requirements.txt
└── pyproject.toml
```

Each benchmark directory contains its own `configs/`, `splits/`, and `src/` folders. Raw data, preprocessed caches, checkpoints, and training outputs are intentionally excluded.

## Installation

```bash
git clone https://github.com/Wu-beining/MKC-Loss.git
cd MKC-Loss

conda env create -f environment.yml
conda activate mkc-loss
pip install -e .
```

For a CUDA build, install the PyTorch wheel matching your CUDA runtime before `pip install -e .`.

Verify the standalone implementation:

```bash
python -m mkc_loss
pytest -q
```

## Quick Start

```python
import torch
from mkc_loss import MKCLoss2D

logits = torch.randn(2, 2, 256, 256, requires_grad=True)
target = torch.zeros(2, 256, 256, dtype=torch.long)
target[:, 126:130, 32:224] = 1

criterion = MKCLoss2D(
    num_classes=2,
    alpha=1.0,
    gamma=0.05,
    beta=0.02,
    kernel_type="cauchy",
)

loss, statistics = criterion(logits, target)
loss.backward()
print(loss.item(), statistics)
```

`MKCLoss3D` uses the same API with logits shaped `[N, C, D, H, W]`. For large 3D volumes, use the included cache-precomputation scripts so skeleton and CTM construction is performed offline.

## Reproducing an Experiment

All dataset paths in YAML files use the `MKC_DATA_ROOT` environment variable:

```bash
export MKC_DATA_ROOT=/absolute/path/to/datasets
```

Example: DeepCrack 2D training

```bash
cd experiments/2d/deepcrack
python src/train.py \
  --config configs/formal_deepcrack_unet_mkc_g0.05_b0.02.yaml
```

Example: ATM22 3D training

```bash
cd experiments/3d/atm22
python src/precompute_mkc_cache.py \
  --config configs/formal_atm_unet3d_mkc_g0.05_b0.02.yaml
python src/train.py \
  --config configs/formal_atm_unet3d_mkc_g0.05_b0.02.yaml \
  --fold 0
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the common workflow, evaluation commands, and reproducibility notes.

## Citation

The BibTeX entry will be added after the paper becomes publicly available. If this repository is useful to your research, please cite the paper title above and link to this repository in the meantime.

## License and Acknowledgements

This project is released under the [MIT License](LICENSE). Comparative loss implementations retain their upstream attribution; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
