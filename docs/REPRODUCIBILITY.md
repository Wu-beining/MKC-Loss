# Reproducibility Guide

## 1. Install the environment

```bash
conda env create -f environment.yml
conda activate mkc-loss
pip install -e .
```

Install a CUDA-specific PyTorch build first if the default package does not match your system.

## 2. Configure datasets

```bash
export MKC_DATA_ROOT=/absolute/path/to/datasets
```

Config loaders expand this variable at runtime. Dataset-specific layouts are listed in `docs/DATASETS.md`; fixed split files are bundled with each benchmark.

## 3. Run 2D experiments

Use the same pattern for every project under `experiments/2d`:

```bash
cd experiments/2d/global_scale
python src/train.py \
  --config configs/global_scale_mkc.yaml \
  --fold 0
```

For single-split datasets such as DeepCrack, omit `--fold`. Checkpoints, CSV logs, and final summaries are written under the configured `log.out_dir` (normally `outputs/`).

## 4. Run 3D experiments

Precompute label-side skeleton and CTM fields before long 3D runs:

```bash
cd experiments/3d/atm22
python src/precompute_mkc_cache.py --config configs/atm_mkc.yaml
python src/train.py --config configs/atm_mkc.yaml --fold 0
```

Repeat folds 0–4 for cross-validation tasks. The training code uses AdamW, cosine learning-rate decay, mixed precision, and the warm-up/ramp schedule specified in each YAML.

## 5. Evaluate

The common evaluation pattern is:

```bash
python src/test.py \
  --config configs/atm_mkc.yaml \
  --ckpt outputs/<experiment>/best.pth \
  --fold 0
```

Exact command-line options vary slightly between the dataset projects; run `python src/train.py --help` or `python src/test.py --help` inside that project for the authoritative interface.

## 6. Reproducibility controls

- All provided split files use seed 42.
- Training uses deterministic seeding where supported by the selected CUDA kernels.
- Model selection rules and evaluation cadence are stored in YAML.
- 2D models use a five-level U-Net with base width 32 unless the selected backbone config says otherwise.
- 3D models use a five-level U-Net with InstanceNorm; the hepatic and SEG.A configurations use the memory-adjusted width recorded in their YAML files.
- MKC adds no parameters and does not modify inference.

The four sensitivity settings used for the reported experiments are S1
(`gamma=0.05`, `beta=0.02`), S2 (`gamma=0.08`, `beta=0.02`), S3
(`gamma=0.10`, `beta=0.02`), and S4 (`gamma=0.12`, `beta=0.02`). Their formal
YAML files retain the corresponding values in each benchmark directory.

Small numeric differences can arise from GPU model, CUDA/cuDNN version, mixed precision, and nondeterministic interpolation or reduction kernels. Report the exact environment and hardware alongside reproduced results.
