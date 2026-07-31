# Datasets and Protocols

Raw datasets are not redistributed by this repository. Download each dataset from its original provider and comply with its license and terms of use. Set `MKC_DATA_ROOT` to the parent directory used by the YAML configs.

## Benchmark summary

| Dimension | Dataset / task | Split used in the paper | Input or patch size | Batch size |
|---|---|---:|---:|---:|
| 2D | DeepCrack | 474 train / 53 validation | 384 × 544 | 8 |
| 2D | Global-Scale roads | 5-fold, about 3,544 train / 886 validation | 512 × 512 | 8 |
| 2D | HALVS leaf veins | 144 train / 6 validation | 512 × 512 | 4 |
| 2D | NCCD-PF cracks | 5-fold on 715 non-empty masks | 224 × 224 | 32 |
| 2D | RAVIR arteries and veins | 20 train / 3 validation | 256 × 256 patches | 16 |
| 2D | RiverScope | grouped 5-fold, 916 train / 229 validation | 512 × 512, 4 channels | 8 |
| 2D | FetReg2021 vessels | grouped 5-fold, about 2,152 train / 492 validation | 512 × 512 | 8 |
| 3D | ATM22 airways | 5-fold, 224 train / 56 validation | 160 × 160 × 128 | 1 |
| 3D | KiPA artery / vein | 5-fold, 42 train / 14 validation per task | 128 × 128 × 96 | 2 |
| 3D | HiPaS artery / vein | 225 train / 25 validation | 96 × 96 × 96 | 4 |
| 3D | MSD Hepatic Vessel | 5-fold, about 243 train / 61 validation | 48 × 192 × 192 | 2 |
| 3D | SEG.A Aorta | 5-fold, about 45 train / 11 validation | 64 × 160 × 160 | 2 |
| 3D | SMILE-UHURA | 6 train / 2 validation / 2 test | 160 × 224 × 96 | 1 |

The checked-in JSON files under each experiment's `splits/` directory preserve the case-level partitions. No image, annotation, or patient data is included.

## Expected roots

The current configurations expect the following locations relative to `MKC_DATA_ROOT`:

```text
$MKC_DATA_ROOT/
├── RS/DeepCrack
├── RS/Global-Scale
├── NCCP-PF-Dataset_for_semantic_segmentation
├── plant/HALVS_DATASET_with_annotation
├── medical/RAVIR Dataset/train
├── FetReg2021_dataset
├── RiverScope_dataset
├── medical/ATM2022
├── medical/KiPA2022
├── medical/HiPas_nnUNet
├── HepaticVessel
├── medical/SEG_A
└── medical/smile_uhura
```

If your downloaded dataset uses another layout, edit only the `dataset` block in the corresponding YAML. Do not regenerate a split unless you intentionally want a different protocol.

## Preprocessing

- 2D experiments use the resize/crop, foreground sampling, normalization, and augmentation options stored in each YAML file.
- 3D CT experiments use clipping and z-score normalization. Patch sizes follow `[D, H, W]` in the configs.
- Anisotropic 3D tasks use physical spacing when computing distance-based supervision and boundary metrics.
- CTM and skeleton targets may be cached with each project's `src/precompute_mkc_cache.py`.
