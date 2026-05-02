# Dataset Guide

Datasets are required for training and evaluation, but they should not be committed to Git. Most deepfake datasets have license, privacy, and size constraints, so this repository keeps dataset files local.

## Expected Structure

```text
dataset/
├── celebdf/
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── val/
│   │   ├── real/
│   │   └── fake/
│   └── test/
│       ├── real/
│       └── fake/
└── faceforensics/
    ├── train/
    │   ├── real/
    │   └── fake/
    ├── val/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/
```

## Supported Sources

The current configuration references:

- Celeb-DF style real/fake splits.
- FaceForensics++ style real/fake splits.

If your local folder layout is different, update `config.py`.

## Reproducibility Notes

Document the final training setup here before publishing results:

- Dataset versions and download sources.
- Split ratios and whether identities overlap between splits.
- Number of real and fake videos in train/validation/test.
- Compression level or codec settings.
- Any excluded or corrupted files.
- Random seed and hardware used for training.

## Ethics and Compliance

Use datasets according to their licenses and terms. Avoid committing raw videos, extracted faces, or personally identifiable content. If you share examples in the README, use permission-safe media or synthetic/demo material.
