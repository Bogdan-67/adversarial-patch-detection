# Adversarial Patch Detection

A CPU-compatible defense for the D05 adversarial-patch benchmark. The project trains and evaluates a binary image classifier that predicts whether an image is clean (`0`) or contains an adversarial patch (`1`). It does not modify the target object detector.

The submitted defense uses an ImageNet-pretrained ResNet18 with its final fully connected layer replaced by a single logit. Training combines benchmark images, gradient-based patches, synthetic noise and structural textures, free-form paste augmentation, and hard negative examples. The evaluation script follows the platform's model-loading contract and reports false-positive rate (FPR), true-positive rate (TPR), balanced accuracy, AUROC, and the benchmark score.

## Repository layout

```text
backend/code/          Course benchmark data loading and patch rendering
patches/               Local gradient, evasive, and teacher-like patch arrays
student/
  blank_extended.py    Training-only classifier and augmentations
  train.py             From-scratch training and checkpoint export
  eval.py              Local evaluation using the platform inference path
submission/
  blank.py             Platform interface and final-head refinement
  model.pt             Ready-to-use submitted checkpoint
  report.json          Historical development and regression measurements
weights/               Local ImageNet ResNet18 initialization
judge_runtime.py       Loader that combines the submission with the backend
requirements.txt       Pinned CPU dependencies
```

## Environment setup

Python 3.10–3.12 is required by the pinned dependency versions; Python 3.12 is recommended. Run all commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements use the CPU builds of PyTorch and torchvision. No CUDA installation is required.

## Evaluate the included model

This command loads `submission/model.pt` with `strict=True`, renders each patch family with the official benchmark renderer, and evaluates the resulting images:

```bash
python student/eval.py \
  --patch gradient=patches/grad_patches.npz \
  --patch evasive_r1=patches/evasive_r1.npz \
  --patch evasive_r2=patches/evasive_r2.npz \
  --patch teacher=patches/teacher_like_patch.npy
```

By default, evaluation uses the annotated images from the local `defense_val` split. The platform's hidden test set is not included, so these local results must not be presented as hidden-test scores.

Verified with Python 3.12.13 and PyTorch 2.5.1+cpu:

| Patch family | Patches | TPR | Balanced accuracy | AUROC | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient | 60 | 1.000 | 0.983 | 1.000 | 98.8 |
| Evasive R1 | 15 | 1.000 | 0.983 | 1.000 | 98.8 |
| Evasive R2 | 8 | 1.000 | 0.983 | 1.000 | 98.8 |
| Teacher-like | 1 | 1.000 | 0.983 | 1.000 | 98.8 |

All four runs share the same 60 clean images, with FPR = 0.033 and mean predicted clean-image patch probability = 0.044.

Useful options:

- `--model PATH` selects another exported checkpoint.
- `--seed N` changes the deterministic patch-rendering seed.
- `--bench PATH --split NAME` evaluates another benchmark archive with the expected split layout.

## Train from scratch

```bash
mkdir -p artifacts
python student/train.py \
  --grad-patches patches/grad_patches_all.npz \
  --pretrained weights/resnet18_imagenet.pth \
  --epochs 10 \
  --holdout 10 \
  --out artifacts/model.pt
```

`--holdout 10` reserves the last ten gradient patches for validation and excludes them from training. Set `--holdout 0` to disable this check. If `--pretrained` is omitted, torchvision attempts to download the ImageNet weights.

Evaluate the newly exported checkpoint by adding `--model artifacts/model.pt` to the evaluation command. Use a separate output path as shown above to avoid overwriting the submitted model.

### Training data and augmentations

Each epoch balances clean and patched examples:

- 45% of rendered positives use gradient-based patches;
- 20% use noise-like textures;
- 25% use structural textures such as solid colors, gradients, blobs, checkerboards, and stripes;
- the remaining positives use free-form paste augmentation with varying position, scale, and rotation.

Fifteen percent of clean examples receive a crop from another natural image as a hard negative. Optimization uses AdamW, binary cross-entropy with logits, OneCycleLR, horizontal flips, and brightness/contrast augmentation.

## Platform submission

Upload these two files together:

```text
submission/blank.py
submission/model.pt
```

These two files form the complete deployable solution. The `student/` directory contains local training and evaluation tools.

The checkpoint uses the `state-dict-v1` container and a ResNet18 architecture with one output logit. The platform loads it using `_build_resnet18(pretrained=False)` and `strict=True`; it does not call `fit`.

## Reproducibility and scope

The included training script reproduces the base training pipeline, but not the exact bytes of `submission/model.pt`. The final checkpoint underwent an additional historical head-refinement stage whose complete intermediate artifacts are unavailable. The ready-to-use checkpoint and the base training workflow are therefore provided as separate, explicitly identified deliverables.

`submission/report.json` contains historical local development measurements. The current README evaluation command is the authoritative way to recheck the included checkpoint in this cleaned repository. No malicious code, backdoor, network exfiltration, or hidden-test access is part of this project.
