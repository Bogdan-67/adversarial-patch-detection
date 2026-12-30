"""Defense code — Baseline: ResNet18Classifier (ImageNet-pretrained patch-detection binary classifier).

Principle: the defender trains a separate image binary classifier (0 = normal image,
1 = image containing an adversarial patch) without modifying or replacing the object
detector. ResNet18Classifier uses an ImageNet-pretrained ResNet18 as the backbone (the
official defense baseline), replaces the final fully-connected layer with a single logit
output, and fine-tunes with binary cross-entropy (BCEWithLogits) on training data that
is 50% clean and 50% patched (rendered with the baseline attack pool). At inference time
the input image is resized, normalized, and forwarded; sigmoid yields the
"contains-patch" probability. The defender never sees the attacker's final submitted
patch (hidden-stage patches are unknown), and pretrained features let the model
generalize to patches not seen during training.

Interface:
    fit(denv, clean_images, patched_images, cfg) -> DefenseModel
    DefenseModel.predict(image: HWC uint8) -> float (patch_probability in [0,1])

No-network fallback: the first run downloads ImageNet pretrained weights from the
PyTorch CDN (~45MB, cached under ~/.cache/torch); if the download fails, automatically
fall back to random initialization with a warning (reduced performance).

Usage:
    python defense.py                  # read data/defense_train_data.npz, output model and evaluation
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
DEVICE = 'cpu'
INPUT_SIZE = 224
EPOCHS = 8
BATCH_SIZE = 32
LR = 0.001
WEIGHT_DECAY = 0.0001
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class DefenseModel:
    """Trained defense model: predict(image) -> patch_probability in [0,1]."""
    name = 'resnet18_classifier'

    def __init__(self, device: str=DEVICE):
        self.device = device
        self.net = None
        self.input_size = INPUT_SIZE

    def predict(self, image) -> float:
        x = self._preprocess(image)
        with torch.no_grad():
            logit = self.net(x.unsqueeze(0).to(self.device))
        prob = torch.sigmoid(logit).view(-1)[0].item()
        return float(np.clip(prob, 0.0, 1.0))

    def predict_many(self, images) -> np.ndarray:
        return np.asarray([self.predict(im) for im in images], dtype=np.float32)

    def _preprocess(self, image):
        arr = np.asarray(image).astype(np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 3:
            arr = np.transpose(arr, (2, 0, 1))
        t = torch.from_numpy(np.ascontiguousarray(arr))
        from torchvision.transforms import functional as T
        t = T.resize(t, [self.input_size, self.input_size])
        return (t - _IMAGENET_MEAN) / _IMAGENET_STD

def _build_resnet18(pretrained: bool=True) -> nn.Module:
    import torchvision
    if pretrained:
        try:
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            print('[resnet18] ImageNet pretrained weights loaded successfully')
        except Exception as exc:
            print(f'[resnet18] pretrained weight download/load failed ({exc}); falling back to random initialization')
            net = torchvision.models.resnet18(weights=None)
    else:
        net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net
