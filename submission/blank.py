from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNet18Classifier:
    name = "resnet18_classifier"

    def __init__(self, epochs=8, batch_size=32, lr=1.0, weight_decay=1e-4,
                 input_size=224, seed=42, **kwargs):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.input_size = input_size
        self.seed = seed

    def encode(self, net, images):
        model = DefenseModel(device=DEVICE)
        model.input_size = self.input_size
        encoder = nn.Sequential(*list(net.children())[:-1]).eval()
        vectors = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch = torch.stack([model._preprocess(image)
                                     for image in images[start:start + self.batch_size]])
                vectors.append(encoder(batch.to(DEVICE)).flatten(1))
        return torch.cat(vectors)

    def train_head(self, net, clean, patched, clean_strength=1.0):
        head = deepcopy(net.fc)
        with torch.no_grad():
            clean_reference = net.fc(clean).flatten()
            patch_reference = net.fc(patched).flatten()
            clean_weight = 1.0 + 4.0 * torch.sigmoid(clean_reference)
            patch_weight = 1.0 + 4.0 * torch.sigmoid(-patch_reference)
            patch_floor = patch_reference.clamp(1.0, 3.0)
        optimizer = torch.optim.LBFGS(head.parameters(), lr=self.lr,
                                      max_iter=max(16, 5 * self.epochs),
                                      line_search_fn="strong_wolfe")

        def loss_and_gradient():
            optimizer.zero_grad()
            clean_scores = head(clean).flatten()
            patch_scores = head(patched).flatten()
            clean_loss = (clean_weight * F.softplus(clean_scores + 0.5)).mean()
            patch_loss = (patch_weight * F.softplus(patch_floor - patch_scores)).mean()
            stable = F.smooth_l1_loss(clean_scores, clean_reference)
            stable = stable + F.smooth_l1_loss(patch_scores, patch_reference)
            loss = 0.5 * (clean_strength * clean_loss + patch_loss) + 0.6 * stable
            loss = loss + self.weight_decay * (head.weight - net.fc.weight.detach()).square().sum()
            loss.backward()
            return loss

        optimizer.step(loss_and_gradient)
        return head.eval()

    def fit(self, denv, clean_images, patched_images, cfg=None):
        if not len(clean_images) or not len(patched_images):
            raise ValueError("Both clean and patched training images are required")
        torch.manual_seed(self.seed)
        config = cfg or {}
        state = config.get("initial_state_dict")
        net = _build_resnet18(pretrained=state is None).to(DEVICE).eval()
        if state is not None:
            net.load_state_dict(state, strict=True)
        net.fc = self.train_head(net, self.encode(net, clean_images), self.encode(net, patched_images),
                                 config.get("clean_strength", 1.0))
        model = DefenseModel(device=DEVICE)
        model.net = net
        model.input_size = self.input_size
        return model
