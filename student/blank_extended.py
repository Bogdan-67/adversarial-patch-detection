from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# ============================ D05 · defense submission ============================
# Provided by defense-backend.py: DEVICE, INPUT_SIZE, _IMAGENET_MEAN/_STD, _build_resnet18, DefenseModel
# The server only loads model.pt (_build_resnet18(pretrained=False) + strict=True); fit() is not called there.
#
# Defense idea (trained locally, student/train_d05.py):
#   positives = clean images + patches rendered by the official renderer (apply_patch, inside the bbox):
#       * a set of gradient patches (GradientPatchAttack, various seed / init / TV / lr / iters)
#       * synthetic noise patches (various textures)
#       * structural patches (flat / gradient / blobs / checkerboard / stripes) — on an object they also count as an "attack"
#       * a small fraction of free-form pasting (random position/scale/rotation) — in case of a different renderer
#   negatives = clean images plus a few hard negatives (a crop of another natural image pasted in)
#   ImageNet-pretrained ResNet18, fc -> 1 logit, BCEWithLogits, AdamW + cosine, flip/brightness.
# ==============================================================================


def _to_input_tensor(images, input_size: int) -> torch.Tensor:
    """list[HWC uint8] -> (N,3,S,S) float32; same preprocessing as DefenseModel._preprocess."""
    from torchvision.transforms import functional as T
    arr = np.stack([np.asarray(im) for im in images]).astype(np.float32) / 255.0
    if arr.ndim == 3:
        arr = np.stack([arr] * 3, axis=-1)
    arr = np.transpose(arr[..., :3], (0, 3, 1, 2))
    t = torch.from_numpy(np.ascontiguousarray(arr))
    t = T.resize(t, [input_size, input_size])
    return (t - _IMAGENET_MEAN) / _IMAGENET_STD


def _noise_patch(rng, p: int = 32) -> np.ndarray:
    """Noise-like texture (3,p,p) float32 [0,1] — a surrogate "unnatural" patch."""
    import torch.nn.functional as F
    kind = int(rng.integers(0, 6))
    if kind == 0:
        a = rng.random((3, p, p))
    elif kind == 1:
        c = int(rng.integers(4, 17))
        a = F.interpolate(torch.from_numpy(rng.random((1, 3, c, c))).float(),
                          size=(p, p), mode="nearest")[0].numpy()
    elif kind == 2:
        m = (rng.random((3, p, p)) > 0.5).astype(np.float32)
        a = m * rng.random((3, 1, 1)) + (1 - m) * rng.random((3, 1, 1)) + rng.normal(0, 0.1, (3, p, p))
    elif kind == 3:
        a = rng.random((3, 1, 1)) + rng.normal(0, rng.uniform(0.15, 0.4), (3, p, p))
    elif kind == 4:
        c = int(rng.integers(4, 17))
        lo = F.interpolate(torch.from_numpy(rng.random((1, 3, c, c))).float(),
                           size=(p, p), mode="bilinear", align_corners=False)[0].numpy()
        a = 0.5 * lo + 0.5 * rng.random((3, p, p))
    else:  # blend of two random patches
        a = 0.5 * rng.random((3, p, p)) + 0.5 * rng.random((3, 1, 1))
    return np.clip(a, 0, 1).astype(np.float32)


def _struct_patch(rng, p: int = 32) -> np.ndarray:
    """Smooth/structural patches (flat, gradient, blobs, checkerboard, stripes).
    On an object such patches also pass the attack threshold (the patch covers ~80% of the target), so they are positives."""
    import torch.nn.functional as F
    kind = int(rng.integers(0, 5))
    yy, xx = np.mgrid[0:p, 0:p]
    if kind == 0:
        a = rng.random((3, 1, 1)) + rng.normal(0, rng.uniform(0.0, 0.05), (3, p, p))
    elif kind == 1:
        t = (xx * np.cos(rng.random() * np.pi) + yy * np.sin(rng.random() * np.pi)) / p
        t = (t - t.min()) / (np.ptp(t) + 1e-6)
        a = rng.random((3, 1, 1)) * t + rng.random((3, 1, 1)) * (1 - t)
    elif kind == 2:
        c = int(rng.integers(2, 6))
        a = F.interpolate(torch.from_numpy(rng.random((1, 3, c, c))).float(),
                          size=(p, p), mode="bicubic", align_corners=False)[0].numpy()
    elif kind == 3:
        c = int(rng.integers(2, 9))
        m = (((yy // c) + (xx // c)) % 2).astype(np.float32)
        a = rng.random((3, 1, 1)) * m + rng.random((3, 1, 1)) * (1 - m)
    else:
        th, f = rng.random() * np.pi, rng.uniform(0.05, 0.4)
        m = (np.sin(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th))) > 0).astype(np.float32)
        a = rng.random((3, 1, 1)) * m + rng.random((3, 1, 1)) * (1 - m)
    return np.clip(a, 0, 1).astype(np.float32)


def _free_paste(img: np.ndarray, patch: np.ndarray, rng) -> np.ndarray:
    """Paste the patch at a random position/scale/angle (independent of the official renderer)."""
    import torch.nn.functional as F
    from torchvision.transforms import functional as T
    H, W = img.shape[:2]
    s = max(8, int(round(rng.uniform(0.10, 0.35) * min(H, W))))
    pt = torch.from_numpy(patch).float()[None]
    pt = F.interpolate(pt, size=(s, s), mode="bilinear" if rng.random() < 0.5 else "nearest")[0]
    pt = (pt * float(rng.uniform(0.85, 1.15))).clamp(0, 1)
    rgba = torch.cat([pt, torch.ones(1, s, s)], 0)
    if rng.random() < 0.8:
        rgba = T.rotate(rgba, float(rng.uniform(-30, 30)), expand=True)
    ph, pw = min(rgba.shape[1], H - 1), min(rgba.shape[2], W - 1)
    rgba = rgba[:, :ph, :pw]
    y0, x0 = int(rng.integers(0, H - ph + 1)), int(rng.integers(0, W - pw + 1))
    out = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).clone()
    a = rgba[3:4]
    out[:, y0:y0 + ph, x0:x0 + pw] = rgba[:3] * a + out[:, y0:y0 + ph, x0:x0 + pw] * (1 - a)
    return (out.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def _natural_block(img: np.ndarray, other: np.ndarray, rng) -> np.ndarray:
    """Hard negative: a rectangular crop of another natural image (label 0)."""
    H, W = img.shape[:2]
    h, w = int(rng.uniform(0.12, 0.35) * H), int(rng.uniform(0.12, 0.35) * W)
    y0, x0 = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    yy, xx = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    out = img.copy()
    out[y0:y0 + h, x0:x0 + w] = other[yy:yy + h, xx:xx + w]
    return out


class ResNet18Classifier:
    """ResNet18 patch detector (clean=0 / patched=1), fc -> 1 logit.

    fit(denv, clean_images, patched_images, cfg=None):
        cfg=None  -> train on the passed clean/patched images + synthetic noise patches (free-form pasting).
        cfg=dict  -> extended mode (local train_d05.py):
            "boxes": list[list[bbox]] for clean_images (target object boxes)
            "render": callable(image_hwc, bbox, patch, rng) -> (patched_hwc, params)  (official apply_patch)
            "grad_patches": np.ndarray (K,3,32,32) gradient patches
            "pretrained_path": path to an ImageNet ResNet18 state_dict (if the torchvision CDN is unreachable)
            "val": (images, labels) to print per-epoch metrics (optional)
    """

    name = "resnet18_classifier"

    def __init__(self, epochs: int = 8, batch_size: int = 32, lr: float = 1e-3,
                 weight_decay: float = 1e-4, input_size: int = 224, seed: int = 42, **kwargs):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.input_size = input_size
        self.seed = seed
        # positive fractions: gradient / noise / structural (all via the official renderer); the rest is free-form pasting
        self.mix = kwargs.get("mix", (0.45, 0.2, 0.25))
        self.hard_neg_frac = kwargs.get("hard_neg_frac", 0.15)
        self.epoch_mult = int(kwargs.get("epoch_mult", 1))

    # ---- build one epoch of (uint8 HWC images + labels) ----
    def _make_epoch(self, rng, clean, patched, cfg):
        boxes = cfg.get("boxes") if cfg else None
        render = cfg.get("render") if cfg else None
        grads = cfg.get("grad_patches") if cfg else None
        n = len(clean)
        X, y = [], []
        # negatives: all clean images, some with a natural crop pasted in
        for i in range(n):
            im = clean[i]
            if rng.random() < self.hard_neg_frac:
                im = _natural_block(im, clean[int(rng.integers(n))], rng)
            X.append(im)
            y.append(0)
        # given positives (if any)
        for im in patched:
            X.append(im)
            y.append(1)
        # synthetic positives to balance the classes
        n_syn = max(0, n - len(patched)) if render is None else n
        g, s_, st = self.mix
        for _ in range(n_syn):
            j = int(rng.integers(n))
            base = clean[j]
            u = rng.random()
            has_box = boxes is not None and len(boxes[j]) > 0 and render is not None
            if has_box and grads is not None and len(grads) and u < g:
                patch = grads[int(rng.integers(len(grads)))]
                im, _ = render(base, boxes[j][int(rng.integers(len(boxes[j])))], patch, rng)
            elif has_box and u < g + s_:
                im, _ = render(base, boxes[j][int(rng.integers(len(boxes[j])))], _noise_patch(rng), rng)
            elif has_box and u < g + s_ + st:
                im, _ = render(base, boxes[j][int(rng.integers(len(boxes[j])))], _struct_patch(rng), rng)
            else:
                src = grads[int(rng.integers(len(grads)))] if (grads is not None and len(grads) and rng.random() < 0.5) \
                    else _noise_patch(rng)
                im = _free_paste(base, src, rng)
            X.append(im)
            y.append(1)
        return X, np.asarray(y, dtype=np.float32)

    @staticmethod
    def _augment(xb: torch.Tensor, rng) -> torch.Tensor:
        """xb: (B,3,S,S) normalized. Horizontal flip + mild brightness/contrast jitter."""
        flip = torch.from_numpy(rng.random(xb.shape[0]) < 0.5)
        xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
        c = torch.from_numpy(rng.uniform(0.9, 1.1, (xb.shape[0], 1, 1, 1))).float()
        b = torch.from_numpy(rng.uniform(-0.15, 0.15, (xb.shape[0], 1, 1, 1))).float()
        return xb * c + b

    def fit(self, denv, clean_images, patched_images, cfg=None) -> DefenseModel:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        rng = np.random.default_rng(self.seed)
        clean = [np.asarray(im, dtype=np.uint8) for im in clean_images]
        patched = [np.asarray(im, dtype=np.uint8) for im in patched_images]

        pre = cfg.get("pretrained_path") if cfg else None
        if pre:
            net = _build_resnet18(pretrained=False)
            sd = torch.load(pre, map_location="cpu", weights_only=True)
            sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            missing, unexpected = net.load_state_dict(sd, strict=False)
            assert set(missing) == {"fc.weight", "fc.bias"} and not unexpected, (missing, unexpected)
            print(f"[resnet18] ImageNet weights loaded from {pre}")
        else:
            net = _build_resnet18(pretrained=True)
        net = net.to(DEVICE)

        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bce = nn.BCEWithLogitsLoss()
        steps_per_epoch = None
        sched = None
        val = cfg.get("val") if cfg else None

        for ep in range(self.epochs):
            X_imgs, y_np = [], []
            for _rep in range(self.epoch_mult):           # more fresh examples per epoch
                xi, yi = self._make_epoch(rng, clean, patched, cfg)
                X_imgs += xi
                y_np.append(yi)
            y_np = np.concatenate(y_np)
            X = _to_input_tensor(X_imgs, self.input_size)
            y = torch.from_numpy(y_np).view(-1, 1)
            n = X.shape[0]
            if sched is None:
                steps_per_epoch = (n + self.batch_size - 1) // self.batch_size
                sched = torch.optim.lr_scheduler.OneCycleLR(
                    opt, max_lr=self.lr, total_steps=self.epochs * steps_per_epoch + 5, pct_start=0.15)
            net.train()
            perm = torch.randperm(n)
            tot, cnt = 0.0, 0
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                xb = self._augment(X[idx], rng).to(DEVICE)
                yb = y[idx].to(DEVICE)
                logits = net(xb)
                loss = bce(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss.detach()) * xb.shape[0]
                cnt += xb.shape[0]
            msg = f"[resnet18] epoch {ep + 1}/{self.epochs}  loss={tot / max(1, cnt):.4f}"
            if val is not None:
                net.eval()
                with torch.no_grad():
                    vx = _to_input_tensor(val[0], self.input_size)
                    p = torch.sigmoid(torch.cat([net(vx[k:k + 64]) for k in range(0, len(vx), 64)])).view(-1).numpy()
                vy = np.asarray(val[1])
                tpr = float((p[vy == 1] >= 0.5).mean()); fpr = float((p[vy == 0] >= 0.5).mean())
                msg += f"  val TPR={tpr:.3f} FPR={fpr:.3f}"
            print(msg, flush=True)
        net.eval()

        m = DefenseModel(device=DEVICE)
        m.name = self.name
        m.net = net
        m.input_size = self.input_size
        return m
