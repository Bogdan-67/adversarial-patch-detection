#!/usr/bin/env python
"""Local D05 training with gradient patches -> submission/model.pt (state-dict-v1).

Run from the student/ folder:
    python train_d05.py --grad-patches ../patches/grad_patches.npz \
        --pretrained ../weights/resnet18_imagenet.pth --epochs 10

--holdout K   : validate on the last K patches, excluded from training (0 disables holdout validation)
--pretrained  : ImageNet ResNet18 state_dict; if omitted, _build_resnet18(pretrained=True) (torchvision CDN)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "backend" / "code"
sys.path[:0] = [str(ROOT), str(CODE)]


def synthesize(submission: Path):
    import judge_runtime
    blank = judge_runtime.read_text(submission)
    backend = judge_runtime.read_text(CODE / "defense-backend.py")
    return judge_runtime.synthesize_role_module("defense", blank, backend)


def load_patches(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as archive:
                patches = archive["patches"].astype(np.float32)
        elif p.suffix == ".npy":
            patches = np.load(p, allow_pickle=False).astype(np.float32)
        else:
            raise ValueError(f"Expected a .npy or .npz patch file: {p}")
        if not np.isfinite(patches).all():
            raise ValueError(f"Non-finite patch pixels: {p}")
        out.append(patches[None] if patches.ndim == 3 else patches)
    return np.clip(np.concatenate(out), 0, 1) if out else np.zeros((0, 3, 32, 32), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=str(ROOT / "student" / "blank_extended.py"))
    ap.add_argument("--out", default=str(ROOT / "submission" / "model.pt"))
    ap.add_argument("--grad-patches", nargs="+", required=True)
    ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--pretrained", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--epoch-mult", type=int, default=1)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    mod = synthesize(Path(a.submission))
    import dataset as ds
    bundle = ds.load_benchmark(cache_dir=str(CODE / "data"))
    train = bundle["attack_train"] + bundle["attack_val"] + bundle["defense_train"]
    valset = bundle["defense_val"]

    grads = load_patches(a.grad_patches)
    if not 0 <= a.holdout < len(grads):
        ap.error("--holdout must be non-negative and leave at least one patch for training")
    if a.holdout:
        g_train, g_val = grads[:-a.holdout], grads[-a.holdout:]
    else:
        g_train, g_val = grads, grads[:0]
    print(f"[data] train clean={len(train)}  grad patches train={len(g_train)} val={len(g_val)}")

    cfg = {
        "boxes": [[an["bbox"] for an in s["annotations"]] for s in train],
        "render": ds.apply_patch,
        "grad_patches": g_train,
        "pretrained_path": a.pretrained,
    }
    if a.holdout:
        rng = np.random.default_rng(123)
        v_imgs, v_lab = [], []
        for sample in valset:
            v_imgs.append(sample["image"])
            v_lab.append(0)
            if sample["annotations"]:
                box = sample["annotations"][int(rng.integers(len(sample["annotations"])))]["bbox"]
                patch = g_val[int(rng.integers(len(g_val)))]
                image, _ = ds.apply_patch(sample["image"], box, patch, rng)
                v_imgs.append(image)
                v_lab.append(1)
        cfg["val"] = (v_imgs, v_lab)
    clf = mod.ResNet18Classifier(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                                 weight_decay=1e-4, seed=a.seed, epoch_mult=a.epoch_mult)
    t = time.time()
    model = clf.fit(None, [s["image"] for s in train], [], cfg)
    print(f"[train] {time.time() - t:.0f}s")

    container = {"format": "state-dict-v1",
                 "state_dict": {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()},
                 "metadata": {"problem": "D05", "arch": "resnet18", "epochs": a.epochs,
                              "n_grad_patches": int(len(g_train)), "holdout": a.holdout}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(container, a.out)
    print(f"[export] {a.out}")


if __name__ == "__main__":
    main()
