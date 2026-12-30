#!/usr/bin/env python
"""Check model.pt "as on the server": _build_resnet18(pretrained=False) + strict=True,
DefenseModel.predict_many, score = 0.7*BalancedAccuracy + 0.3*AUROC, threshold 0.5.

    python eval_d05.py --model ../submission/model.pt --patch NAME=path.npy [--patch ...] \
        [--bench path/to/benchmark.npz --split hidden_test]
By default it evaluates on defense_val from training.npz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "backend" / "code"
sys.path[:0] = [str(ROOT), str(CODE)]


def auroc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "submission" / "model.pt"))
    ap.add_argument("--submission", default=str(ROOT / "submission" / "blank.py"))
    ap.add_argument("--patch", action="append", default=[], help="NAME=path(.npy|.npz[:idx])")
    ap.add_argument("--bench", default=None)
    ap.add_argument("--split", default="defense_val")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    import judge_runtime
    mod = judge_runtime.synthesize_role_module(
        "defense", judge_runtime.read_text(a.submission), judge_runtime.read_text(CODE / "defense-backend.py"))
    import dataset as ds

    c = torch.load(a.model, map_location="cpu", weights_only=True)
    assert c.get("format") == "state-dict-v1"
    net = mod._build_resnet18(pretrained=False)
    net.load_state_dict(c["state_dict"], strict=True)
    net.eval()
    m = mod.DefenseModel(device="cpu")
    m.net = net

    if a.bench:
        sizes = {'attack_train': 120, 'attack_val': 30, 'defense_train': 160, 'defense_val': 60, 'hidden_test': 80}
        bundle = ds._load_benchmark_from_npz(a.bench, sizes)
    else:
        bundle = ds.load_benchmark(cache_dir=str(CODE / "data"))
    samples = [s for s in bundle[a.split] if s["annotations"]]

    clean = [s["image"] for s in samples]
    p_clean = m.predict_many(clean)
    fpr = float((p_clean >= 0.5).mean())
    print(f"split={a.split}  n={len(samples)}  FPR(clean)={fpr:.3f}  mean p_clean={p_clean.mean():.3f}")

    for spec in a.patch:
        name, path = spec.split("=", 1)
        idx = None
        if ":" in path:
            path, idx = path.rsplit(":", 1)
        arr = np.load(path)
        arr = arr["patches"] if path.endswith(".npz") else arr
        arr = arr.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        if idx is not None:
            lo, hi = (int(v) if v else None for v in idx.split("-")) if "-" in idx else (int(idx), int(idx) + 1)
            arr = arr[lo:hi]
        rng = np.random.default_rng(a.seed)
        patched = []
        for k, s in enumerate(samples):
            bb = s["annotations"][int(rng.integers(len(s["annotations"])))]["bbox"]
            im, _ = ds.apply_patch(s["image"], bb, np.clip(arr[k % len(arr)], 0, 1), rng)
            patched.append(im)
        p_p = m.predict_many(patched)
        tpr = float((p_p >= 0.5).mean())
        ba = 0.5 * (tpr + 1 - fpr)
        au = auroc([0] * len(p_clean) + [1] * len(p_p), np.concatenate([p_clean, p_p]))
        print(f"  {name:<14} K={len(arr):<3} TPR={tpr:.3f}  BA={ba:.3f}  AUROC={au:.3f}  "
              f"score={100 * (0.7 * ba + 0.3 * au):.1f}")


if __name__ == "__main__":
    main()
