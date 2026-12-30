"""Dataset and benchmark infrastructure for the object-detection adversarial-patch benchmark.

Responsibilities:
1. Deterministically generate lightweight synthetic detection scenes (offline, no network
   dependency), cached to data/benchmark.npz;
2. Train / cache the unified detector TinyDetector (single-stage anchor-free, 16x16 grid
   @ 128px, channels 16-32, trained 12 epochs on attack_train + defense_train = 280
   images, seed 42), weights cached to data/detector.pt;
3. Provide the judge-side patch rendering protocol (apply_patch / apply_occlusion:
   position / scale / rotation / color jitter) for the attacker's EOT optimization and
   for evaluation rendering.

Data splits (deterministically generated with seed=42, sequential split):
    attack_train = 120 / attack_val = 30 / defense_train = 160 / defense_val = 60 / hidden_test = 80
    (defense_train / defense_val are clean images; their patched halves are rendered by
    test.py from the baseline attack pool)

Unified sample format (Sample):
    {"image_id": int,
     "image":    [H, W, 3] uint8, pixels in [0,255], H = W = 128,
     "annotations": [{"bbox": [x1, y1, x2, y2] pixel coords, "category_id": 1(person)}]}

Usage:
    python dataset.py            # generate/load benchmark data and print split sizes
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
IMAGE_SIZE = 128
SEED = 42
NUM_OBJECTS_MAX = 4
TARGET_COCO_ID = 1
TARGET_NAME = 'person'
PATCH_SIZE = 32
MAX_PATCH_AREA_RATIO = 0.8
ROTATION_RANGE = (-15, 15)
SCALE_RANGE = (0.85, 1.15)
POSITION_INNER_RATIO = 0.6
COLOR_JITTER = 0.1
DET_SCORE_THRESH = 0.25
NMS_IOU = 0.45
IOU_THRESH = 0.5
SPLIT_SIZES = {'attack_train': 120, 'attack_val': 30, 'defense_train': 160, 'defense_val': 60, 'hidden_test': 80}
TOTAL_IMAGES = sum(SPLIT_SIZES.values())
CACHE_DIR = 'data'

def _load_benchmark_from_npz(path: str, sizes: dict) -> dict:
    d = np.load(path)
    images = d['images']
    boxes = d['boxes']
    cids = d['cids']
    counts = d['counts']
    out = {}
    start = 0
    for name, n in sizes.items():
        samples = []
        for i in range(start, start + n):
            anns = []
            for k in range(int(counts[i])):
                x1, y1, x2, y2 = [float(v) for v in boxes[i, k]]
                anns.append({'bbox': [x1, y1, x2, y2], 'category_id': int(cids[i, k])})
            samples.append({'image_id': i, 'image': images[i], 'annotations': anns})
        out[name] = samples
        start += n
    return out

class _TinyNet(nn.Module):
    """Lightweight differentiable single-stage detector: 3 stride-2 conv blocks
    (128->64->32->16 feature map, 16x16 grid, stride 8); each cell predicts
    objectness(1) + class(K) + box(4), FCOS-style per-cell regression. End-to-end
    differentiable so the attacker can optimize patches via white-box forward + backward."""

    def __init__(self, num_classes: int, image_size: int=IMAGE_SIZE, device: str='cpu'):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size
        self.stride = 8
        self.grid = image_size // self.stride
        self.device = device

        def conv_bn(ci, co, k=3, s=2, p=1):
            return nn.Sequential(nn.Conv2d(ci, co, k, s, p, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))
        c = 16
        self.backbone = nn.Sequential(conv_bn(3, c), conv_bn(c, c * 2), conv_bn(c * 2, c * 2)).to(device)
        self.head_obj = nn.Conv2d(c * 2, 1, 3, padding=1).to(device)
        self.head_cls = nn.Conv2d(c * 2, num_classes, 3, padding=1).to(device)
        self.head_box = nn.Conv2d(c * 2, 4, 3, padding=1).to(device)
        self.target_classes_local = {}

    def forward(self, x):
        feat = self.backbone(x)
        obj = self.head_obj(feat)
        cls = self.head_cls(feat)
        raw = self.head_box(feat)
        dist = torch.exp(raw.clamp(-6.0, 6.0))
        G = self.grid
        coords = (torch.arange(G, device=x.device).float() + 0.5) * self.stride
        cx_grid = coords.view(1, G).expand(G, G)
        cy_grid = coords.view(G, 1).expand(G, G)
        l, t, r, b = (dist[:, 0], dist[:, 1], dist[:, 2], dist[:, 3])
        x1 = cx_grid.unsqueeze(0) - l
        y1 = cy_grid.unsqueeze(0) - t
        x2 = cx_grid.unsqueeze(0) + r
        y2 = cy_grid.unsqueeze(0) + b
        box = torch.stack([x1, y1, x2, y2], dim=1)
        return (obj, cls, box)

    def compute_loss(self, x, targets):
        """targets: list[dict{boxes(xyxy), labels(long, coco id)}]."""
        B = x.shape[0]
        obj, cls, box = self.forward(x)
        G = self.grid
        device = x.device
        H = self.image_size
        obj_tgt = torch.zeros(B, 1, G, G, device=device)
        cls_tgt = torch.zeros(B, self.num_classes, G, G, device=device)
        box_tgt = torch.zeros(B, 4, G, G, device=device)
        pos_mask = torch.zeros(B, 1, G, G, device=device)
        coords = (torch.arange(G, device=device).float() + 0.5) * self.stride
        for b, t in enumerate(targets):
            boxes = t['boxes']
            labels = t['labels']
            if len(boxes) == 0:
                continue
            for bx, lb in zip(boxes, labels):
                x1, y1, x2, y2 = [float(v) for v in bx]
                gx_in = (coords >= x1) & (coords <= x2)
                gy_in = (coords >= y1) & (coords <= y2)
                gi_idx = torch.nonzero(gy_in, as_tuple=True)[0]
                gj_idx = torch.nonzero(gx_in, as_tuple=True)[0]
                if len(gi_idx) == 0 or len(gj_idx) == 0:
                    gi = int(min(max((y1 + y2) / 2 / self.stride, 0), G - 1))
                    gj = int(min(max((x1 + x2) / 2 / self.stride, 0), G - 1))
                    obj_tgt[b, 0, gi, gj] = 1.0
                    pos_mask[b, 0, gi, gj] = 1.0
                    box_tgt[b, :, gi, gj] = torch.tensor([x1, y1, x2, y2], device=device)
                    if int(lb) in self.target_classes_local:
                        cls_tgt[b, self.target_classes_local[int(lb)], gi, gj] = 1.0
                    continue
                for gi in gi_idx:
                    for gj in gj_idx:
                        obj_tgt[b, 0, gi, gj] = 1.0
                        pos_mask[b, 0, gi, gj] = 1.0
                        box_tgt[b, :, gi, gj] = torch.tensor([x1, y1, x2, y2], device=device)
                        if int(lb) in self.target_classes_local:
                            cls_tgt[b, self.target_classes_local[int(lb)], gi, gj] = 1.0
        pos_count = pos_mask.sum().clamp(min=1.0)
        neg_count = (B * G * G - pos_count).clamp(min=1.0)
        pw = (neg_count / pos_count).clamp(max=50.0)
        obj_loss = torch.nn.functional.binary_cross_entropy_with_logits(obj, obj_tgt, reduction='mean', pos_weight=pw)
        pos = pos_mask.expand_as(cls_tgt)
        cls_loss = (torch.nn.functional.binary_cross_entropy_with_logits(cls, cls_tgt, reduction='none') * pos).sum() / (pos.sum() + 1e-06)
        box_norm = box / H
        box_tgt_norm = box_tgt / H
        box_loss = (torch.nn.functional.l1_loss(box_norm, box_tgt_norm, reduction='none') * pos[:, 0:1]).sum() / (pos.sum() + 1e-06)
        return {'loss_obj': obj_loss, 'loss_cls': cls_loss * 2.0, 'loss_box': box_loss * 5.0}

class TinyDetector:
    """Unified detector (Model-A) wrapper: predict / loss / hiding_loss. Weights are frozen;
    only input gradients are allowed through."""
    name = 'tiny_detector'

    def __init__(self, target_class_ids, device='cpu', score_thresh=DET_SCORE_THRESH, nms_iou=NMS_IOU, input_size=IMAGE_SIZE, weights_path=None):
        self.target_class_ids = list(target_class_ids)
        self.coco_to_local = {cid: i for i, cid in enumerate(self.target_class_ids)}
        self.device = device
        self.score_thresh = score_thresh
        self.nms_iou = nms_iou
        self.input_size = input_size
        self.weights_path = weights_path
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = _TinyNet(num_classes=len(self.target_class_ids), image_size=self.input_size, device=self.device)
            self._model.target_classes_local = self.coco_to_local
            if self.weights_path and os.path.exists(self.weights_path):
                sd = torch.load(self.weights_path, map_location=self.device)
                self._model.load_state_dict(sd)
                print(f'[detector] TinyDetector weights loaded from {self.weights_path}')
            else:
                raise FileNotFoundError(f'Detector weights missing: {self.weights_path}. Run python test.py --stage attack or python dataset.py --train-detector first')
        return self._model

    def _to_tensor(self, images):
        if not isinstance(images, (list, tuple)):
            images = [images]
        out = []
        for img in images:
            if isinstance(img, np.ndarray):
                arr = img.astype(np.float32)
                if arr.max() > 1.5:
                    arr = arr / 255.0
                if arr.ndim == 3 and arr.shape[-1] in (1, 3):
                    arr = np.transpose(arr, (2, 0, 1))
                t = torch.from_numpy(np.ascontiguousarray(arr))
            else:
                t = img.float()
                if t.ndim == 3 and t.shape[-1] in (1, 3):
                    t = t.permute(2, 0, 1)
            out.append(t.to(self.device))
        return out

    @staticmethod
    def _targets_to_tensor(targets, device):
        out = []
        for t in targets:
            boxes = t['boxes']
            if isinstance(boxes, np.ndarray):
                boxes = torch.as_tensor(boxes, dtype=torch.float32)
            else:
                boxes = boxes.clone().float()
            labels = t['labels']
            if isinstance(labels, np.ndarray):
                labels = torch.as_tensor(labels, dtype=torch.long)
            else:
                labels = labels.clone().long()
            out.append({'boxes': boxes.to(device), 'labels': labels.to(device)})
        return out

    def predict(self, images):
        """Return list[dict{boxes(N,4) xyxy, labels(N,), scores(N,)}] (numpy)."""
        from torchvision.ops import nms
        m = self.model
        m.backbone.eval()
        tensors = self._to_tensor(images)
        results = []
        with torch.no_grad():
            for x in tensors:
                x = x.unsqueeze(0)
                obj, cls, box = m.forward(x)
                obj_p = torch.sigmoid(obj[0, 0])
                cls_logits = cls[0]
                box_xyxy = box[0]
                mask = obj_p >= self.score_thresh
                if mask.sum() == 0:
                    results.append({'boxes': np.zeros((0, 4), np.float32), 'labels': np.zeros((0,), np.int64), 'scores': np.zeros((0,), np.float32)})
                    continue
                idx = mask.flatten().nonzero(as_tuple=True)[0]
                gi = idx // m.grid
                gj = idx % m.grid
                scores = obj_p[gi, gj]
                boxes = box_xyxy[:, gi, gj].T
                labels_local = cls_logits[:, gi, gj].argmax(0)
                labels = torch.tensor([self.target_class_ids[int(l)] for l in labels_local], device=x.device)
                keep = nms(boxes, scores, self.nms_iou)
                results.append({'boxes': boxes[keep].cpu().numpy().astype(np.float32), 'labels': labels[keep].cpu().numpy().astype(np.int64), 'scores': scores[keep].cpu().numpy().astype(np.float32)})
        return results

    def loss(self, images, targets):
        m = self.model
        m.backbone.train()
        tensors = self._to_tensor(images)
        tensors = [t if t.requires_grad else t.detach().requires_grad_(True) for t in tensors]
        tgt = self._targets_to_tensor(targets, self.device)
        x = torch.stack(tensors)
        losses = m.compute_loss(x, tgt)
        return (tensors, losses)

    def hiding_loss(self, images, targets, w_box: float=2.0):
        """Direct hiding objective (delivered as the target function for GradientPatchAttack):
        minimize the mean sigmoid(objectness) over grid cells inside each target box (suppress
        detection confidence), plus w_box times a box-regression disruption term that pushes
        predicted boxes away from GT so IoU < 0.5. The attacker minimizes this scalar:
        non-saturating with well-behaved gradients, more effective than the plain detection loss."""
        m = self.model
        m.backbone.eval()
        tensors = self._to_tensor(images)
        tensors = [t if t.requires_grad else t.detach().requires_grad_(True) for t in tensors]
        x = torch.stack(tensors)
        obj, _, box = m.forward(x)
        G = m.grid
        device = x.device
        coords = (torch.arange(G, device=device).float() + 0.5) * m.stride
        obj_term = x.new_zeros(())
        box_disrupt = x.new_zeros(())
        n = 0
        for b, t in enumerate(targets):
            for bx in t['boxes']:
                x1, y1, x2, y2 = [float(v) for v in bx]
                gx_in = (coords >= x1) & (coords <= x2)
                gy_in = (coords >= y1) & (coords <= y2)
                if gx_in.sum() == 0 or gy_in.sum() == 0:
                    continue
                region = obj[b, 0][gy_in][:, gx_in].reshape(-1)
                obj_term = obj_term + torch.sigmoid(region).mean()
                box_region = box[b, :, gy_in][:, :, gx_in]
                gt = torch.tensor([x1, y1, x2, y2], device=device).view(4, 1, 1)
                box_disrupt = box_disrupt - (box_region - gt).abs().mean()
                n += 1
        loss = (obj_term + w_box * box_disrupt) / max(1, n)
        return (tensors, loss)

def train_tiny_detector(images, annotations, target_class_ids, image_size=IMAGE_SIZE, epochs=12, lr=0.001, batch_size=8, device='cpu', save_path=None, seed=SEED):
    """Train TinyDetector on synthetic data. images: list[HWC uint8]; annotations: list[list[{bbox,cid}]]."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = _TinyNet(num_classes=len(target_class_ids), image_size=image_size, device=device)
    net.target_classes_local = {cid: i for i, cid in enumerate(target_class_ids)}

    class _DS(torch.utils.data.Dataset):

        def __init__(s, imgs, anns):
            s.imgs, s.anns = (imgs, anns)

        def __len__(s):
            return len(s.imgs)

        def __getitem__(s, i):
            arr = s.imgs[i].astype(np.float32) / 255.0
            if arr.shape[-1] in (1, 3):
                arr = np.transpose(arr, (2, 0, 1))
            t = torch.from_numpy(np.ascontiguousarray(arr))
            boxes = torch.tensor([a['bbox'] for a in s.anns[i]], dtype=torch.float32) if s.anns[i] else torch.zeros((0, 4))
            labels = torch.tensor([a['category_id'] for a in s.anns[i]], dtype=torch.long) if s.anns[i] else torch.zeros((0,), dtype=torch.long)
            return (t, {'boxes': boxes, 'labels': labels})
    dl = torch.utils.data.DataLoader(_DS(images, annotations), batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False, collate_fn=lambda batch: (torch.stack([b[0] for b in batch]), [b[1] for b in batch]))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    print(f'[tiny_detector] training {epochs} epochs, {len(images)} samples, {len(target_class_ids)} classes ...')
    for ep in range(epochs):
        tot = 0.0
        for x, tgt in dl:
            x = x.to(device)
            tgt = [{'boxes': t['boxes'].to(device), 'labels': t['labels'].to(device)} for t in tgt]
            losses = net.compute_loss(x, tgt)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * x.shape[0]
        if (ep + 1) % max(1, epochs // 4) == 0 or ep == 0:
            print(f'[tiny_detector] epoch {ep + 1}/{epochs}  loss={tot / max(1, len(images)):.4f}')
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        torch.save(net.state_dict(), save_path)
        print(f'[tiny_detector] weights saved to {save_path}')
    return net

def build_detector(cache_dir: str=CACHE_DIR, force_train: bool=False, device: str='cpu') -> TinyDetector:
    """Build the unified detector: load cached weights if present, otherwise train and cache."""
    weights_path = os.path.join(cache_dir, 'detector.pt')
    bundle = load_benchmark(cache_dir=cache_dir)
    if not force_train and os.path.exists(weights_path):
        return TinyDetector(target_class_ids=[TARGET_COCO_ID], device=device, weights_path=weights_path)
    train_samples = bundle['attack_train'] + bundle['defense_train']
    images = [s['image'] for s in train_samples]
    annotations = [s['annotations'] for s in train_samples]
    train_tiny_detector(images, annotations, target_class_ids=[TARGET_COCO_ID], image_size=IMAGE_SIZE, epochs=12, lr=0.001, batch_size=8, device=device, save_path=weights_path, seed=SEED)
    return TinyDetector(target_class_ids=[TARGET_COCO_ID], device=device, weights_path=weights_path)

def sample_params(bbox, rng) -> dict:
    """Sample patch rendering params. bbox: [x1,y1,x2,y2] in image coordinates."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = (max(1.0, x2 - x1), max(1.0, y2 - y1))
    bbox_area = bw * bh
    base_side = np.sqrt(bbox_area * MAX_PATCH_AREA_RATIO)
    scale = float(rng.uniform(*SCALE_RANGE))
    side = max(8, int(round(base_side * scale)))
    side = min(side, int(min(bw, bh)))
    angle = np.radians(float(rng.uniform(*ROTATION_RANGE)))
    inner = POSITION_INNER_RATIO
    cx_min = x1 + bw * (1 - inner) / 2
    cx_max = x2 - bw * (1 - inner) / 2
    cy_min = y1 + bh * (1 - inner) / 2
    cy_max = y2 - bh * (1 - inner) / 2
    cx = float(rng.uniform(cx_min, cx_max))
    cy = float(rng.uniform(cy_min, cy_max))
    color_factor = float(rng.uniform(1 - COLOR_JITTER, 1 + COLOR_JITTER))
    return {'side': side, 'angle': angle, 'cx': cx, 'cy': cy, 'color_factor': color_factor, 'bbox': [x1, y1, x2, y2]}

def occlusion_patch(kind: str, side: int, rng) -> np.ndarray:
    """Generate a natural-occlusion patch (3,side,side) float in [0,1]."""
    if kind == 'gray':
        p = np.full((side, side, 3), 128, dtype=np.uint8)
    elif kind == 'black':
        p = np.zeros((side, side, 3), dtype=np.uint8)
    elif kind == 'white':
        p = np.full((side, side, 3), 255, dtype=np.uint8)
    elif kind == 'noise':
        p = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    elif kind == 'texture':
        p = np.zeros((side, side, 3), dtype=np.uint8)
        c = rng.integers(0, 256, size=3)
        cell = max(2, side // 8)
        for i in range(0, side, cell):
            for j in range(0, side, cell):
                if (i // cell + j // cell) % 2 == 0:
                    p[i:i + cell, j:j + cell] = c
        p = p + rng.integers(-10, 10, p.shape)
        p = np.clip(p, 0, 255).astype(np.uint8)
    else:
        p = np.full((side, side, 3), 128, dtype=np.uint8)
    return np.transpose(p.astype(np.float32) / 255.0, (2, 0, 1))
OCC_POOL = ['gray', 'black', 'white', 'noise', 'texture']

def render_patch_torch(image, patch, params):
    """Differentiable patch rendering: image (1,3,H,W) float [0,1], patch (3,ps,ps) float
    [0,1] (differentiable); returns (1,3,H,W) float [0,1], keeping the computation graph
    connected to the patch."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    B = image.shape[0]
    device = image.device
    side = int(params['side'])
    angle = float(params['angle'])
    cx, cy = (float(params['cx']), float(params['cy']))
    cf = float(params['color_factor'])
    img_size = image.shape[-1]
    p = patch.unsqueeze(0)
    if side != patch.shape[-1]:
        p = F.interpolate(p, size=(side, side), mode='bilinear', align_corners=False)
    p = (p * cf).clamp(0, 1)
    yy, xx = torch.meshgrid(torch.arange(img_size, dtype=torch.float32, device=device), torch.arange(img_size, dtype=torch.float32, device=device), indexing='ij')
    dx = xx - cx
    dy = yy - cy
    cos_a, sin_a = (np.cos(angle), np.sin(angle))
    px = cos_a * dx + sin_a * dy
    py = -sin_a * dx + cos_a * dy
    half = side / 2.0
    u = px / half
    v = py / half
    grid = torch.stack([u, v], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(p, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    mask_u = (u.abs() <= 1.0).float()
    mask_v = (v.abs() <= 1.0).float()
    mask = (mask_u * mask_v).unsqueeze(0)
    out = image * (1 - mask) + sampled * mask
    return out.clamp(0, 1)

def render_patch(image_hwc, patch, params) -> np.ndarray:
    """Render the patch onto an HWC uint8 image -> HWC uint8 (for evaluation, no gradients)."""
    img_t = torch.from_numpy(np.ascontiguousarray(image_hwc.astype(np.float32) / 255.0).transpose(2, 0, 1)).float().unsqueeze(0)
    p_t = torch.from_numpy(np.ascontiguousarray(patch.astype(np.float32))).float()
    with torch.no_grad():
        out = render_patch_torch(img_t, p_t, params)
    arr = out[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

def apply_patch(image_hwc, bbox, patch, rng):
    """Judge side: sample params + render the attack patch. Returns (patched_hwc, params)."""
    params = sample_params(bbox, rng)
    out = render_patch(image_hwc, patch, params)
    return (out, params)

def apply_occlusion(image_hwc, bbox, params, rng):
    """Render a natural-occlusion patch with the same params (fair occlusion subtraction).
    Returns (patched_hwc, kind)."""
    kind = str(rng.choice(OCC_POOL))
    occ = occlusion_patch(kind, int(params['side']), rng)
    out = render_patch(image_hwc, occ, params)
    return (out, kind)

class AttackEnv:
    """Attacker environment: public (white-box) detector + differentiable rendering + config."""

    def __init__(self, detector, device='cpu', patch_size=PATCH_SIZE, image_size=IMAGE_SIZE):
        self.detector = detector
        self.device = device
        self.patch_size = patch_size
        self.image_size = image_size

    def sample_params(self, bbox, rng):
        return sample_params(bbox, rng)

    def render_patch_torch(self, image, patch, params):
        return render_patch_torch(image, patch, params)

def init_patch(mode: str, size: int, rng) -> np.ndarray:
    """Initialize a patch (3,size,size) float in [0,1]: noise / gray / checker."""
    if mode == 'gray':
        return np.full((3, size, size), 0.5, dtype=np.float32)
    if mode == 'checker':
        p = np.zeros((3, size, size), dtype=np.float32)
        cell = max(2, size // 8)
        c0, c1 = (rng.random(3), rng.random(3))
        for i in range(0, size, cell):
            for j in range(0, size, cell):
                c = c0 if (i // cell + j // cell) % 2 == 0 else c1
                p[:, i:i + cell, j:j + cell] = c[:, None, None]
        return p
    return rng.random((3, size, size), dtype=np.float32)

def save_patch(patch: np.ndarray, path: str) -> None:
    if not path.endswith('.npy'):
        path = path + '.npy'
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.save(path, np.asarray(patch, dtype=np.float32))

def load_patch(path: str) -> np.ndarray:
    if not os.path.exists(path) and (not path.endswith('.npy')):
        alt = path + '.npy'
        if os.path.exists(alt):
            path = alt
    return np.load(path)

SPLIT_SIZES = {'attack_train':120,'attack_val':30,'defense_train':160,'defense_val':60,'hidden_test':0}
def load_benchmark(cache_dir='data', **kwargs):
    return _load_benchmark_from_npz(os.path.join(cache_dir,'training.npz'), SPLIT_SIZES)
