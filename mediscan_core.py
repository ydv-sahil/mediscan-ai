"""
MediScan AI - shared code: task definitions, dataset loading, model, Grad-CAM.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

ROOT = Path(__file__).parent
DATA_DIR = Path(os.environ.get("MEDISCAN_DATA", ROOT / "data"))
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# ---------------------------------------------------------------- tasks ---
TASKS = {
    "brain": {
        "title": "Brain Tumor (MRI)",
        "classes": ["glioma", "meningioma", "notumor", "pituitary"],
        "labels": {
            "glioma": "Glioma tumor",
            "meningioma": "Meningioma tumor",
            "notumor": "No tumor",
            "pituitary": "Pituitary tumor",
        },
        "healthy": "notumor",
        "size": (224, 224),          # (H, W)
        "hflip": True,
        "epochs": 6,
    },
    "ecg": {
        "title": "Cardiac condition (12-lead ECG)",
        "classes": ["normal", "abnormal_heartbeat", "mi", "history_mi"],
        "labels": {
            "normal": "Normal ECG",
            "abnormal_heartbeat": "Abnormal heartbeat (arrhythmia)",
            "mi": "Myocardial infarction (heart attack)",
            "history_mi": "History of myocardial infarction",
        },
        "healthy": "normal",
        "size": (304, 512),          # ECG sheets are landscape
        # keep only the waveform grid: drops the printed header (patient ID, dates,
        # heart-rate text) so the model cannot "cheat" by reading text
        "crop": (0.03, 0.18, 0.985, 0.97),
        "hflip": False,              # flipping would reverse time: not a valid ECG
        "epochs": 15,
    },
}


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------- datasets ---
def _images_in(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def _ecg_class_of(folder_name):
    n = folder_name.lower()
    if "history" in n:
        return "history_mi"
    if "myocardial" in n or n.startswith("mi"):
        return "mi"
    if "abnormal" in n:
        return "abnormal_heartbeat"
    if "normal" in n:
        return "normal"
    return None


def list_samples(task):
    """Return {'train': [(path, label_idx)], 'val': [...], 'test': [...]}."""
    classes = TASKS[task]["classes"]
    rng = random.Random(42)
    splits = {"train": [], "val": [], "test": []}
    if task == "brain":
        base = DATA_DIR / "brain_mri"
        for ci, c in enumerate(classes):
            tr = [(p, ci) for p in _images_in(base / "Training" / c)]
            rng.shuffle(tr)
            nval = int(0.1 * len(tr))
            splits["val"] += tr[:nval]
            splits["train"] += tr[nval:]
            splits["test"] += [(p, ci) for p in _images_in(base / "Testing" / c)]
    else:  # ecg: stratified 70 / 15 / 15 split of the Mendeley dataset
        base = DATA_DIR / "ecg_images"
        per_class = {c: [] for c in classes}
        for d in sorted({p.parent for p in _images_in(base)}):
            c = _ecg_class_of(d.name)
            if c:
                per_class[c] += _images_in(d)
        for ci, c in enumerate(classes):
            items = sorted(set(per_class[c]))
            rng.shuffle(items)
            n = len(items)
            ntest, nval = round(0.15 * n), round(0.15 * n)
            splits["test"] += [(p, ci) for p in items[:ntest]]
            splits["val"] += [(p, ci) for p in items[ntest:ntest + nval]]
            splits["train"] += [(p, ci) for p in items[ntest + nval:]]
    return splits


def load_image(src, size, crop=None):
    """Open an image (path, file-like or PIL) -> uint8 tensor (3, H, W).
    crop = optional (left, top, right, bottom) as fractions of width/height."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    img = img.convert("RGB")
    if crop:
        w, h = img.size
        img = img.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    img = img.resize((size[1], size[0]), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)


def build_cache(task, split, samples):
    """Decode + resize every image once and cache as a uint8 tensor for fast epochs."""
    size, crop = TASKS[task]["size"], TASKS[task].get("crop")
    cache = DATA_DIR / "cache" / f"{task}_{split}_{size[0]}x{size[1]}.pt"
    if cache.exists():
        d = torch.load(cache)
        if len(d["y"]) == len(samples):
            return d["x"], d["y"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    x = torch.stack([load_image(p, size, crop) for p, _ in samples])
    y = torch.tensor([c for _, c in samples])
    torch.save({"x": x, "y": y}, cache)
    return x, y


def normalize(x_uint8):
    return (x_uint8.float() / 255.0 - MEAN) / STD


def augment(x, hflip):
    """Light, label-preserving batch augmentation on float tensors (B, 3, H, W)."""
    b = x.shape[0]
    if hflip:
        flip = torch.rand(b) < 0.5
        x[flip] = x[flip].flip(-1)
    # random small rotation / scale / shift via affine grid
    ang = (torch.rand(b) - 0.5) * (0.35 if hflip else 0.08)  # ~±10° MRI, ~±2° ECG
    scale = 1 + (torch.rand(b) - 0.5) * 0.15
    tx, ty = (torch.rand(b) - 0.5) * 0.1, (torch.rand(b) - 0.5) * 0.1
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    # brightness / contrast jitter
    x = x * (1 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.3) + (torch.rand(b, 1, 1, 1) - 0.5) * 0.3
    return x


# ---------------------------------------------------------------- model ---
def build_model(num_classes, pretrained=True):
    """ResNet-18 backbone (ImageNet pretrained) with a new classification head."""
    w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=w)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    return m


def features_and_logits(m, x):
    """ResNet forward pass that also returns the 512-d penultimate feature vector."""
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
    f = torch.flatten(m.avgpool(x), 1)
    return f, m.fc(f)


def load_trained(task):
    ckpt = torch.load(MODELS_DIR / f"{task}_model.pt", map_location="cpu")
    m = build_model(len(ckpt["classes"]), pretrained=False)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    ood = MODELS_DIR / f"{task}_ood.pt"
    if ood.exists():
        try:
            ckpt["ood"] = torch.load(ood, map_location="cpu")
            ckpt["gate"] = gate_model()
        except Exception as e:  # e.g. offline and ImageNet weights not cached
            ckpt.pop("ood", None)
            print(f"input-validity check disabled: {e}")
    return m, ckpt


# ------------------------------------------------- input-validity check ---
# The fine-tuned classifier always answers with one of its 4 classes, even for a
# photo of a cat. To catch wrong inputs we describe every image with a *frozen*
# ImageNet ResNet-18 (general-purpose features, not specialised to one task) and
# compare it with a bank of training scans (cosine similarity to the 5 nearest).
# Calibrated by calibrate_ood.py so 99.5 % of held-out validation scans pass.
_GATE = None


def gate_model():
    global _GATE
    if _GATE is None:
        _GATE = build_model(4, pretrained=True).eval()   # head is unused
    return _GATE


@torch.no_grad()
def gate_features(x, bs=64):
    g = gate_model()
    return torch.cat([features_and_logits(g, x[i:i + bs])[0] for i in range(0, len(x), bs)])


def similarity_to_training(ood, f, k=5):
    """Mean cosine similarity of feature vector(s) f to their k nearest training scans."""
    f = F.normalize(f, dim=1)
    return (f @ ood["bank"].T).topk(k, dim=1).values.mean(1)


# ------------------------------------------------------------- predict ---
class GradCAM:
    """Grad-CAM heat-map on the last conv block, to show where the model looked."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x, class_idx):
        layer = self.model.layer4
        hooks = [
            layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o)),
            layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0])),
        ]
        try:
            self.model.zero_grad()
            logits = self.model(x)
            logits[0, class_idx].backward()
        finally:
            for h in hooks:
                h.remove()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().numpy()


def predict(model, ckpt, src, with_cam=True):
    """Return dict with per-class probabilities, top class and optional Grad-CAM."""
    x = normalize(load_image(src, tuple(ckpt["size"]), ckpt.get("crop"))).unsqueeze(0)
    with torch.no_grad():
        f, logits = features_and_logits(model, x)
        probs = torch.softmax(logits, 1)[0].numpy()
    top = int(probs.argmax())
    out = {
        "probs": {c: float(p) for c, p in zip(ckpt["classes"], probs)},
        "top": ckpt["classes"][top],
        "confidence": float(probs[top]),
        "valid_input": True,
    }
    # input-validity check: does this image look like the scans the model was trained on?
    if "ood" in ckpt:
        sim = float(similarity_to_training(ckpt["ood"], gate_features(x))[0])
        out["similarity"] = sim
        out["valid_input"] = sim >= ckpt["ood"]["threshold"]
    if with_cam:
        x.requires_grad_(True)
        out["cam"] = GradCAM(model)(x, top)
    return out


def overlay_cam(src, cam, size, crop=None):
    """Blend a Grad-CAM map over the (cropped, resized) input image -> PIL image."""
    import matplotlib.cm as cm

    base = load_image(src, size, crop).permute(1, 2, 0).numpy().astype(np.float32) / 255.0
    heat = cm.jet(cam)[..., :3]
    return Image.fromarray((np.clip(0.55 * base + 0.45 * heat, 0, 1) * 255).astype(np.uint8))
