"""Training examples and the slide-source classifier.

Each in-memory record has an RGB stack (array), slide key (slide_name)
and source label (y, 1 for tumor and 0 for normal). Sample within one
partition at a time. For reconstruction, the target plane supplies supervision only.
"""

from dataclasses import dataclass
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from .reconstruction import anchors, bracket, condition_2d


@dataclass(frozen=True)
class Settings:
    patch: int = 128
    recon_batch: int = 8
    train_ks: tuple = (51, 26, 13)
    validation_k: int | None = None
    classifier_batch: int = 4
    train_bag: int = 8
    max_side: int = 256
    classifier_side: int = 224
    feature_batch: int = 32


def choose(data, rng):
    label = int(rng.integers(2))
    ss = sorted({r["slide_name"] for r in data if r["y"] == label})
    slide = ss[int(rng.integers(len(ss)))]
    subset = [r for r in data if r["slide_name"] == slide]
    return subset[int(rng.integers(len(subset)))]


def recon_batch(data, rng, a, d):
    cc = []
    bb = []
    yy = []
    for _ in range(a.recon_batch):
        stack = choose(data, rng)["array"]
        h, w = stack.shape[1:3]
        ks = a.train_ks
        k = a.validation_k
        if k is None:
            k = int(rng.choice(ks)) if len(ks) > 1 else ks[0]
        obs = anchors(k)
        z = int(rng.choice(np.setdiff1d(np.arange(255), obs)))
        for _ in range(8):
            y = int(rng.integers(max(1, h - a.patch + 1)))
            x = int(rng.integers(max(1, w - a.patch + 1)))
            _, lo, hi, t = bracket(z, obs)
            if stack[lo, y : y + a.patch, x : x + a.patch].mean() < 220:
                break
        crop = stack[:, y : y + a.patch, x : x + a.patch]
        if crop.shape[1] < a.patch or crop.shape[2] < a.patch:
            crop = np.pad(
                crop,
                (
                    (0, 0),
                    (0, max(0, a.patch - crop.shape[1])),
                    (0, max(0, a.patch - crop.shape[2])),
                    (0, 0),
                ),
                constant_values=255,
            )
        c, b = condition_2d(crop, obs, z)
        target = crop[z].transpose(2, 0, 1).astype(np.float32) / 255
        for axis in [-1, -2]:
            if rng.random() < 0.5:
                c = np.flip(c, axis)
                b = np.flip(b, axis)
                target = np.flip(target, axis)
        cc.append(c.copy())
        bb.append(b.copy())
        yy.append(target.copy())
    return [torch.from_numpy(np.stack(t)).to(d) for t in [cc, bb, yy]]


class ClusterClassifier(nn.Module):
    """Shared frame CNN; mean feature pooling over any number of focal planes."""

    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.head = nn.Linear(self.encoder.fc.in_features, 1)
        self.encoder.fc = nn.Identity()

    def features(self, x):
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        return self.encoder(x)

    def forward(self, x):
        b, z, c, h, w = x.shape
        f = self.features(x.reshape(b * z, c, h, w)).reshape(b, z, -1).mean(1)
        return self.head(f).squeeze(-1)


def letterbox(img, side):
    h, w = img.shape[:2]
    scale = side / max(h, w)
    hh, ww = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    im = cv2.resize(img, (ww, hh), interpolation=interp)
    out = np.full((side, side, 3), 255, np.uint8)
    y, x = (side - hh) // 2, (side - ww) // 2
    out[y : y + hh, x : x + ww] = im
    return out


def frame_tensor(frames, a, d):
    # Both training and test frames use the same two-stage resizing.
    data = (
        np.stack([letterbox(letterbox(x, a.max_side), a.classifier_side) for x in frames])
        .transpose(0, 3, 1, 2)
        .copy()
    )
    return torch.from_numpy(data).to(d, dtype=torch.float32) / 255


def class_batch(data, rng, a, d):
    xx = []
    yy = []
    for _ in range(a.classifier_batch):
        r = choose(data, rng)
        z = np.sort(rng.choice(255, a.train_bag, replace=False))
        images = r["array"][z].copy()
        if rng.random() < 0.5:
            images = images[:, :, ::-1].copy()
        xx.append(frame_tensor(images, a, d))
        yy.append(r["y"])
    return torch.stack(xx), torch.tensor(yy, dtype=torch.float32, device=d)


@torch.no_grad()
def class_probability(model, frames, a, d):
    model.eval()
    total = None
    count = 0
    for i in range(0, len(frames), a.feature_batch):
        f = model.features(frame_tensor(frames[i : i + a.feature_batch], a, d)).sum(0)
        total = f if total is None else total + f
        count += min(a.feature_batch, len(frames) - i)
    return float(model.head((total / count)[None]).sigmoid().item())
