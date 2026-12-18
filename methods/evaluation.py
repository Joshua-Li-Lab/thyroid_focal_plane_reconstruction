"""Foreground SSIM and one-to-one detection agreement on withheld planes.

The 51-plane mask and the sharpness ranks are used for evaluation only.
The detector functions accept externally supplied, frozen models.
"""

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn.functional import interpolate
from .reconstruction import anchors


def fixed_foreground(anchor_rgb):
    minimum = cv2.cvtColor(anchor_rgb[0], cv2.COLOR_RGB2GRAY)
    for rgb in anchor_rgb[1:]:
        np.minimum(minimum, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), out=minimum)
    _, mask = cv2.threshold(minimum, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    if not mask[5:-5, 5:-5].any():
        raise ValueError("Empty SSIM foreground")
    return mask


def gaussian(image):
    return cv2.GaussianBlur(image, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT_101)


def reference_moments(real):
    a = real.astype(np.float32) - np.float32(128)
    centered = gaussian(a)
    va = gaussian(a * a) - centered * centered
    return a, centered, va, centered + np.float32(128)


def score_plane(moments, generated, mask):
    """Return whole-field and foreground SSIM. The study reports the latter."""
    a, ac, va, ma = moments
    b = generated.astype(np.float32) - np.float32(128)
    bc = gaussian(b)
    vb = gaussian(b * b) - bc * bc
    cov = gaussian(a * b) - ac * bc
    mb = bc + np.float32(128)
    c1, c2 = np.float32(2.55**2), np.float32(7.65**2)
    two = np.float32(2)
    score = ((two * ma * mb + c1) * (two * cov + c2)) / (
        (ma * ma + mb * mb + c1) * (va + vb + c2)
    )
    center = score[5:-5, 5:-5]
    return (
        float(np.mean(cv2.mean(center)[:3])),
        float(np.mean(cv2.mean(center, mask[5:-5, 5:-5])[:3])),
    )


def sample_depths(acquired, seed):
    """Choose three depths per sharpness quartile with a fixed per-cluster seed."""
    retained = np.unique(np.concatenate([anchors(k) for k in (13, 26, 51)]))
    shared = np.setdiff1d(np.arange(255), retained)
    assert len(shared) == 194
    gray = (cv2.cvtColor(acquired[z], cv2.COLOR_RGB2GRAY) for z in shared)
    scores = [cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var() for g in gray]
    order = np.argsort(scores, kind="stable")
    rng = np.random.default_rng(seed)
    chosen = []
    for q, group in enumerate(np.array_split(order, 4), 1):
        for index in rng.choice(group, size=3, replace=False):
            chosen.append((int(shared[index]), f"Q{q}"))
    return sorted(chosen)


def cellpose_sam(model, image):
    """Single uint8 RGB plane at native size."""
    lo, hi = np.percentile(image, [1, 99], axis=(0, 1))
    x = np.clip((image.astype(np.float32) - lo) / np.maximum(hi - lo, 1), 0, 1).astype(
        np.float32
    )
    mask, _, _ = model.eval(
        x,
        channel_axis=-1,
        normalize=False,
        diameter=40,
        flow_threshold=0.4,
        cellprob_threshold=0,
        min_size=100,
        max_size_fraction=0.4,
        do_3D=False,
        batch_size=8,
    )
    return mask.astype(np.uint32)


@torch.inference_mode()
def instanseg(model, rgb):
    """Batch of uint8 RGB planes, using the brightfield nuclei model v0.1.1."""
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float()
    size = tensor.shape[-2:]
    resized = interpolate(
        tensor, scale_factor=0.135 / 0.5, mode="bilinear", align_corners=False
    )
    q = np.percentile(resized.numpy(), [0.1, 99.9], axis=(-2, -1), keepdims=True)
    low, high = torch.from_numpy(q.astype(np.float32))
    instances = model((resized - low) / (high - low + 1e-6))
    return interpolate(instances, size=size, mode="nearest")[:, 0].to(torch.int32).numpy()


def mask_pair(ref, pred):
    """Yield counts, F1 and matches. Only n_original > 0 contributes to mean F1."""
    # Non-overlapping instance labels allow a single contingency table for both thresholds.
    r = ref.ravel().astype(np.int32)
    p = pred.ravel().astype(np.int32)
    ncol = int(p.max()) + 1
    nrow = int(r.max()) + 1
    if ncol * nrow > 8_000_000:
        raise ValueError(
            "Unexpectedly many instance labels in one crop; inspect before scoring."
        )
    table = np.bincount(r * ncol + p, minlength=ncol * nrow).reshape(nrow, ncol)
    r_area, p_area = table.sum(1), table.sum(0)
    r_ids = np.flatnonzero(r_area[1:]) + 1
    p_ids = np.flatnonzero(p_area[1:]) + 1
    inter = table[np.ix_(r_ids, p_ids)]
    iou = inter / (r_area[r_ids, None] + p_area[None, p_ids] - inter)
    for threshold in (0.5, 0.75):
        nr, nc = iou.shape
        if nr and nc:
            # Maximize the match count first, then total IoU.
            a, b = linear_sum_assignment(
                -(iou >= threshold).astype(float) - iou / (2 * min(nr, nc))
            )
            keep = iou[a, b] >= threshold
            a, b = a[keep], b[keep]
        else:
            a = b = np.empty(0, dtype=int)
        yield threshold, dict(
            n_original=nr,
            n_generated=nc,
            matched=len(a),
            consistency_f1=(2 * len(a) / (nr + nc) if nr + nc else np.nan),
        ), [(int(r_ids[i]), int(p_ids[j]), float(iou[i, j])) for i, j in zip(a, b)]
