"""Focal-plane inputs and interpolation. Python depths are zero-based.

The caller supplies only the retained uint8 RGB frames in increasing depth order.
The sparse array keeps the original coordinates and leaves withheld slots empty.
"""

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch.nn import functional as F


def anchors(k):
    z = np.rint(np.linspace(0, 254, k)).astype(int)
    assert len(np.unique(z)) == k and z[0] == 0 and z[-1] == 254
    return z


def bracket(z, observed):
    j = int(np.searchsorted(observed, z, side="right") - 1)
    j = min(max(j, 0), len(observed) - 2)
    a, b = int(observed[j]), int(observed[j + 1])
    t = (z - a) / (b - a)
    return j, a, b, t


def linear_at(stack, observed, z):
    j, a, b, t = bracket(z, observed)
    return (1 - t) * stack[a].astype(np.float32) / 255 + t * stack[b].astype(np.float32) / 255


def condition_2d(stack, observed, z):
    """Reads only observed frames, with a continuous target-z query."""
    j, a, b, t = bracket(z, observed)
    indices = observed[np.clip([j - 1, j, j + 1, j + 2], 0, len(observed) - 1)]
    h, w = stack.shape[1:3]
    frames = stack[indices].astype(np.float32).transpose(0, 3, 1, 2).reshape(12, h, w) / 255
    offsets = np.broadcast_to(((indices - z) / 32).astype(np.float32)[:, None, None], (4, h, w))
    scalar = np.broadcast_to(np.array([t, (b - a) / 32], np.float32)[:, None, None], (2, h, w))
    base = linear_at(stack, observed, z).transpose(2, 0, 1)
    return np.concatenate([frames, offsets, scalar, base]), base


def sparse_stack(observed_rgb):
    observed = anchors(len(observed_rgb))
    stack = np.zeros((255, *observed_rgb.shape[1:]), dtype=np.uint8)
    stack[observed] = observed_rgb
    return stack, observed


def linear_interpolation(stack, observed, z):
    return np.clip(np.rint(linear_at(stack, observed, z) * 255), 0, 255).astype(np.uint8)


def natural_cubic_spline(observed_rgb, observed_z, queries):
    """Apply the natural cubic basis to every RGB channel without spatial reduction."""
    weights = CubicSpline(observed_z, np.eye(len(observed_z)), axis=0, bc_type="natural")(
        queries
    )
    flat = observed_rgb.reshape(len(observed_z), -1)
    out = np.empty((len(queries), flat.shape[1]), np.uint8)
    for start in range(0, flat.shape[1], 8192):
        region = slice(start, start + 8192)
        interpolated = weights @ flat[:, region].astype(np.float64)
        np.rint(interpolated, out=interpolated)
        np.clip(interpolated, 0, 255, out=interpolated)
        out[:, region] = interpolated.astype(np.uint8)
    return out.reshape((len(queries),) + observed_rgb.shape[1:])


@torch.no_grad()
def zaugnet_plus(model, stack, observed, z, device):
    """Interface to the external pretrained generator in evaluation mode.

    The three RGB channels act as separate batch items. The original MPS
    backend also clamped border-mode sampling grids to [-1, 1].
    """
    h, w = stack.shape[1:3]
    _, lo, hi, t = bracket(int(z), observed)
    pair = np.stack([stack[lo].transpose(2, 0, 1), stack[hi].transpose(2, 0, 1)], axis=1)
    x = torch.from_numpy(np.ascontiguousarray(pair)).to(device, dtype=torch.float32) / 255
    x = F.pad(x, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")
    result = model(x, DPM=float(t), gt_bool=False)[2][2]
    rgb = result[:, 0, :h, :w].cpu().numpy().transpose(1, 2, 0)
    return np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)
