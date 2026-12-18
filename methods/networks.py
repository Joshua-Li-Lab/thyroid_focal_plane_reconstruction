"""The three locally trained reconstruction networks and their shared loss.

condition_2d in reconstruction.py supplies 21 channels per target plane:
four RGB planes, four depth offsets, the fractional position, the interval
and the linear RGB estimate. All networks predict a correction to that estimate.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, a, b, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(b, b, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return self.net(x)


class UNet25D(nn.Module):
    def __init__(self, channels=21, width=32, dropout=0.05, zero_head=True):
        super().__init__()
        self.a = Block(channels, width, dropout)
        self.b = Block(width, width * 2, dropout)
        self.c = Block(width * 2, width * 4, dropout)
        self.d = Block(width * 6, width * 2, dropout)
        self.e = Block(width * 3, width, dropout)
        self.head = nn.Conv2d(width, 3, 1)
        if zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.avg_pool2d(a, 2))
        c = self.c(F.avg_pool2d(b, 2))
        d = self.d(
            torch.cat(
                [F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b],
                1,
            )
        )
        e = self.e(
            torch.cat(
                [F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a],
                1,
            )
        )
        return self.head(e)


class EquivalentConv3D(nn.Conv3d):
    """Exact dense 3D convolution expressed as a 2D convolution on depth windows.

    This avoids slow native MPS conv3d while preserving the weights and receptive field.
    Only supports stride=1, unit dilation and groups=1, as used in this model.
    """

    def forward(self, x):
        n, c, z, h, w = x.shape
        kd, kh, kw = self.kernel_size
        pd, ph, pw = self.padding
        if pd:
            x = torch.cat([x.new_zeros(n, c, pd, h, w), x, x.new_zeros(n, c, pd, h, w)], 2)
        windows = x.unfold(2, kd, 1).permute(0, 2, 1, 5, 3, 4).reshape(n * z, c * kd, h, w)
        y = F.conv2d(
            windows,
            self.weight.reshape(self.out_channels, c * kd, kh, kw),
            self.bias,
            padding=(ph, pw),
        )
        return y.reshape(n, z, self.out_channels, h, w).transpose(1, 2)


def pool_xy(x):
    n, c, z, h, w = x.shape
    return (
        F.avg_pool2d(x.transpose(1, 2).reshape(n * z, c, h, w), 2)
        .reshape(n, z, c, h // 2, w // 2)
        .transpose(1, 2)
    )


def resize_xy(x, shape):
    n, c, z, h, w = x.shape
    return (
        F.interpolate(
            x.transpose(1, 2).reshape(n * z, c, h, w),
            size=shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        .reshape(n, z, c, *shape[-2:])
        .transpose(1, 2)
    )


class Block3D(nn.Module):
    def __init__(self, a, c):
        super().__init__()
        self.net = nn.Sequential(
            EquivalentConv3D(a, c, 3, padding=1),
            nn.LeakyReLU(0.1),
            EquivalentConv3D(c, c, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Dropout3d(0.05),
        )

    def forward(self, x):
        return self.net(x)


class LocalUNet3D(nn.Module):
    def __init__(self, width=18):
        super().__init__()
        self.a = Block3D(7, width)
        self.b = Block3D(width, 2 * width)
        self.c = Block3D(2 * width, 4 * width)
        self.d = Block3D(6 * width, 2 * width)
        self.e = Block3D(3 * width, width)
        self.head = EquivalentConv3D(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        a = self.a(x)
        b1 = self.b(pool_xy(a))
        c = self.c(pool_xy(b1))
        d = self.d(torch.cat([resize_xy(c, b1.shape), b1], 1))
        e = self.e(torch.cat([resize_xy(d, a.shape), a], 1))
        return self.head(e)[:, :, 2]


def volumetric(c):
    """B,21,H,W -> B,7,5,H,W: prev,left,linear query,right,next.

    Nonuniform real z distances are encoded; depth-axis pooling is disabled.
    RGB, relative z/32, observed flag, interval/32, query fraction t.
    This is an information-preserving reshaping of the original 2.5D condition.
    """
    frames = c[:, :12].reshape(c.shape[0], 4, 3, *c.shape[-2:]).transpose(1, 2)
    rgb = torch.cat([frames[:, :, :2], c[:, 18:21, None], frames[:, :, 2:]], 2)
    offsets = torch.cat(
        [
            c[:, 12:14, None].transpose(1, 2),
            torch.zeros_like(c[:, 16:17, None]),
            c[:, 14:16, None].transpose(1, 2),
        ],
        2,
    )
    mask = torch.ones_like(offsets)
    mask[:, :, 2] = 0
    gap = c[:, 17:18, None].expand(-1, -1, 5, -1, -1)
    t = c[:, 16:17, None].expand_as(gap)
    return torch.cat([rgb, offsets, mask, gap, t], 1)


def residual(model, c):
    t = c[:, 16:17]
    return 0.2 * t * (1 - t) * model(volumetric(c))


class ConvBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


class WindowAttention(nn.Module):
    """Non-overlapping 8 x 8 windows at half the input width and height."""

    def __init__(self, width=64, window=8):
        super().__init__()
        self.window = window
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ffnorm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )

    def forward(self, x):
        n, c, h, w = x.shape
        s = self.window
        ph, pw = (-h) % s, (-w) % s
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        hh, ww = x.shape[-2:]
        t = (
            x.reshape(n, c, hh // s, s, ww // s, s)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(-1, s * s, c)
        )
        q = self.norm(t)
        t = t + self.attn(q, q, q, need_weights=False)[0]
        t = t + self.ff(self.ffnorm(t))
        return (
            t.reshape(n, hh // s, ww // s, s, s, c)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(n, c, hh, ww)[..., :h, :w]
        )


class FocalTransformer(nn.Module):
    def __init__(self, width=52):
        super().__init__()
        self.enc0 = ConvBlock(21, width)
        self.enc1 = ConvBlock(width, width * 2)
        self.mid = nn.Sequential(WindowAttention(width * 2), WindowAttention(width * 2))
        self.dec = ConvBlock(width * 3, width)
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, cond):
        a = self.enc0(cond)
        b = self.mid(self.enc1(F.avg_pool2d(a, 2)))
        y = self.dec(
            torch.cat(
                [a, F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)],
                1,
            )
        )
        return 0.2 * cond[:, 16:17] * (1 - cond[:, 16:17]) * self.head(y)


def reconstruct_plane(model, cond):
    """Map a batch of conditions to RGB in [0, 1]. Use eval mode for scoring."""
    h, w = cond.shape[-2:]
    x = F.pad(cond, (0, (-w) % 4, 0, (-h) % 4), mode="replicate")
    if isinstance(model, UNet25D):
        t = x[:, 16:17]
        correction = 0.2 * t * (1 - t) * model(x)
    elif isinstance(model, LocalUNet3D):
        correction = residual(model, x)
    elif isinstance(model, FocalTransformer):
        correction = model(x)
    else:
        raise TypeError("Unknown reconstruction network")
    return (x[:, 18:21] + correction).clamp(0, 1)[:, :, :h, :w]


def to_rgb(prediction):
    """Convert a BCHW prediction to a batch of native 8-bit RGB planes for scoring."""
    rgb = prediction.detach().cpu().numpy().transpose(0, 2, 3, 1)
    return np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)


def image_loss(p, y, teacher, task_weight=0.02):
    """Pixel MAE, gradient MAE and cosine distance in the frozen classifier."""
    loss = (p - y).abs().mean()
    loss = loss + 0.4 * (
        (p[:, :, :, 1:] - p[:, :, :, :-1] - y[:, :, :, 1:] + y[:, :, :, :-1]).abs().mean()
        + (p[:, :, 1:, :] - p[:, :, :-1, :] - y[:, :, 1:, :] + y[:, :, :-1, :]).abs().mean()
    )
    if teacher is not None:
        with torch.no_grad():
            fy = F.normalize(teacher.features(y), dim=1)
        fp = F.normalize(teacher.features(p), dim=1)
        loss = loss + task_weight * (1 - (fp * fy).sum(1)).mean()
    return loss
