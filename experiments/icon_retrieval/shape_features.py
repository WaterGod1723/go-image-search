"""Handcrafted shape features extracted before network downsampling."""

import math

import torch
import torch.nn.functional as F


def sobel_gradients(images):
    """Return (gx, gy) gradients on grayscale luminance.

    images: [B,3,H,W] float in [0,1].  Gradients are computed at the given
    resolution; callers may compute them on a high-resolution crop before
    pooling to the network grid.
    """
    if images.shape[1] == 1:
        gray = images[:, 0]
    else:
        gray = (0.299 * images[:, 0] + 0.587 * images[:, 1] +
                0.114 * images[:, 2])
    kx = torch.tensor([[-1.0, 0.0, 1.0],
                       [-2.0, 0.0, 2.0],
                       [-1.0, 0.0, 1.0]], dtype=gray.dtype,
                      device=gray.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray[:, None], kx, padding=1)
    gy = F.conv2d(gray[:, None], ky, padding=1)
    return gx, gy


def hog_descriptor(images, cells=8, bins=9, eps=1e-6):
    """Unsigned-gradient HOG with soft orientation binning.

    The descriptor is computed on the input resolution and then pooled into a
    fixed cells x cells grid.  This allows a high-resolution screenshot crop
    and a 64x64 gallery icon to produce the same-dimensional descriptor while
    keeping pre-downsampling edge information.
    """
    gx, gy = sobel_gradients(images)
    gx, gy = gx[:, 0], gy[:, 0]
    mag = torch.sqrt(gx * gx + gy * gy + eps)
    theta = torch.remainder(torch.atan2(gy, gx), math.pi)
    centers = (torch.arange(bins, device=images.device,
                           dtype=images.dtype) + 0.5) * (math.pi / bins)
    diff = (theta[..., None] - centers).abs()
    diff = torch.minimum(diff, math.pi - diff)
    weights = (1.0 - diff / (math.pi / bins)).clamp(min=0.0)
    votes = (mag[..., None] * weights).permute(0, 3, 1, 2)
    votes = F.adaptive_avg_pool2d(votes, (cells, cells))
    desc = votes.permute(0, 2, 3, 1).reshape(images.shape[0], cells * cells, bins)
    if cells % 2 == 0:
        b = cells // 2
        blocks = desc.reshape(images.shape[0], b, 2, b, 2, bins)
        blocks = blocks.permute(0, 1, 3, 2, 4, 5).reshape(
            images.shape[0], b * b, 4 * bins)
        blocks = F.normalize(blocks, dim=-1, eps=eps)
        return F.normalize(blocks.flatten(1), dim=-1, eps=eps)
    return F.normalize(desc.flatten(1), dim=-1, eps=eps)
