"""Handcrafted image features for the multi-branch retrieval experiment.

All descriptors operate on the same canonical 64x64 query crop / gallery icon
and return one L2-normalised row vector per image.  The feature groups are
intentionally independent so they can be projected by separate small networks.
"""

import math

import torch
import torch.nn.functional as F

from shape_features import hog_descriptor


def _border_bg(images, eps=1e-6):
    """Estimate the canvas background from the four corners of each image."""
    corners = torch.stack([
        images[:, :, 0, 0], images[:, :, 0, -1],
        images[:, :, -1, 0], images[:, :, -1, -1],
    ], dim=-1)                                              # [B,3,4]
    return corners.median(dim=-1).values


def foreground_weight(images, eps=0.06, width=0.16):
    """Soft foreground membership from colour distance to the canvas border."""
    bg = _border_bg(images)
    diff = (images - bg[:, :, None, None]).abs().mean(dim=1)
    return ((diff - eps) / width).clamp(0.0, 1.0)


def _rgb_to_hsv(images, eps=1e-6):
    r, g, b = images[:, 0], images[:, 1], images[:, 2]
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    delta = maxc - minc
    sat = delta / (maxc + eps)
    val = maxc
    hue = torch.zeros_like(maxc)
    nz = delta > eps
    rmax = nz & (maxc == r)
    gmax = nz & (maxc == g) & ~rmax
    bmax = nz & ~rmax & ~gmax
    hue = torch.where(rmax, ((g - b) / (delta + eps)) % 6.0, hue)
    hue = torch.where(gmax, (b - r) / (delta + eps) + 2.0, hue)
    hue = torch.where(bmax, (r - g) / (delta + eps) + 4.0, hue)
    hue = (hue / 6.0) % 1.0
    return hue, sat, val


def _weighted_hist(values, weights, bins, eps=1e-6):
    """Soft histogram of values in [0,1) with per-pixel weights."""
    idx = (values * bins).floor().long().clamp(0, bins - 1)
    onehot = F.one_hot(idx, bins).to(weights.dtype)         # [B,H,W,bins]
    hist = (onehot * weights[..., None]).sum(dim=(1, 2))
    denom = weights.sum(dim=(1, 2))[:, None] + eps
    return hist / denom


def color_descriptor(images, cells=4, eps=1e-6):
    """Foreground colour statistics and HSV histograms.

    Background is suppressed by the border-colour foreground weight, so a
    query crop and a clean gallery icon are compared on their icon pixels.
    """
    fg = foreground_weight(images)
    w = fg[:, None]
    frac = F.adaptive_avg_pool2d(w, (cells, cells)).flatten(1)
    means, stds = [], []
    for c in range(3):
        x = images[:, c:c + 1]
        wsum = F.adaptive_avg_pool2d(w, (cells, cells)) + eps
        mean = F.adaptive_avg_pool2d(w * x, (cells, cells)) / wsum
        second = F.adaptive_avg_pool2d(w * x * x, (cells, cells)) / wsum
        std = (second - mean * mean).clamp_min(0.0).sqrt()
        means.append(mean.flatten(1))
        stds.append(std.flatten(1))

    wsum_global = fg.sum(dim=(1, 2)) + eps
    mean_rgb = (images * fg[:, None]).sum(dim=(2, 3)) / wsum_global[:, None]
    second_rgb = (images * images * fg[:, None]).sum(dim=(2, 3)) / wsum_global[:, None]
    std_rgb = (second_rgb - mean_rgb * mean_rgb).clamp_min(0.0).sqrt()

    hue, sat, val = _rgb_to_hsv(images)
    # Hue is only meaningful for saturated pixels; greyscale icons get a zero
    # hue histogram instead of a random one.
    hue_w = fg * (sat > 0.10).to(fg.dtype)
    hue_hist = _weighted_hist(hue, hue_w, 8, eps)
    sat_hist = _weighted_hist(sat, fg, 4, eps)
    val_hist = _weighted_hist(val, fg, 4, eps)

    desc = torch.cat([
        frac,
        *means,
        *stds,
        mean_rgb,
        std_rgb,
        hue_hist,
        sat_hist,
        val_hist,
    ], dim=1)
    return F.normalize(desc, dim=1, eps=eps)


def shape_descriptor(images, cells=4, rings=8, eps=1e-6):
    """Coarse silhouette geometry: bbox, occupancy, radial rings, projections."""
    fg = foreground_weight(images)[:, None]                # [B,1,H,W]
    _, _, h, w = fg.shape
    device, dtype = fg.device, fg.dtype
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
        indexing="ij",
    )
    xx = xx[None, None]
    yy = yy[None, None]
    mask = (fg > 0.35).to(dtype)
    total = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
    cx = (mask * xx).sum(dim=(1, 2, 3)) / total
    cy = (mask * yy).sum(dim=(1, 2, 3)) / total
    big = torch.full_like(mask, 1e9)
    xmin = torch.where(mask > 0, xx, big).flatten(1).amin(dim=1)
    xmax = torch.where(mask > 0, xx, -big).flatten(1).amax(dim=1)
    ymin = torch.where(mask > 0, yy, big).flatten(1).amin(dim=1)
    ymax = torch.where(mask > 0, yy, -big).flatten(1).amax(dim=1)
    empty = mask.sum(dim=(1, 2, 3)) < 1.0
    bw = torch.where(empty, torch.zeros_like(xmax), (xmax - xmin).clamp_min(0.0))
    bh = torch.where(empty, torch.zeros_like(ymax), (ymax - ymin).clamp_min(0.0))
    aspect = bw / (bh + eps)

    frac = fg.mean(dim=(1, 2, 3))[:, None]
    occupancy = F.adaptive_avg_pool2d(fg, (cells, cells)).flatten(1)

    radius = (xx * xx + yy * yy).sqrt() / math.sqrt(2.0)
    ring_feats = []
    for i in range(rings):
        lo, hi = i / rings, (i + 1) / rings
        rm = ((radius >= lo) & (radius < hi)).to(dtype)
        ring_feats.append((fg * rm).sum(dim=(1, 2, 3)) /
                          (rm.sum() + eps))
    ring_feats = torch.stack(ring_feats, dim=1)

    hproj = F.adaptive_avg_pool2d(fg, (8, 1)).flatten(1)
    vproj = F.adaptive_avg_pool2d(fg, (1, 8)).flatten(1)

    desc = torch.cat([
        frac,
        cx[:, None], cy[:, None],
        bw[:, None], bh[:, None], aspect[:, None],
        occupancy, ring_feats, hproj, vproj,
    ], dim=1)
    return F.normalize(desc, dim=1, eps=eps)


def mean_saturation(images):
    _, sat, _ = _rgb_to_hsv(images)
    return sat.mean(dim=(1, 2))


@torch.no_grad()
def compute_manual_features(images, chunk=256):
    """Return dict of HOG / colour / shape descriptors for an image tensor.

    ``images`` may be uint8 [0,255] or float [0,1]; both are converted to
    float [0,1] first.  Computation is done in chunks to keep memory bounded.
    """
    if images.dtype == torch.uint8:
        images = images.float().div(255)
    else:
        images = images.float()
    out = {"hog": [], "color": [], "shape": []}
    for s in range(0, images.shape[0], chunk):
        x = images[s:s + chunk]
        out["hog"].append(hog_descriptor(x))
        out["color"].append(color_descriptor(x))
        out["shape"].append(shape_descriptor(x))
    return {k: torch.cat(v, 0) for k, v in out.items()}
