"""Canonical 64x64 sprite extraction (Python port of Go teacher preprocessing).

Shared by student training and inference:
  * clean RGBA sprite: alpha defines foreground;
  * screenshot query: estimate flat background from border mode, threshold
    color distance, keep foreground with soft coverage;
  * both: centroid + 98th-percentile radius normalization -> 64x64
    premultiplied RGB+alpha tensor (matches Go buildFeat's Mask48 frame).
"""
from __future__ import annotations
import cv2
import numpy as np


def _warp_centered(premult_rgb: np.ndarray, alpha: np.ndarray, w: int, h: int,
                   size: int = 64, margin: float = 0.45) -> np.ndarray:
    """Warp (premultiplied RGB, alpha) into a centered size x size canvas."""
    ys, xs = np.where(alpha > 0.01)
    if len(xs) == 0:
        return np.zeros((4, size, size), np.float32)
    # weights for centroid/r98 use alpha>0.5 pixels when available
    strong = alpha > 0.5
    if strong.sum() > 4:
        sy, sx = np.where(strong)
        sxs, sys_ = sx.astype(np.float32), sy.astype(np.float32)
    else:
        sxs, sys_ = xs.astype(np.float32), ys.astype(np.float32)
    cx, cy = float(sxs.mean()), float(sys_.mean())
    rad = np.hypot(sxs - cx, sys_ - cy)
    rad.sort()
    r98 = float(rad[min(len(rad) - 1, int(0.98 * len(rad)))])
    if r98 < 1e-3:
        r98 = float(rad[-1]) + 1e-3
    scale = margin * (size / 2.0) / r98
    # affine: dst = scale*(src - c) + size/2
    M = np.array([[scale, 0.0, size / 2.0 - scale * cx],
                  [0.0, scale, size / 2.0 - scale * cy]], dtype=np.float32)
    out = np.zeros((4, size, size), np.float32)
    for c in range(3):
        out[c] = cv2.warpAffine(premult_rgb[..., c], M, (size, size),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[3] = cv2.warpAffine(alpha, M, (size, size),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    np.clip(out, 0.0, 1.0, out=out)
    return out


def canonicalize_rgba(rgba: np.ndarray, size: int = 64) -> np.ndarray:
    """Clean RGBA sprite (H,W,4 uint8/float) -> [4,size,size] float32 premult + alpha."""
    arr = rgba.astype(np.float32)
    if arr.max() > 1.5:
        arr /= 255.0
    a = np.clip(arr[..., 3], 0, 1)
    rgb = arr[..., :3] * a[..., None]
    return _warp_centered(rgb, a, arr.shape[1], arr.shape[0], size=size)


def estimate_bg_mode(img_rgb_u8: np.ndarray) -> np.ndarray:
    """Go estimateBG equivalent: mode of 16-binned RGB, bin center + 8."""
    q = (img_rgb_u8 >> 4).astype(np.int32)
    key = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    vals, counts = np.unique(key, return_counts=True)
    best = int(vals[np.argmax(counts)])
    r = ((best >> 8) & 15) * 16 + 8
    g = ((best >> 4) & 15) * 16 + 8
    b = (best & 15) * 16 + 8
    return np.array([r, g, b], np.float32)


def canonicalize_query_rgb(img_rgb_u8: np.ndarray, size: int = 64,
                           thresh: float = 0.14) -> np.ndarray:
    """Screenshot RGB uint8 -> [4,size,size] canonical foreground sprite."""
    img = img_rgb_u8.astype(np.float32)
    bg = estimate_bg_mode(img_rgb_u8)
    dist = np.linalg.norm(img - bg, axis=-1) / 255.0
    alpha = np.clip((dist - thresh) / 0.10, 0.0, 1.0).astype(np.float32)
    # light morphology to heal AA pinholes (matches Go extractQuery)
    m = (alpha > 0.1).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    # Keep fully-interior connected components (drops border-touching text bands);
    # if every component touches the border, keep the largest blob.
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = m.shape
    keep = np.zeros_like(m)
    have_interior = False
    largest_i, largest_area = -1, 0
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area <= 0:
            continue
        if area > largest_area:
            largest_area, largest_i = int(area), i
        touches = x <= 0 or y <= 0 or x + cw >= w or y + ch >= h
        if not touches:
            keep[lab == i] = 1
            have_interior = True
    if not have_interior and largest_i > 0:
        keep[lab == largest_i] = 1
    alpha = alpha * keep.astype(np.float32)
    prem = (img / 255.0) * alpha[..., None]
    return _warp_centered(prem.astype(np.float32), alpha, img_rgb_u8.shape[1], img_rgb_u8.shape[0], size=size)


def load_rgba_png(path: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGBA)
    elif im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGBA)
    else:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
    return im


def load_rgb_png(path: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
