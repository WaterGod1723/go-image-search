"""Shared preprocessing for colored (multi-color / RGBA) icons."""

import numpy as np
import torch
from PIL import Image, ImageOps

CANVAS = 64
ICON_SIZE = 44
FG = np.array([0.07, 0.09, 0.15], dtype=np.float32)
BG = np.array([1.0, 1.0, 1.0], dtype=np.float32)


def image_to_foreground(im):
    """Return (rgb [H,W,3], alpha [H,W]) as float arrays in [0,1].

    Real transparency wins; otherwise estimate the background color from the
    image border and turn the color distance into an alpha mask.  RGB colors are
    kept, so multi-color icons are not flattened to a silhouette.
    """
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        alpha = arr[..., 3]
        if alpha.max() > 0.01 and alpha.min() < 0.99:
            if alpha.max() < 0.05:
                raise ValueError("image has no visible foreground")
            return arr[..., :3].copy(), alpha.astype(np.float32)

    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
    )
    bg = np.median(border, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=-1))
    hi = float(np.quantile(dist, 0.999))
    if hi < 0.04:
        raise ValueError("no foreground detected (image looks blank or low contrast)")
    alpha = np.clip((dist - 0.03 * hi) / (0.97 * hi), 0.0, 1.0).astype(np.float32)
    return rgb, alpha


def _resize_premultiplied(rgb, alpha, nw, nh):
    """Resize RGB+alpha without dark fringing from transparent pixels."""
    premul = rgb * alpha[..., None]
    arr = np.concatenate([premul, alpha[..., None]], axis=-1)
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGBA")
    im = im.resize((nw, nh), Image.LANCZOS)
    out = np.asarray(im, dtype=np.float32) / 255.0
    a = out[..., 3]
    rgb2 = out[..., :3] / np.maximum(a[..., None], 1e-6)
    rgb2 = np.clip(rgb2, 0.0, 1.0)
    rgb2[a < 1e-4] = 0.0
    return rgb2, a


def normalize_icon(rgb, alpha, canvas=CANVAS, icon_size=ICON_SIZE):
    """Crop to foreground, scale longest side to icon_size, and center on canvas."""
    ys, xs = np.where(alpha > 0.08)
    if len(xs) == 0:
        raise ValueError("no foreground detected")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = rgb[y0:y1, x0:x1]
    crop_a = alpha[y0:y1, x0:x1]
    h, w = crop_a.shape
    scale = icon_size / max(h, w)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    rgb_s, a_s = _resize_premultiplied(crop_rgb, crop_a, nw, nh)

    out_rgb = np.zeros((canvas, canvas, 3), dtype=np.float32)
    out_a = np.zeros((canvas, canvas), dtype=np.float32)
    ox = (canvas - nw) // 2
    oy = (canvas - nh) // 2
    out_rgb[oy:oy + nh, ox:ox + nw] = rgb_s
    out_a[oy:oy + nh, ox:ox + nw] = np.clip(a_s, 0.0, 1.0)
    return out_rgb, out_a


def rgba_to_pil(rgb, alpha):
    arr = np.concatenate([rgb, alpha[..., None]], axis=-1)
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGBA")


def composite_tensor(rgb, alpha, bg=None):
    """Composite a canonical colored icon over a background -> [3,64,64] tensor."""
    if bg is None:
        bg = BG
    bg = np.asarray(bg, dtype=np.float32)
    out = rgb * alpha[..., None] + bg[None, None, :] * (1.0 - alpha[..., None])
    return torch.from_numpy(out.transpose(2, 0, 1).astype(np.float32))
