"""Synthetic view generation for icon contrastive learning.

All geometry is done on GPU with affine_grid + grid_sample from stored alpha masks.
"""

import math

import torch
import torch.nn.functional as F

CANVAS = 64

# Light backgrounds and dark/saturated foregrounds; a view picks its own pair.
BG_PALETTE = torch.tensor([
    [1.00, 1.00, 1.00],
    [0.96, 0.96, 0.97],
    [0.92, 0.92, 0.93],
    [0.98, 0.96, 0.90],
    [0.90, 0.94, 0.99],
    [0.94, 0.92, 0.98],
    [0.93, 0.97, 0.94],
    [0.99, 0.95, 0.95],
])

FG_PALETTE = torch.tensor([
    [0.07, 0.09, 0.15],
    [0.10, 0.25, 0.60],
    [0.75, 0.15, 0.15],
    [0.08, 0.45, 0.20],
    [0.45, 0.20, 0.65],
    [0.85, 0.35, 0.05],
    [0.05, 0.45, 0.55],
    [0.60, 0.10, 0.35],
])


def _luminance(rgb):
    """rgb: [..., 3] -> [...] standard relative luminance."""
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def sample_contrast_fg(bg, gen, device):
    """Sample per-sample random foreground colors that contrast with bg luminance.

    Dark backgrounds get light fg, light backgrounds get dark fg.  Within that
    polarity each channel is perturbed independently so hue stays arbitrary.
    """
    b = bg.shape[0]
    dev = bg.device
    lum = _luminance(bg)
    t = torch.rand(b, generator=gen).to(dev)
    # light fg on dark bg, dark fg on light bg; leave >= ~0.25 luminance gap
    target = torch.where(lum < 0.5, 0.75 + 0.25 * t, 0.03 + 0.25 * t)
    chroma = (torch.rand(b, 3, generator=gen).to(dev) - 0.5) * 0.20
    return (target[:, None] + chroma).clamp(0, 1)


def sample_broad_colors(b, gen, device, grayscale_prob=0.15):
    """Sample palette-free (bg, fg) colors: arbitrary RGB, dark/light themes, gray."""
    style = torch.rand(b, generator=gen).to(device)
    u = torch.rand(b, 3, generator=gen).to(device)
    bg_light = 0.70 + 0.30 * u
    bg_dark = 0.02 + 0.26 * u
    bg = torch.where(
        style[:, None] < 0.35,
        bg_light,
        torch.where(style[:, None] < 0.70, bg_dark, u),
    )
    fg = sample_contrast_fg(bg, gen, device)
    if grayscale_prob > 0:
        gray = (torch.rand(b, generator=gen).to(device) < grayscale_prob)[:, None]
        bg = torch.where(gray, _luminance(bg)[:, None].expand(-1, 3), bg)
        fg = torch.where(gray, _luminance(fg)[:, None].expand(-1, 3), fg)
    return bg, fg


def sample_geometry(
    b,
    gen,
    device,
    max_angle=360.0,
    scale_range=(0.85, 1.10),
    max_shift=0.08,
    clean_prob=0.25,
):
    """Return (cos, sin, scale, tx, ty) tensors in normalized canvas coords.

    The forward transform is p_out = s * R(theta) p_in + t.  tx, ty are in
    normalized coordinates ([-1, 1] spans the canvas).
    """
    def rand(shape, lo, hi):
        return torch.rand(shape, generator=gen).to(device) * (hi - lo) + lo

    identity = torch.rand(b, generator=gen).to(device) < clean_prob
    theta = rand((b,), -math.pi, math.pi) * (max_angle / 360.0)
    theta = torch.where(identity, torch.zeros_like(theta), theta)
    log_scale = rand((b,), math.log(scale_range[0]), math.log(scale_range[1]))
    scale = torch.exp(log_scale)
    scale = torch.where(identity, torch.ones_like(scale), scale)
    tx = rand((b,), -max_shift, max_shift)
    ty = rand((b,), -max_shift, max_shift)
    tx = torch.where(identity, torch.zeros_like(tx), tx)
    ty = torch.where(identity, torch.zeros_like(ty), ty)
    return torch.cos(theta), torch.sin(theta), scale, tx, ty


def inverse_affine(cos, sin, scale, tx, ty):
    # q = R(-theta) (p - t) / s  -> q = A p + b
    a00 = cos / scale
    a01 = sin / scale
    a10 = -sin / scale
    a11 = cos / scale
    b0 = -(a00 * tx + a01 * ty)
    b1 = -(a10 * tx + a11 * ty)
    theta = torch.stack(
        [
            torch.stack([a00, a01, b0], dim=-1),
            torch.stack([a10, a11, b1], dim=-1),
        ],
        dim=1,
    )
    return theta


def warp_mask(mask, theta):
    grid = F.affine_grid(theta, size=(mask.shape[0], 1, CANVAS, CANVAS), align_corners=False)
    return F.grid_sample(mask, grid, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0, 1)


def make_views(masks, indices, gen, device, clean_prob=0.25, max_shift=0.08,
               scale_range=(0.85, 1.10), neutral=False, deterministic=False,
               return_geom=False, bg_palette=None, fg_palette=None,
               color_mode="palette", paired_palette=False):
    """Generate two RGB views for each icon index.

    neutral=True uses a fixed black-on-white palette (for evaluation).
    deterministic=True uses identity geometry (for gallery embeddings).
    return_geom=True also returns per-view (cos, sin, scale, tx, ty) tensors.
    bg_palette / fg_palette optionally override the color palettes.
    color_mode="broad" ignores the palettes and samples arbitrary/dark/light/gray
    color pairs (see sample_broad_colors) independently for each view.
    paired_palette=True pairs fg_palette[i] with bg_palette[i] instead of
    sampling them independently.
    Returns tensor [2*B, 3, 64, 64] in view-major order: [v0 batch, v1 batch].
    """
    alpha0 = masks[indices].to(device)  # [B,1,H,W]
    b = alpha0.shape[0]
    if neutral:
        bg = torch.ones(b, 3, device=device)
        fg = torch.tensor([0.07, 0.09, 0.15], device=device).expand(b, 3)
    views = []
    geoms = []
    for _ in range(2):
        if deterministic:
            cos = torch.ones(b, device=device)
            sin = torch.zeros(b, device=device)
            scale = torch.ones(b, device=device)
            tx = torch.zeros(b, device=device)
            ty = torch.zeros(b, device=device)
        else:
            cos, sin, scale, tx, ty = sample_geometry(
                b, gen, device, scale_range=scale_range,
                max_shift=max_shift, clean_prob=clean_prob,
            )
        theta = inverse_affine(cos, sin, scale, tx, ty)
        a = warp_mask(alpha0, theta)
        if not neutral:
            if color_mode == "broad":
                bg, fg = sample_broad_colors(b, gen, device)
            else:
                bg_pal = BG_PALETTE if bg_palette is None else bg_palette
                fg_pal = FG_PALETTE if fg_palette is None else fg_palette
                bg_idx = torch.randint(0, len(bg_pal), (b,), generator=gen).to(device)
                if paired_palette:
                    fg_idx = bg_idx % len(fg_pal)
                else:
                    fg_idx = torch.randint(0, len(fg_pal), (b,), generator=gen).to(device)
                bg = bg_pal.to(device)[bg_idx]
                fg = fg_pal.to(device)[fg_idx]
        rgb = a * fg[:, :, None, None] + (1 - a) * bg[:, :, None, None]
        views.append(rgb)
        geoms.append((cos, sin, scale, tx, ty))
    images = torch.cat(views, dim=0)
    if return_geom:
        return images, geoms
    return images


def sample_color_bg(b, gen, device):
    """Background colors for colored icons: white, light, dark, or arbitrary RGB."""
    style = torch.rand(b, generator=gen).to(device)
    u = torch.rand(b, 3, generator=gen).to(device)
    white = torch.ones(b, 3, device=device)
    light = 0.70 + 0.30 * u
    dark = 0.02 + 0.26 * u
    return torch.where(
        style[:, None] < 0.20,
        white,
        torch.where(style[:, None] < 0.45, light, torch.where(style[:, None] < 0.75, dark, u)),
    )


def make_color_views(rgb, alpha, indices, gen, device, clean_prob=0.25, max_shift=0.08,
                     scale_range=(0.85, 1.10), deterministic=False, return_geom=False,
                     bg_color=None, grayscale_prob=0.0):
    """Generate two transformed views of multi-color RGBA icons.

    rgb:   [N,3,64,64] float in [0,1] (straight color)
    alpha: [N,1,64,64] float in [0,1]
    Images are warped premultiplied so transparent edges do not bleed black.
    bg_color=None samples a random broad background per view; pass a [3] or
    [B,3] tensor for a fixed background (e.g. white for the gallery).
    """
    rgb0 = rgb[indices].to(device)
    alpha0 = alpha[indices].to(device)
    b = alpha0.shape[0]
    premul = rgb0 * alpha0
    views = []
    geoms = []
    for _ in range(2):
        if deterministic:
            cos = torch.ones(b, device=device)
            sin = torch.zeros(b, device=device)
            scale = torch.ones(b, device=device)
            tx = torch.zeros(b, device=device)
            ty = torch.zeros(b, device=device)
        else:
            cos, sin, scale, tx, ty = sample_geometry(
                b, gen, device, scale_range=scale_range,
                max_shift=max_shift, clean_prob=clean_prob,
            )
        theta = inverse_affine(cos, sin, scale, tx, ty)
        grid = F.affine_grid(theta, size=(b, 4, CANVAS, CANVAS), align_corners=False)
        inp = torch.cat([premul, alpha0], dim=1)
        warped = F.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        wa = warped[:, 3:4].clamp(0, 1)
        wp = warped[:, :3]

        if bg_color is None:
            bg = sample_color_bg(b, gen, device)
        else:
            bg = bg_color.to(device)
            if bg.dim() == 1:
                bg = bg[None, :].expand(b, 3)
            else:
                bg = bg[:b]
        out = wp + bg[:, :, None, None] * (1.0 - wa)

        if grayscale_prob > 0 and not deterministic:
            gm = (torch.rand(b, generator=gen).to(device) < grayscale_prob)[:, None, None, None]
            w = torch.tensor([0.299, 0.587, 0.114], device=device)[None, :, None, None]
            gray = (out * w).sum(dim=1, keepdim=True).expand_as(out)
            out = torch.where(gm, gray, out)

        views.append(out)
        geoms.append((cos, sin, scale, tx, ty))
    images = torch.cat(views, dim=0)
    if return_geom:
        return images, geoms
    return images


def add_random_distractor(images, distractor_masks, gen, device, prob=0.4,
                          color_mode="palette"):
    """Add a random solid occluder or a second random icon to each view.

    images: [N, 3, 64, 64] on device.  distractor_masks: [K, 1, 64, 64] on CPU.
    Applied independently to each view so the encoder sees clean<->noisy pairs.
    """
    n = images.shape[0]
    selected = torch.rand(n, generator=gen) < prob
    ids = selected.nonzero(as_tuple=False).squeeze(1).tolist()
    if not ids:
        return images

    out = images.clone()
    fg_palette = FG_PALETTE.to(device)
    corner_bg = images[:, :, 0, 0]
    broad_fg = sample_contrast_fg(corner_bg, gen, device) if color_mode == "broad" else None
    for i in ids:
        if torch.randint(0, 2, (1,), generator=gen).item() == 0:
            # solid occlusion patch, biased toward the central icon area
            size = int(torch.randint(10, 23, (1,), generator=gen).item())
            cx = int(torch.randint(18, 47, (1,), generator=gen).item())
            cy = int(torch.randint(18, 47, (1,), generator=gen).item())
            x0 = max(0, min(CANVAS - size, cx - size // 2))
            y0 = max(0, min(CANVAS - size, cy - size // 2))
            color = (0.15 + 0.8 * torch.rand(3, generator=gen)).to(device)
            if broad_fg is not None:
                color = broad_fg[i]
            out[i, :, y0:y0 + size, x0:x0 + size] = color[:, None, None]
        else:
            # second random icon anywhere on the canvas
            size = int(torch.randint(14, 23, (1,), generator=gen).item())
            mask = distractor_masks[int(torch.randint(0, distractor_masks.shape[0], (1,), generator=gen).item())]
            small = F.interpolate(
                mask[None].to(device), size=(size, size), mode="bilinear", align_corners=False
            )[0, 0]
            x0 = int(torch.randint(0, CANVAS - size + 1, (1,), generator=gen).item())
            y0 = int(torch.randint(0, CANVAS - size + 1, (1,), generator=gen).item())
            if broad_fg is not None:
                color = broad_fg[i]
            else:
                color = fg_palette[int(torch.randint(0, len(FG_PALETTE), (1,), generator=gen).item())]
            crop = out[i, :, y0:y0 + size, x0:x0 + size]
            out[i, :, y0:y0 + size, x0:x0 + size] = small * color[:, None, None] + (1 - small) * crop
    return out
