"""Vectorised query construction and front-network helpers for M2-M4."""

import torch
import torch.nn.functional as F

from front_net import (
    CANVAS, ICON_SIZE, screenshot_to_letterbox_tensor, map_letterbox_box,
)


def build_query_batch(shots, boxes, bg=None, invert=None, use_bg=True,
                      canvas=CANVAS, icon_size=ICON_SIZE):
    """Build canonical 64x64 queries for a batch of 64x64 screenshots.

    shots: [B,3,C,C] float [0,1]
    boxes: [B,4] normalized cx,cy,w,h
    bg: [B,3] predicted/known background RGB in [0,1]
    invert: [B] bool/float; reverse contrast polarity for monochrome queries.
    """
    b = shots.shape[0]
    device, dtype = shots.device, shots.dtype
    boxes = boxes.to(device=device, dtype=dtype).clamp(min=1e-4)
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    s = torch.maximum(w, h) * (canvas / float(icon_size))
    theta = torch.zeros(b, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = s
    theta[:, 1, 1] = s
    theta[:, 0, 2] = 2.0 * cx - 1.0
    theta[:, 1, 2] = 2.0 * cy - 1.0
    grid = F.affine_grid(theta, size=(b, 3, canvas, canvas), align_corners=False)
    sampled = F.grid_sample(shots, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)
    in_bounds = ((grid[..., 0].abs() <= 1.0) & (grid[..., 1].abs() <= 1.0)).to(dtype)
    coords = torch.linspace(-1.0 + 1.0 / canvas, 1.0 - 1.0 / canvas,
                            canvas, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    mask = ((xx.abs()[None, :, :] <= (w / s)[:, None, None]) &
            (yy.abs()[None, :, :] <= (h / s)[:, None, None])).to(dtype)
    mask = mask * in_bounds
    if use_bg and bg is not None:
        fill = bg.to(device=device, dtype=dtype)
    else:
        fill = torch.ones(b, 3, device=device, dtype=dtype)
    if invert is not None:
        inv = invert.to(device=device, dtype=dtype) > 0.5
        fill = torch.where(inv[:, None], 1.0 - fill, fill)
        sampled = torch.where(inv[:, None, None, None], 1.0 - sampled, sampled)
    q = sampled * mask[:, None, :, :] + fill[:, :, None, None] * (1.0 - mask[:, None, :, :])
    return q.clamp(0.0, 1.0)


@torch.no_grad()
def predict_region_pil(model, im, device):
    """Run RegionFrontNet on a PIL screenshot preserving its aspect ratio."""
    t, meta = screenshot_to_letterbox_tensor(im)
    out = model.predict_best(t.unsqueeze(0).to(device))
    b = out["box"][0].cpu()
    box = map_letterbox_box(b, meta)
    props = out["proposals"][0].cpu()
    mapped_props = torch.stack([map_letterbox_box(p, meta) for p in props])
    def prob(key):
        return torch.sigmoid(out[key][0].cpu())
    return {
        "box": box,
        "proposals": mapped_props,
        "bg": out["bg"][0].cpu(),
        "domain_prob": prob("domain_logit"),
        "invert_prob": prob("invert_logit"),
        "presence_prob": prob("presence_logit"),
        "score": out["score"][0].cpu(),
    }


def gallery_images(mono_masks, color_rgb, color_alpha):
    """Clean white-background gallery tensors for both domains."""
    imgs = []
    if mono_masks is not None and mono_masks.shape[0] > 0:
        fg = torch.tensor([0.07, 0.09, 0.15])[:, None, None]
        imgs.append(mono_masks.float() * fg + (1.0 - mono_masks.float()))
    if color_rgb is not None and color_rgb.shape[0] > 0:
        rgb = color_rgb.permute(0, 2, 3, 1)
        alpha = color_alpha.permute(0, 2, 3, 1)
        bg = torch.ones_like(rgb) * 1.0
        comp = rgb * alpha + bg * (1.0 - alpha)
        imgs.append(comp.permute(0, 3, 1, 2))
    return torch.cat(imgs, 0).clamp(0, 1)
