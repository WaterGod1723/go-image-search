"""Heatmap-aligned dense pairwise reranker for screenshot icon retrieval.

Stage 1 (attention head + frozen fine-tuned encoder) proposes top-K gallery
candidates.  Stage 2 re-scores each candidate directly from a small dense
feature map instead of a single pooled vector:

* the query heatmap selects a soft ROI on the 16x16 stage-3 map;
* query and candidate stage-3 maps are ROI-aligned to a canonical 8x8 grid;
* a small convolutional pair scorer sees the aligned maps, their per-cell
  difference, cosine map, and the query heatmap itself.

Global cosine similarity is kept as a learnable residual so the reranker starts
from the stage-1 ranking and cannot be worse at initialization.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align


def heatmap_boxes(attn, grid=16, mass=0.9, margin=0.25):
    """Turn [N, grid*grid] attention into [N, 4] feature-space boxes.

    Take enough highest-attention cells to cover ``mass`` of the total
    probability, then use their bounding box.  ``margin`` is in feature cells.
    The selection is vectorized on CPU because the per-sample sort is cheap
    there and avoids MPS synchronization.
    """
    n = attn.shape[0]
    device = attn.device
    flat = attn.detach().float().cpu().flatten(1)
    vals, idx = flat.sort(dim=1, descending=True)
    cum = vals.cumsum(dim=1)
    k = (cum < mass).sum(dim=1) + 1
    keep = torch.arange(grid * grid)[None, :] < k[:, None]
    mask = torch.zeros_like(flat).scatter(1, idx, keep.float()).bool()
    mask = mask.view(n, grid, grid)
    xs = torch.arange(grid).view(1, 1, grid)
    ys = torch.arange(grid).view(1, grid, 1)
    big = float(grid)
    x0 = torch.where(mask, xs.float(), torch.full_like(mask, big, dtype=torch.float32)).amin(dim=(1, 2))
    x1 = torch.where(mask, (xs + 1).float(), torch.zeros_like(mask, dtype=torch.float32)).amax(dim=(1, 2))
    y0 = torch.where(mask, ys.float(), torch.full_like(mask, big, dtype=torch.float32)).amin(dim=(1, 2))
    y1 = torch.where(mask, (ys + 1).float(), torch.zeros_like(mask, dtype=torch.float32)).amax(dim=(1, 2))
    x0 = (x0 - margin).clamp(min=0.0, max=big)
    y0 = (y0 - margin).clamp(min=0.0, max=big)
    x1 = (x1 + margin).clamp(min=0.0, max=big)
    y1 = (y1 + margin).clamp(min=0.0, max=big)
    x1 = torch.maximum(x1, (x0 + 1.0).clamp(max=big))
    y1 = torch.maximum(y1, (y0 + 1.0).clamp(max=big))
    return torch.stack([x0, y0, x1, y1], dim=1).to(device=device, dtype=torch.float32)


def foreground_boxes(images, side=8, margin=0.25):
    """Foreground boxes of white-background clean icons, in feature cells.

    ``images`` is [N,3,64,64] float in [0,1], ``side`` is the feature map size.
    Fully vectorized, so it is fast on both CPU and MPS.
    """
    n, _, h, w = images.shape
    device = images.device
    fg = images.min(dim=1).values < 0.97                  # [N,H,W]
    xs = torch.arange(w, device=device).view(1, 1, w).float()
    ys = torch.arange(h, device=device).view(1, h, 1).float()
    zero = torch.zeros((), device=device, dtype=torch.float32)
    big_x = torch.tensor(float(w), device=device)
    big_y = torch.tensor(float(h), device=device)
    x0 = torch.where(fg, xs, torch.full_like(fg, float(w), dtype=torch.float32)).amin(dim=(1, 2))
    x1 = torch.where(fg, xs + 1.0, zero).amax(dim=(1, 2))
    y0 = torch.where(fg, ys, torch.full_like(fg, float(h), dtype=torch.float32)).amin(dim=(1, 2))
    y1 = torch.where(fg, ys + 1.0, zero).amax(dim=(1, 2))
    empty = x1 <= x0
    x0 = torch.where(empty, torch.zeros_like(x0), x0)
    y0 = torch.where(empty, torch.zeros_like(y0), y0)
    x1 = torch.where(empty, torch.full_like(x1, float(w)), x1)
    y1 = torch.where(empty, torch.full_like(y1, float(h)), y1)
    sx = float(side) / float(w)
    sy = float(side) / float(h)
    x0 = (x0 * sx - margin).clamp(min=0.0, max=float(side))
    y0 = (y0 * sy - margin).clamp(min=0.0, max=float(side))
    x1 = (x1 * sx + margin).clamp(min=0.0, max=float(side))
    y1 = (y1 * sy + margin).clamp(min=0.0, max=float(side))
    x1 = torch.maximum(x1, (x0 + 1.0).clamp(max=float(side)))
    y1 = torch.maximum(y1, (y0 + 1.0).clamp(max=float(side)))
    return torch.stack([x0, y0, x1, y1], dim=1).to(dtype=torch.float32)


def aligned_roi(fmap, boxes, out=8):
    """[N,C,H,W] feature map + [N,4] boxes in its own coords -> [N,C,out,out]."""
    n = fmap.shape[0]
    idx = torch.arange(n, device=fmap.device, dtype=torch.float32)[:, None]
    rois = torch.cat([idx, boxes.float()], dim=1)
    return roi_align(fmap, rois, output_size=(out, out),
                     spatial_scale=1.0, aligned=True)


class DenseHeatmapPairScorer(nn.Module):
    """Direct dense comparison of aligned query/candidate feature maps."""

    def __init__(self, dim=128, hidden=32, dropout=0.1):
        super().__init__()
        in_ch = dim * 3 + 2  # q, g, |q-g|, per-cell cosine, query heatmap
        self.conv1 = nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(8, hidden)
        self.conv2 = nn.Conv2d(hidden, 1, 3, padding=1)
        self.drop = nn.Dropout2d(dropout)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.global_scale = 10.0
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, q, g, q_attn, global_sim):
        """q [B,D,H,W], g [B,K,D,H,W], q_attn [B,1,H,W], sims [B,K]."""
        q = F.normalize(q, dim=1)
        g = F.normalize(g, dim=2)
        qe = q[:, None].expand_as(g)
        diff = (qe - g).abs()
        cos = (qe * g).sum(dim=2, keepdim=True)
        k = g.shape[1]
        amap = q_attn[:, None].expand(-1, k, -1, -1, -1)
        h = torch.cat([qe, g, diff, cos, amap], dim=2)
        b, k, _, hh, ww = h.shape
        h = h.reshape(b * k, -1, hh, ww)
        h = self.drop(F.silu(self.norm(self.conv1(h))))
        pair = self.conv2(h).mean(dim=(2, 3)).view(b, k)
        return pair + self.alpha * global_sim * self.global_scale
