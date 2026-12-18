"""Attention-based query encoder for full screenshots.

Keeps the existing icon encoder frozen.  A small attention head reads its 4x4
stage-4 feature map and pools the cells that look like the icon, ignoring
label text and background; a separate query projection maps the pooled
feature into the gallery embedding space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryAttentionHead(nn.Module):
    def __init__(self, feat_dim=128, hidden=128, emb_dim=128, n_cells=64):
        super().__init__()
        self.cell = nn.Linear(feat_dim, hidden)
        self.ctx = nn.Linear(feat_dim, hidden)
        self.logit = nn.Linear(hidden, 1)
        self.pos = nn.Parameter(torch.zeros(1, n_cells, feat_dim))
        nn.init.normal_(self.pos, std=0.02)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, emb_dim),
        )

    def forward(self, fmap):
        """fmap: [B,C,H,W] -> (z [B,D], attn [B,H*W], logits [B,H*W])."""
        b, c, h, w = fmap.shape
        x = fmap.flatten(2).transpose(1, 2) + self.pos[:, :h * w]  # [B,HW,C]
        ctx = x.mean(dim=1, keepdim=True)            # [B,1,C]
        a = torch.tanh(self.cell(x) + self.ctx(ctx))
        logits = self.logit(a).squeeze(-1)           # [B,16]
        attn = F.softmax(logits, dim=-1)
        pooled = (attn.unsqueeze(-1) * x).sum(dim=1) # [B,C]
        z = F.normalize(self.proj(pooled), dim=-1)
        return z, attn, logits


def mask_to_cell_target(masks, side=8, eps=1e-6):
    """masks [B,1,64,64] -> normalized per-cell target distribution [B,16]."""
    b = masks.shape[0]
    cells = F.adaptive_avg_pool2d(masks, side).flatten(1)
    # emphasize cells that actually contain icon pixels; target sums to 1
    cells = cells.clamp_min(0)
    return cells / cells.sum(dim=1, keepdim=True).clamp_min(eps)
