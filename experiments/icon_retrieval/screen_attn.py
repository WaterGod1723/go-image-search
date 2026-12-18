"""Spatial attention head for full screenshot retrieval.

The icon encoder stays frozen.  A small head reads its stage-3 feature map
(16x16 for a 128px screenshot) and pools cells with a learned softmax heatmap
instead of cropping the image.  A mean-pooling variant shares the same
projection so attention can be compared with an otherwise identical global
query head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionHead(nn.Module):
    def __init__(self, feat_dim=128, hidden=128, emb_dim=128, pool="attn"):
        super().__init__()
        if pool not in ("attn", "mean"):
            raise ValueError(f"unknown pool: {pool}")
        self.pool = pool
        if pool == "attn":
            self.attn = nn.Sequential(
                nn.Conv2d(feat_dim, hidden, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 1, kernel_size=1),
            )
        else:
            self.attn = None
        self.norm = nn.LayerNorm(feat_dim)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, emb_dim),
        )

    def forward(self, fmap):
        """fmap [B,C,H,W] -> (z [B,D], attn [B,H*W])."""
        if fmap.ndim != 4:
            raise ValueError(f"expected 4D feature map, got {tuple(fmap.shape)}")
        b, c, h, w = fmap.shape
        if self.pool == "attn":
            logits = self.attn(fmap).flatten(2)          # [B,1,HW]
            attn = F.softmax(logits, dim=-1).squeeze(1)  # [B,HW]
            pooled = (attn[:, None, :] * fmap.flatten(2)).sum(-1)
        else:
            attn = fmap.new_full((b, h * w), 1.0 / (h * w))
            pooled = fmap.mean(dim=(2, 3))
        z = F.normalize(self.proj(self.norm(pooled)), dim=-1)
        return z, attn
