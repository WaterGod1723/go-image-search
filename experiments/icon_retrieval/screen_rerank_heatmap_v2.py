"""Improved dense pairwise reranker variants (v2).

Keeps the original DenseHeatmapPairScorer untouched; this module adds:
* optional product channel q * g,
* attention-weighted pooling over the aligned 8x8 score map,
* optional soft heatmap gating of the query feature map.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseHeatmapPairScorerV2(nn.Module):
    def __init__(self, dim=128, hidden=32, dropout=0.1, product=False,
                 pool="mean", soft_weight=False):
        super().__init__()
        if pool not in ("mean", "attn"):
            raise ValueError(pool)
        self.product = product
        self.pool = pool
        self.soft_weight = soft_weight
        in_ch = dim * 3 + 2 + (dim if product else 0)
        self.conv1 = nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden)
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
        a = q_attn.float()
        if self.soft_weight:
            q = F.normalize(q * (0.25 + 0.75 * a), dim=1)
        qe = q[:, None].expand_as(g)
        diff = (qe - g).abs()
        cos = (qe * g).sum(dim=2, keepdim=True)
        k = g.shape[1]
        amap = a[:, None].expand(-1, k, -1, -1, -1)
        parts = [qe, g, diff, cos, amap]
        if self.product:
            parts.insert(3, qe * g)
        h = torch.cat(parts, dim=2)
        b, k, _, hh, ww = h.shape
        h = h.reshape(b * k, -1, hh, ww)
        h = self.drop(F.silu(self.norm(self.conv1(h))))
        logits = self.conv2(h)                       # [B*K,1,H,W]
        if self.pool == "attn":
            w = (0.1 + amap.reshape(b * k, 1, hh, ww)).clamp_min(1e-4)
            pair = (logits * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3))
        else:
            pair = logits.mean(dim=(2, 3))
        pair = pair.view(b, k)
        return pair + self.alpha * global_sim * self.global_scale
