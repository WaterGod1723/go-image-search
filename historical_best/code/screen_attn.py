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


class SparseMoE(nn.Module):
    """Tiny top-k sparse MoE residual adapter for query embeddings."""

    def __init__(self, dim, hidden=64, num_experts=8, topk=2):
        super().__init__()
        if topk > num_experts:
            raise ValueError("topk cannot exceed num_experts")
        self.num_experts = int(num_experts)
        self.topk = int(topk)
        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, dim),
            )
            for _ in range(num_experts)
        ])
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)

    def forward(self, x, return_aux=False):
        probs = F.softmax(self.router(x), dim=-1)
        topv, topi = probs.topk(self.topk, dim=-1)
        topw = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            sel = topi == e
            mask = sel.any(dim=1)
            if not mask.any():
                continue
            w_e = (topw * sel.float()).sum(dim=1, keepdim=True)[mask]
            idx = mask.nonzero(as_tuple=False).squeeze(1)
            out = out.index_add(0, idx, w_e * expert(x[mask]))
        selected = torch.zeros(
            x.shape[0], self.num_experts, device=x.device, dtype=x.dtype)
        selected.scatter_(1, topi, 1.0)
        f = selected.mean(dim=0) / self.topk
        p = probs.mean(dim=0)
        balance = self.num_experts * (f * p).sum()
        if return_aux:
            return out, {
                "balance": balance, "probs": probs, "top_idx": topi}
        return out


class SpatialAttentionHead(nn.Module):
    def __init__(self, feat_dim=128, hidden=128, emb_dim=128, pool="attn",
                 num_heads=1, moe_experts=0, moe_topk=2, moe_hidden=64):
        super().__init__()
        if pool not in ("attn", "mean"):
            raise ValueError(f"unknown pool: {pool}")
        if pool == "mean":
            num_heads = 1
        self.pool = pool
        self.num_heads = int(num_heads)
        self.moe_experts = int(moe_experts)
        self.moe_topk = int(moe_topk)
        self.moe_hidden = int(moe_hidden)
        self.feat_dim = feat_dim
        if pool == "attn":
            self.attn = nn.Sequential(
                nn.Conv2d(feat_dim, hidden, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, self.num_heads, kernel_size=1),
            )
        else:
            self.attn = None
        pooled_dim = feat_dim * self.num_heads
        self.norm = nn.LayerNorm(pooled_dim)
        self.proj = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, emb_dim),
        )
        self.moe = None
        if self.moe_experts > 0:
            self.moe = SparseMoE(
                emb_dim, hidden=self.moe_hidden,
                num_experts=self.moe_experts, topk=self.moe_topk)

    def forward(self, fmap, return_heads=False, return_moe=False):
        """fmap [B,C,H,W] -> (z [B,D], attn [B,H*W])."""
        if fmap.ndim != 4:
            raise ValueError(f"expected 4D feature map, got {tuple(fmap.shape)}")
        b, c, h, w = fmap.shape
        heads = None
        if self.pool == "attn":
            logits = self.attn(fmap)                     # [B,H, h, w]
            if self.num_heads == 1:
                logits = logits.flatten(2)               # [B,1,HW]
                attn = F.softmax(logits, dim=-1).squeeze(1)
                pooled = (attn[:, None, :] * fmap.flatten(2)).sum(-1)
            else:
                logits = logits.flatten(2)               # [B,K,HW]
                heads = F.softmax(logits, dim=-1)        # [B,K,HW]
                flat = fmap.flatten(2)                   # [B,C,HW]
                pooled = torch.einsum("bkn,bcn->bkc", heads, flat)
                pooled = pooled.reshape(b, -1)
                attn = heads.mean(dim=1)
        else:
            attn = fmap.new_full((b, h * w), 1.0 / (h * w))
            pooled = fmap.mean(dim=(2, 3))
        h = self.proj(self.norm(pooled))
        moe_aux = None
        if self.moe is not None:
            moe_out, moe_aux = self.moe(h, return_aux=True)
            h = h + moe_out
        z = F.normalize(h, dim=-1)
        if return_moe:
            if return_heads:
                return z, attn, heads, moe_aux
            return z, attn, moe_aux
        if return_heads:
            return z, attn, heads
        return z, attn
