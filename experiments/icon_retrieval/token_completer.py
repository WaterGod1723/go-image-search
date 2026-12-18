"""Token-set completion head for the frozen part-aware encoder.

Given 64 local query tokens, the head produces a 64-token full-icon
representation using learned full-grid queries and cross-attention to the
query tokens.  The goal is to test whether "imagining" missing parts helps
local retrieval; it is not used by the main encoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossBlock(nn.Module):
    def __init__(self, dim=128, heads=4, ff=256):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim),
        )

    def forward(self, x, memory):
        h = self.norm1(x)
        a, _ = self.attn(h, memory, memory, need_weights=False)
        x = x + a
        x = x + self.ff(self.norm2(x))
        return x


class TokenCompleter(nn.Module):
    def __init__(self, dim=128, heads=4, ff=256, layers=2, tokens=64):
        super().__init__()
        self.in_pos = nn.Parameter(torch.randn(tokens, dim) * 0.02)
        self.in_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(dim)
        self.self_ff = nn.Sequential(
            nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim),
        )
        self.out_queries = nn.Parameter(torch.randn(tokens, dim) * 0.02)
        self.out_pos = nn.Parameter(torch.randn(tokens, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [CrossBlock(dim, heads, ff) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, q):
        b = q.shape[0]
        x = F.normalize(q, dim=-1) + self.in_pos
        h = self.in_norm(x)
        a, _ = self.self_attn(h, h, h, need_weights=False)
        h = h + a
        h = h + self.self_ff(self.self_norm(h))
        out = (self.out_queries + self.out_pos).unsqueeze(0).expand(b, -1, -1)
        for block in self.blocks:
            out = block(out, h)
        return F.normalize(self.final_norm(out), dim=-1)
