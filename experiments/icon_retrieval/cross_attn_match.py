"""Query-gallery cross-attention reranker.

A query ROI token sequence attends to candidate full-icon tokens.  The
attention output and the query token are combined per query token and then
pooled with a learned token gate.  This is the second-stage matcher of the
part-aware architecture; the first-stage encoder is frozen in training.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttnMatcher(nn.Module):
    def __init__(self, dim=128, hidden=128):
        super().__init__()
        self.dim = dim
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.fc1 = nn.Linear(dim * 3, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.gate = nn.Linear(dim * 2, 1)

    def forward(self, q, g):
        """q [B,T,D], g [B,K,T,D] -> scores [B,K]."""
        qp = self.wq(q)                                   # [B,T,D]
        kp = self.wk(g)                                   # [B,K,T,D]
        vp = self.wv(g)
        sim = torch.einsum("btd,bkgd->bktg", qp, kp)      # [B,K,T,Tg]
        # Inputs are unit-norm token vectors.  The standard d^-0.5 scaling
        # assumes sqrt(d)-norm q/k and makes these logits near-uniform; multiply
        # by sqrt(d) instead to restore O(1) attention logits.
        attn = torch.softmax(sim * math.sqrt(self.dim), dim=-1)
        out = torch.einsum("bktg,bkgd->bktd", attn, vp)   # [B,K,T,D]
        qe = q[:, None, :, :].expand_as(out)
        h = torch.cat([qe, out, qe * out], dim=-1)
        s = self.fc2(F.silu(self.fc1(h))).squeeze(-1)     # [B,K,T]
        gate = torch.sigmoid(self.gate(torch.cat([qe, out], dim=-1))).squeeze(-1)
        return (s * gate).sum(dim=-1) / gate.sum(dim=-1).clamp(min=1e-4)
