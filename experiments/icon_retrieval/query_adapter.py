"""Lightweight front-conditioned query adapter (M3).

The adapter receives the query built from the front network's predicted box,
background and polarity, plus those front attributes as a condition vector. It
learns a residual refinement in pixel space so the frozen retrieval encoder sees
a more canonical icon. It is trained on actual (imperfect) front predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, cond_dim=10):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.norm = nn.GroupNorm(8, cout)
        self.film = nn.Linear(cond_dim, cout * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond):
        h = self.conv(x)
        h = self.norm(h)
        gb = self.film(cond)
        gamma, beta = gb.chunk(2, dim=1)
        gamma = 1.0 + 0.1 * torch.tanh(gamma)
        beta = 0.1 * torch.tanh(beta)
        h = h * gamma[:, :, None, None] + beta[:, :, None, None]
        return F.silu(h)


class QueryAdapter(nn.Module):
    def __init__(self, cond_dim=10):
        super().__init__()
        self.cond_dim = cond_dim
        self.enc1 = FiLMBlock(3, 32, 1, cond_dim)
        self.enc2 = FiLMBlock(32, 64, 2, cond_dim)
        self.enc3 = FiLMBlock(64, 96, 2, cond_dim)
        self.dec2 = FiLMBlock(96 + 64, 48, 1, cond_dim)
        self.dec1 = FiLMBlock(48 + 32, 32, 1, cond_dim)
        self.out = nn.Conv2d(32, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, query, cond):
        e1 = self.enc1(query, cond)
        e2 = self.enc2(e1, cond)
        e3 = self.enc3(e2, cond)
        u2 = F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1), cond)
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1), cond)
        delta = 0.5 * torch.tanh(self.out(d1))
        return (query + delta).clamp(0.0, 1.0)


def make_cond(boxes, bg, domain_prob, invert_prob, presence):
    """Build the front-conditioning vector [B,10]."""
    boxes = boxes.float()
    bg = bg.float()
    return torch.cat([
        boxes,
        bg,
        domain_prob.float()[:, None],
        invert_prob.float()[:, None],
        presence.float()[:, None],
    ], dim=1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
