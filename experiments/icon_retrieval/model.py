"""Small CNN encoder + projection head for icon contrastive learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, x):
        p = self.p.clamp(min=1.0, max=8.0)
        x = x.clamp(min=self.eps).pow(p)
        x = F.adaptive_avg_pool2d(x, 1).pow(1.0 / p)
        return x.flatten(1)


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class MoEAdapter(nn.Module):
    """Lightweight mixture-of-experts residual adapter over the last feature map.

    A small router reads pooled stage-4 features and softly weights a few
    low-rank per-position experts.  With zero-initialized expert output the
    adapter starts as the identity, so an existing checkpoint keeps its
    behaviour at initialization.
    """

    def __init__(self, channels, n_experts=2, rank=32, hidden=64):
        super().__init__()
        self.n_experts = n_experts
        self.router = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, n_experts),
        )
        experts = []
        for _ in range(n_experts):
            e = nn.Sequential(
                nn.Conv2d(channels, rank, 1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(rank, channels, 1, bias=True),
            )
            nn.init.zeros_(e[-1].weight)
            nn.init.zeros_(e[-1].bias)
            experts.append(e)
        self.experts = nn.ModuleList(experts)

    def forward(self, fmap):
        pooled = torch.cat([fmap.mean(dim=(2, 3)), fmap.amax(dim=(2, 3))], dim=1)
        logits = self.router(pooled)
        gates = F.softmax(logits, dim=-1)
        delta = 0.0
        for i, expert in enumerate(self.experts):
            delta = delta + gates[:, i, None, None, None] * expert(fmap)
        return fmap + delta, gates


class SmallIconCNN(nn.Module):
    """64x64 RGB -> 256-d feature -> 128-d L2-normalized embedding.

    With token_dim set, also exposes 4x4 spatial tokens (multi-vector late interaction).
    With moe_experts > 1, a small mixture-of-experts residual adapter is applied
    to the stage-4 feature map before global and local projections.
    """

    def __init__(self, widths=(32, 64, 128, 256), emb_dim=128, token_dim=None,
                 moe_experts=0, moe_rank=32):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stem = conv_bn(3, c1, stride=2)                 # 32x32
        self.stage1 = nn.Sequential(conv_bn(c1, c1), conv_bn(c1, c1))       # 32x32
        self.stage2 = nn.Sequential(conv_bn(c1, c2, stride=2), conv_bn(c2, c2))  # 16x16
        self.stage3 = nn.Sequential(conv_bn(c2, c3, stride=2), conv_bn(c3, c3))  # 8x8
        self.stage4 = nn.Sequential(conv_bn(c3, c4, stride=2), conv_bn(c4, c4))  # 4x4
        self.pool = GeM()
        self.projector = nn.Sequential(
            nn.Linear(c4, c4),
            nn.BatchNorm1d(c4),
            nn.SiLU(inplace=True),
            nn.Linear(c4, emb_dim),
        )
        self.emb_dim = emb_dim
        self.token_dim = token_dim
        self.token_proj = nn.Conv2d(c4, token_dim, 1) if token_dim is not None else None
        self.moe = MoEAdapter(c4, n_experts=moe_experts, rank=moe_rank) if moe_experts and moe_experts > 1 else None

    def fmap_with_gates(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        if self.moe is None:
            return x, None
        return self.moe(x)

    def backbone(self, x):
        return self.fmap_with_gates(x)[0]

    def features(self, x):
        return self.pool(self.backbone(x))

    def forward(self, x):
        h = self.features(x)
        z = self.projector(h)
        return F.normalize(z, dim=1)

    def encode(self, x, return_gates=False):
        """Return (global embedding [B, emb_dim], local tokens [B, 16, token_dim])."""
        fmap, gates = self.fmap_with_gates(x)
        h = self.pool(fmap)
        z = F.normalize(self.projector(h), dim=1)
        tok = None
        if self.token_proj is not None:
            tok = self.token_proj(fmap)                      # [B, D, 4, 4]
            tok = tok.flatten(2).transpose(1, 2)             # [B, 16, D]
            tok = F.normalize(tok, dim=-1)
        if return_gates:
            return z, tok, gates
        return z, tok


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
