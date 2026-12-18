"""Small feature branches and an MLP fusion head.

Each handcrafted feature group gets its own small projection network and an
L2-normalised vector.  The vectors are concatenated and fused by an MLP to
produce the retrieval embedding.  With ``use_base`` the frozen part-aware
embedding is added as a residual anchor, so the default model starts at the
existing baseline and learns only the handcrafted contribution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureBranch(nn.Module):
    def __init__(self, in_dim, out_dim=128, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class ManualFusionNet(nn.Module):
    def __init__(self, feature_dims, branch_dim=128, fusion_hidden=256,
                 use_base=False, dropout=0.1, gate_color=True):
        super().__init__()
        self.feature_dims = dict(feature_dims)
        self.branch_dim = branch_dim
        self.use_base = use_base
        self.gate_color = gate_color
        self.branches = nn.ModuleDict({
            name: FeatureBranch(
                in_dim=dim,
                out_dim=branch_dim,
                hidden=256 if dim > 256 else (128 if dim > 64 else 64),
                dropout=dropout,
            )
            for name, dim in feature_dims.items()
        })
        fusion_in = branch_dim * len(feature_dims) + (
            branch_dim if use_base else 0)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, branch_dim),
        )
        if use_base:
            last = self.fusion[-1]
            nn.init.normal_(last.weight, std=1e-3)
            nn.init.zeros_(last.bias)

    def forward(self, feats, base_z=None, domain=None):
        branches = {name: self.branches[name](feats[name])
                    for name in self.feature_dims}
        fused_branches = dict(branches)
        if self.gate_color and "color" in fused_branches and domain is not None:
            fused_branches["color"] = (
                fused_branches["color"] * domain.to(branches["color"].dtype)[:, None])
        parts = [fused_branches[name] for name in self.feature_dims]
        if self.use_base:
            if base_z is None:
                raise ValueError("base_z is required when use_base=True")
            base = F.normalize(base_z, dim=1)
            delta = self.fusion(torch.cat([base] + parts, dim=1))
            z = F.normalize(base + delta, dim=1)
        else:
            z = F.normalize(self.fusion(torch.cat(parts, dim=1)), dim=1)
        return z, branches
