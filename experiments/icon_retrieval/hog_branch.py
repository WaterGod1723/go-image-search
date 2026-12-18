"""Small residual fusion branch: M3 embedding + pre-compression HOG."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HogFusionBranch(nn.Module):
    def __init__(self, emb_dim=128, hog_dim=576, hidden=256):
        super().__init__()
        self.emb_dim = emb_dim
        self.hog_dim = hog_dim
        self.fc1 = nn.Linear(emb_dim + hog_dim, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, emb_dim)
        # Start close to the frozen M3 global embedding.
        nn.init.normal_(self.fc2.weight, std=1e-3)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z_base, hog):
        h = torch.cat([z_base, hog], dim=1)
        h = F.silu(self.ln(self.fc1(h)))
        delta = self.fc2(h)
        return F.normalize(z_base + delta, dim=1)
