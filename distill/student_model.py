"""Compact rotation-invariant student encoder for canonical 64x64 sprites."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotation_matrices(k: int, device=None, dtype=torch.float32):
    """Return [k,2,3] affine_grid theta matrices rotating by 2*pi*i/k."""
    mats = []
    for i in range(k):
        a = 2.0 * math.pi * i / k
        c, s = math.cos(a), math.sin(a)
        # output (u,v) samples input R(a)*(u,v); union covers full rotation group
        mats.append([[c, -s, 0.0], [s, c, 0.0]])
    return torch.tensor(mats, device=device, dtype=dtype)


class StudentEncoder(nn.Module):
    def __init__(self, in_ch: int = 4, emb_dim: int = 128, width: int = 32,
                 rot_group: int = 8, use_group: bool = True):
        super().__init__()
        self.rot_group = int(rot_group)
        self.use_group = bool(use_group and rot_group > 1)
        self.register_buffer("rot_mats", rotation_matrices(self.rot_group), persistent=False)
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, w, 3, stride=2, padding=1), nn.BatchNorm2d(w), nn.ReLU(inplace=True),   # 32
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1), nn.BatchNorm2d(w * 2), nn.ReLU(inplace=True),  # 16
            nn.Conv2d(w * 2, w * 3, 3, stride=2, padding=1), nn.BatchNorm2d(w * 3), nn.ReLU(inplace=True),  # 8
            nn.Conv2d(w * 3, w * 4, 3, stride=2, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(inplace=True),  # 4
            nn.Conv2d(w * 4, w * 4, 3, stride=1, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(inplace=True),  # 4
        )
        feat = w * 4 * 2  # avg + max pool
        self.head = nn.Sequential(
            nn.Linear(feat, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, emb_dim),
        )

    def _encode_single(self, x):
        f = self.net(x)
        a = F.adaptive_avg_pool2d(f, 1).flatten(1)
        m = F.adaptive_max_pool2d(f, 1).flatten(1)
        return self.head(torch.cat([a, m], dim=1))

    def forward(self, x):
        """x [B,4,64,64] -> L2-normalized [B,emb_dim]."""
        if not self.use_group:
            z = self._encode_single(x)
            return F.normalize(z, dim=-1)
        B, C, H, W = x.shape
        k = self.rot_group
        # grid_sample each rotated view, batch them together for speed
        base_grid = F.affine_grid(self.rot_mats, size=(k, C, H, W), align_corners=False)  # [k,H,W,2]
        grid = base_grid.unsqueeze(0).expand(B, -1, -1, -1, -1).reshape(B * k, H, W, 2)
        xk = x.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(B * k, C, H, W)
        xr = F.grid_sample(xk, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        zr = self._encode_single(xr).view(B, k, -1)
        # group average = rotation-invariant embedding (up to residual angle)
        z = zr.mean(dim=1)
        return F.normalize(z, dim=-1)
