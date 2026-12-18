"""Full-image + geometry query encoder (F1/F2/F3 architecture experiment).

The frozen icon encoder is reused as a feature trunk on the *whole* screenshot.
No crop or background replacement is applied.  F2 adds a global front-condition
vector; F3 adds pixel-aligned geometry maps, a soft geometry attention bias, and
a soft geometry-weighted pooling path.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_geom_maps(boxes, size=64, tau=0.12):
    """Build pixel-aligned geometry maps from normalized cx,cy,w,h boxes.

    Returns [B,5,size,size]:
      dx, dy       relative position inside the box (clamped)
      soft_mask    soft box containment
      center       center-focused heat map
      log_size     log of max(w,h), broadcast
    """
    device, dtype = boxes.device, boxes.dtype
    xs = (torch.arange(size, device=device, dtype=dtype) + 0.5) / size
    ys = (torch.arange(size, device=device, dtype=dtype) + 0.5) / size
    yy, xx = torch.meshgrid(xs, ys, indexing="ij")
    cx, cy = boxes[:, 0], boxes[:, 1]
    w = boxes[:, 2].clamp(min=1e-3)
    h = boxes[:, 3].clamp(min=1e-3)
    dx = (xx[None] - cx[:, None, None]) / (w[:, None, None] / 2.0)
    dy = (yy[None] - cy[:, None, None]) / (h[:, None, None] / 2.0)
    dxn = dx.clamp(-3.0, 3.0) / 3.0
    dyn = dy.clamp(-3.0, 3.0) / 3.0
    mask = (torch.sigmoid((1.0 - dx.abs()) / tau) *
            torch.sigmoid((1.0 - dy.abs()) / tau))
    heat = torch.exp(-0.5 * (dx * dx + dy * dy).clamp(max=9.0))
    log_size = torch.log(torch.maximum(w, h)).clamp(min=-4.0) / 3.0
    log_size = log_size[:, None, None].expand(-1, size, size)
    return torch.stack([dxn, dyn, mask, heat, log_size], dim=1)


class FiLMBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, cond_dim=0):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.norm = nn.GroupNorm(8, cout)
        self.cond_dim = cond_dim
        if cond_dim > 0:
            self.film = nn.Linear(cond_dim, cout * 2)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        else:
            self.film = None

    def forward(self, x, cond=None):
        h = self.norm(self.conv(x))
        if self.film is not None:
            gb = self.film(cond)
            gamma, beta = gb.chunk(2, dim=1)
            gamma = 1.0 + 0.1 * torch.tanh(gamma)
            beta = 0.1 * torch.tanh(beta)
            h = h * gamma[:, :, None, None] + beta[:, :, None, None]
        return F.silu(h)


class FullImageQueryEncoder(nn.Module):
    """Whole screenshot + optional geometry -> global embedding and local tokens.

    The encoder trunk is the frozen gallery encoder's convolutional stages.  Only
    the geometry-conditioned head is trained.  mode:
      none: F1, full image only
      cond: F2, full image + global 10-d front condition
      geo : F3, full image + global condition + spatial geometry maps
    """

    def __init__(self, mode="geo", encoder=None, cond_dim=10, emb_dim=128):
        super().__init__()
        assert mode in ("none", "cond", "geo")
        assert encoder is not None
        self.mode = mode
        self.use_cond = mode in ("cond", "geo")
        self.use_geom = mode == "geo"
        self.cond_dim = cond_dim
        self.backbone = encoder
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        cd = cond_dim if self.use_cond else 0

        # SmallIconCNN stages: f2 [B,64,16,16], f3 [B,128,8,8].
        self.fuse = FiLMBlock(64 + 128, 128, 1, cd)
        if self.use_geom:
            self.geo_fuse = FiLMBlock(128 + 5, 128, 1, cd)
        else:
            self.geo_fuse = None
        self.token_proj = nn.Conv2d(128, 128, 1)
        self.token_ln = nn.LayerNorm(128)
        self.pos = nn.Parameter(torch.randn(1, 16 * 16, 128) * 0.02)
        if self.use_cond:
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_dim, 128),
                nn.SiLU(inplace=True),
                nn.LayerNorm(128),
                nn.Linear(128, 128),
            )
        else:
            self.cond_mlp = None
        self.query = nn.Parameter(torch.randn(1, 1, 128) * 0.02)
        if self.use_geom:
            self.attn_bias = nn.Conv2d(5, 1, 1)
            nn.init.zeros_(self.attn_bias.weight)
            nn.init.zeros_(self.attn_bias.bias)
        else:
            self.attn_bias = None
        head_in = 256 + (128 if self.use_geom else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, emb_dim),
        )
        self.local_proj = nn.Sequential(
            nn.Conv2d(128, emb_dim, 1),
            nn.SiLU(inplace=True),
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def backbone_features(self, images):
        b = self.backbone
        h = b.stem(images)
        h = b.stage1(h)
        f2 = b.stage2(h)                         # 16x16, 64
        f3 = b.stage3(f2)                        # 8x8, 128
        up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear",
                           align_corners=False)
        return f2, up

    def encode(self, images, boxes=None, cond=None):
        b = images.shape[0]
        if self.use_cond:
            if cond is None:
                cond = images.new_zeros(b, self.cond_dim)
            cond_in = cond
        else:
            cond_in = None

        f2, up = self.backbone_features(images)
        f = self.fuse(torch.cat([f2, up], dim=1), cond_in)   # 16x16, 128

        maps = None
        geo_down = None
        if self.use_geom:
            if boxes is None:
                raise ValueError("geo mode requires boxes")
            maps = make_geom_maps(boxes, size=images.shape[-1])
            geo_down = F.adaptive_avg_pool2d(maps, (16, 16))
            f = self.geo_fuse(torch.cat([f, geo_down], dim=1), cond_in)

        tok = self.token_proj(f).flatten(2).transpose(1, 2)
        tok = self.token_ln(tok + self.pos)

        if self.use_cond:
            q = self.query + self.cond_mlp(cond_in).unsqueeze(1)
        else:
            q = self.query.expand(b, -1, -1)

        logits = (tok * q).sum(dim=-1) / (128.0 ** 0.5)
        geo_pool = None
        if self.use_geom:
            logits = logits + self.attn_bias(geo_down).flatten(1)
            w = geo_down[:, 2:3].clamp(min=0.0)          # soft box mask
            w = w / w.sum(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            geo_pool = (f * w).sum(dim=(2, 3))
        attn = F.softmax(logits, dim=1)
        pooled = (tok * attn[:, :, None]).sum(dim=1)
        if geo_pool is not None:
            z = self.head(torch.cat([pooled, q.squeeze(1), geo_pool], dim=1))
        else:
            z = self.head(torch.cat([pooled, q.squeeze(1)], dim=1))
        z = F.normalize(z, dim=1)

        local = F.adaptive_avg_pool2d(f, (4, 4))
        local = self.local_proj(local)
        local = local.flatten(2).transpose(1, 2)
        local = F.normalize(local, dim=-1)
        return z, local

    def forward(self, images, boxes=None, cond=None):
        return self.encode(images, boxes, cond)[0]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
