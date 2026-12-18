"""Learned local-view proposer + set attention for the view-derivation idea.

The proposer outputs K boxes in normalized screenshot coordinates.  Each box is
rendered as a 64x64 crop with a differentiable gather-based sampler (MPS does
not support grid_sampler_2d backward).  A shared frozen icon encoder embeds the
views, and either mean pooling or a small set transformer produces the query
vector.  No existing M3/M4 adapter or region front-end is used.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from soft_roi import bilinear_grid_sample


def _default_boxes(k, min_size=0.10, max_size=0.85):
    boxes = []
    if k == 4:
        for cy in (0.32, 0.68):
            for cx in (0.32, 0.68):
                boxes.append([cx, cy, 0.44, 0.44])
        return boxes
    cols = int(math.ceil(math.sqrt(k)))
    rows = int(math.ceil(k / cols))
    for r in range(rows):
        for c in range(cols):
            if len(boxes) >= k:
                break
            cx = (c + 0.5) / cols * 0.88 + 0.06
            cy = (r + 0.5) / rows * 0.88 + 0.06
            boxes.append([cx, cy, 0.44, 0.44])
    return boxes


class ViewProposer(nn.Module):
    def __init__(self, k=4, widths=(24, 48, 96, 128, 128), hidden=256,
                 min_size=0.10, max_size=0.50, partition=False):
        super().__init__()
        self.k = k
        self.partition = partition
        if partition:
            if k != 4:
                raise ValueError("quadrant partition currently supports K=4 only")
            min_size, max_size = 0.18, 0.42
        self.min_size = min_size
        self.max_size = max_size
        blocks = []
        cin = 3
        for cout in widths:
            blocks += [
                nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, cout),
                nn.SiLU(inplace=True),
            ]
            cin = cout
        self.backbone = nn.Sequential(*blocks)  # 128 -> 4
        self.head = nn.Linear(cin * 4 * 4, k * 4, bias=True)
        nn.init.zeros_(self.head.weight)
        bias = []
        if partition:
            boxes = [(0.25, 0.25, 0.38, 0.38), (0.75, 0.25, 0.38, 0.38),
                     (0.25, 0.75, 0.38, 0.38), (0.75, 0.75, 0.38, 0.38)]
        else:
            boxes = _default_boxes(k, min_size, max_size)
        for cx, cy, w, h in boxes:
            sx = (cx - w / 2.0) / max(1e-4, 1.0 - w)
            sy = (cy - h / 2.0) / max(1e-4, 1.0 - h)
            sw = (w - min_size) / (max_size - min_size)
            sh = (h - min_size) / (max_size - min_size)
            if partition:
                # center inside its quadrant; raw=0 is the quadrant's midpoint
                sx = sy = 0.5
            bias += [math.log(sx / (1 - sx)), math.log(sy / (1 - sy)),
                     math.log(sw / (1 - sw)), math.log(sh / (1 - sh))]
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor(bias, dtype=self.head.bias.dtype))

    def forward(self, images):
        feat = self.backbone(images)
        raw = self.head(feat.flatten(1)).view(-1, self.k, 4)
        w = self.min_size + (self.max_size - self.min_size) * torch.sigmoid(raw[..., 2])
        h = self.min_size + (self.max_size - self.min_size) * torch.sigmoid(raw[..., 3])
        if self.partition:
            qx = torch.tensor([0.0, 0.5, 0.0, 0.5], device=raw.device)[None, :]
            qy = torch.tensor([0.0, 0.0, 0.5, 0.5], device=raw.device)[None, :]
            cx = qx + w / 2.0 + (0.5 - w) * torch.sigmoid(raw[..., 0])
            cy = qy + h / 2.0 + (0.5 - h) * torch.sigmoid(raw[..., 1])
        else:
            # Keep the box fully inside the screenshot, differentiably.
            cx = w / 2.0 + (1.0 - w) * torch.sigmoid(raw[..., 0])
            cy = h / 2.0 + (1.0 - h) * torch.sigmoid(raw[..., 1])
        return torch.stack([cx, cy, w, h], dim=-1)


def render_views(images, boxes, out_size=64):
    """images [B,3,H,W], boxes [B,K,4] -> views [B,K,3,out,out]."""
    b, _, ih, iw = images.shape
    k = boxes.shape[1]
    flat = boxes.reshape(-1, 4)
    theta = torch.zeros(flat.shape[0], 2, 3, device=images.device,
                        dtype=images.dtype)
    theta[:, 0, 0] = flat[:, 2]
    theta[:, 1, 1] = flat[:, 3]
    theta[:, 0, 2] = 2.0 * flat[:, 0] - 1.0
    theta[:, 1, 2] = 2.0 * flat[:, 1] - 1.0
    grid = F.affine_grid(theta, size=(flat.shape[0], 3, out_size, out_size),
                         align_corners=False)
    views = bilinear_grid_sample(images.repeat_interleave(k, 0), grid)
    return views.view(b, k, 3, out_size, out_size)


class SetEncoder(nn.Module):
    """One small transformer layer over K view embeddings plus a CLS token."""

    def __init__(self, dim=128, k=4, nhead=4, layers=1, dropout=0.0):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, k + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=dim * 2,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)

    def forward(self, views):
        # views [B,K,D] -> pooled [B,D], contextual tokens [B,K,D]
        b = views.shape[0]
        x = torch.cat([self.cls.expand(b, -1, -1), views], dim=1)
        x = x + self.pos[:, :x.shape[1]]
        y = self.encoder(x)
        return y[:, 0], y[:, 1:]


class ViewSetModel(nn.Module):
    def __init__(self, encoder, k=4, use_proposer=True, use_attention=True,
                 view_size=64, dim=128, nhead=4, layers=1, partition=False):
        super().__init__()
        self.k = k
        self.view_size = view_size
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.proposer = ViewProposer(k, partition=partition) if use_proposer else None
        self.set_encoder = SetEncoder(dim, k, nhead, layers) if use_attention else None
        self.fixed_boxes = torch.tensor(
            _default_boxes(k), dtype=torch.float32).unsqueeze(0)

    def train(self, mode=True):
        # The shared encoder must stay frozen, including BatchNorm statistics.
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, images, fixed_boxes=None):
        """Return pooled query [B,D], view embeddings [B,K,D], tokens, boxes."""
        b = images.shape[0]
        if self.proposer is not None:
            boxes = self.proposer(images)
        else:
            if fixed_boxes is None:
                fixed_boxes = self.fixed_boxes.to(images.device)
            boxes = fixed_boxes.expand(b, -1, -1)
        views = render_views(images, boxes, self.view_size)
        z, _ = self.encoder.encode(views.reshape(b * self.k, 3,
                                                  self.view_size, self.view_size))
        z = z.view(b, self.k, -1)
        if self.set_encoder is not None:
            cls, tok = self.set_encoder(z)
            pooled = F.normalize(cls, dim=-1)
        else:
            tok = z
            pooled = F.normalize(z.mean(dim=1), dim=-1)
        return pooled, z, tok, boxes

    def forward(self, images):
        return self.encode(images)[0]


def diversity_penalty(boxes, area_cap=0.26, min_dist=0.22, iou_cap=0.25):
    """Discourage a single whole-image view and near-identical views."""
    cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    area = w * h
    area_pen = F.relu(area - area_cap).pow(2).mean()
    pts = torch.stack([cx, cy], dim=-1)  # [B,K,2]
    n = pts.shape[1]
    diff = pts[:, :, None, :] - pts[:, None, :, :]
    dists = (diff.pow(2).sum(dim=-1) + 1e-8).sqrt()
    eye = torch.eye(n, device=pts.device, dtype=torch.bool)
    dists = dists.masked_fill(eye, 1.0)
    div_pen = F.relu(min_dist - dists).mean()

    x1, x2 = cx - w / 2.0, cx + w / 2.0
    y1, y2 = cy - h / 2.0, cy + h / 2.0
    iw = (torch.minimum(x2[:, :, None], x2[:, None, :])
          - torch.maximum(x1[:, :, None], x1[:, None, :])).clamp(min=0)
    ih = (torch.minimum(y2[:, :, None], y2[:, None, :])
          - torch.maximum(y1[:, :, None], y1[:, None, :])).clamp(min=0)
    inter = iw * ih
    union = area[:, :, None] + area[:, None, :] - inter
    iou = inter / union.clamp(min=1e-6)
    iou = iou.masked_fill(eye, 0.0)
    iou_pen = F.relu(iou - iou_cap).pow(2).mean()
    return area_pen + 0.5 * div_pen + 2.0 * iou_pen


class ViewLocalModel(nn.Module):
    """Variant for token-level matching: view descriptors live in the encoder's
    local-token space, not in the global projection space.

    Each cropped view is encoded by the shared encoder.  Its 16 local tokens
    are averaged into one view descriptor in token space; the set transformer
    contextualizes the K descriptors.  Gallery icons contribute their 16 local
    tokens.  This makes the query and gallery token dot products meaningful.
    """

    def __init__(self, encoder, k=4, use_proposer=True, use_attention=True,
                 view_size=64, dim=128, nhead=4, layers=1, partition=False):
        super().__init__()
        self.k = k
        self.view_size = view_size
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.proposer = ViewProposer(k, partition=partition) if use_proposer else None
        self.set_encoder = SetEncoder(dim, k, nhead, layers) if use_attention else None
        self.fixed_boxes = torch.tensor(
            _default_boxes(k), dtype=torch.float32).unsqueeze(0)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, images, fixed_boxes=None):
        b = images.shape[0]
        if self.proposer is not None:
            boxes = self.proposer(images)
        else:
            if fixed_boxes is None:
                fixed_boxes = self.fixed_boxes.to(images.device)
            boxes = fixed_boxes.expand(b, -1, -1)
        views = render_views(images, boxes, self.view_size)
        z, tok = self.encoder.encode(views.reshape(b * self.k, 3,
                                                    self.view_size, self.view_size))
        z = z.view(b, self.k, -1)
        pooled_global = F.normalize(z.mean(dim=1), dim=-1)
        if tok is None:
            raise RuntimeError("encoder has no local token head")
        tok = tok.view(b, self.k, tok.shape[1], tok.shape[2])
        local = F.normalize(tok.mean(dim=2), dim=-1)
        if self.set_encoder is not None:
            cls, local_tok = self.set_encoder(local)
        else:
            local_tok = local
        return pooled_global, local, local_tok, boxes
