"""Differentiable soft-ROI query encoder (SR).

The front network predicts a dense centre heat-map and size map.  Instead of
taking the arg-max peak, the box is the spatial soft-argmax of the heat-map.
The screenshot is then sampled with a differentiable affine transform and a
soft box mask, and the resulting query goes through the frozen icon encoder.
The retrieval loss is back-propagated through the sampling and the ROI head,
so localisation is trained for retrieval rather than only box supervision.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from query_adapter import QueryAdapter, make_cond


def soft_box_from_maps(center_logits, size_map, min_size=0.03):
    """Differentiable expected box from dense centre/size maps."""
    b, _, h, w = center_logits.shape
    prob = torch.softmax(center_logits[:, 0].flatten(1), dim=1).view(b, h, w)
    xs = (torch.arange(w, device=center_logits.device,
                       dtype=center_logits.dtype) + 0.5) / w
    ys = (torch.arange(h, device=center_logits.device,
                       dtype=center_logits.dtype) + 0.5) / h
    cx = (prob.sum(dim=1) * xs[None, :]).sum(dim=1)
    cy = (prob.sum(dim=2) * ys[None, :]).sum(dim=1)
    bw = (prob * size_map[:, 0]).sum(dim=(1, 2))
    bh = (prob * size_map[:, 1]).sum(dim=(1, 2))
    return torch.stack([cx, cy, bw.clamp(min=min_size), bh.clamp(min=min_size)], dim=1)


def bilinear_grid_sample(images, grid):
    """Bilinear grid sampling with zero padding, differentiable on MPS.

    torch's MPS backend does not implement grid_sampler_2d_backward (PyTorch
    2.8), so this uses gather + bilinear weights instead.  It matches
    F.grid_sample(..., mode='bilinear', padding_mode='zeros',
    align_corners=False) in the forward pass.
    """
    b, c, h, w = images.shape
    ho, wo = grid.shape[1], grid.shape[2]
    dtype = images.dtype
    device = images.device
    ix = ((grid[..., 0] + 1.0) * w - 1.0) * 0.5
    iy = ((grid[..., 1] + 1.0) * h - 1.0) * 0.5
    x0 = torch.floor(ix).long()
    y0 = torch.floor(iy).long()
    x1 = x0 + 1
    y1 = y0 + 1
    wx = ix - x0.to(dtype)
    wy = iy - y0.to(dtype)

    flat = images.reshape(b, c, h * w)

    def gather(xi, yi):
        inside = ((xi >= 0) & (xi < w) & (yi >= 0) & (yi < h))[:, None]
        xc = xi.clamp(0, w - 1)
        yc = yi.clamp(0, h - 1)
        idx = (yc * w + xc).reshape(b, 1, ho * wo).expand(-1, c, -1)
        val = torch.gather(flat, 2, idx).reshape(b, c, ho, wo)
        return val * inside.to(dtype)

    v00 = gather(x0, y0)
    v01 = gather(x1, y0)
    v10 = gather(x0, y1)
    v11 = gather(x1, y1)
    w00 = ((1.0 - wx) * (1.0 - wy))[:, None]
    w01 = (wx * (1.0 - wy))[:, None]
    w10 = ((1.0 - wx) * wy)[:, None]
    w11 = (wx * wy)[:, None]
    return v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11


def soft_roi_crop(shots, boxes, bg, invert_prob, canvas=64, icon_size=44,
                  tau=0.06, tau_in=0.025):
    """Differentiable crop + soft box mask + soft polarity/background fill.

    boxes: [B,4] cx,cy,w,h in normalized screenshot coordinates.
    bg: [B,3] predicted background RGB.
    invert_prob: [B] probability of reversed polarity.
    """
    b = shots.shape[0]
    device, dtype = shots.device, shots.dtype
    boxes = boxes.to(device=device, dtype=dtype)
    bg = bg.to(device=device, dtype=dtype)
    invert_prob = invert_prob.to(device=device, dtype=dtype)
    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    s = torch.maximum(bw, bh) * (canvas / float(icon_size))
    theta = torch.zeros(b, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = s
    theta[:, 1, 1] = s
    theta[:, 0, 2] = 2.0 * cx - 1.0
    theta[:, 1, 2] = 2.0 * cy - 1.0
    grid = F.affine_grid(theta, size=(b, 3, canvas, canvas), align_corners=False)
    sampled = bilinear_grid_sample(shots, grid)

    # Soft version of the in-bounds mask used by the hard crop builder.
    gx, gy = grid[..., 0], grid[..., 1]
    in_bounds = (torch.sigmoid((1.0 - gx.abs()) / tau_in) *
                 torch.sigmoid((1.0 - gy.abs()) / tau_in))

    coords = torch.linspace(-1.0 + 1.0 / canvas, 1.0 - 1.0 / canvas,
                            canvas, device=device, dtype=dtype)
    half_w = (bw / s).clamp(min=1e-3)
    half_h = (bh / s).clamp(min=1e-3)
    mask_x = torch.sigmoid(
        (1.0 - coords.abs()[None, :] / half_w[:, None]) / tau)
    mask_y = torch.sigmoid(
        (1.0 - coords.abs()[None, :] / half_h[:, None]) / tau)
    mask = mask_y[:, :, None] * mask_x[:, None, :] * in_bounds

    pinv = invert_prob.view(b, 1, 1, 1)
    sampled = sampled * (1.0 - pinv) + (1.0 - sampled) * pinv
    bg = bg.view(b, 3, 1, 1)
    fill = bg * (1.0 - pinv) + (1.0 - bg) * pinv
    q = sampled * mask[:, None] + fill * (1.0 - mask[:, None])
    return q.clamp(0.0, 1.0), mask


class SoftROIQueryEncoder(nn.Module):
    """Screenshot -> soft ROI query -> frozen icon embedding.

    front: RegionFrontNet initialised from the M2 front network.
    encoder: frozen gallery/query icon encoder.
    adapter: optional QueryAdapter, trained jointly with the ROI head.
    """

    def __init__(self, front=None, encoder=None, adapter=None,
                 use_adapter=True, canvas=64, icon_size=44):
        super().__init__()
        assert front is not None and encoder is not None
        self.front = front
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.use_adapter = use_adapter
        self.canvas = canvas
        self.icon_size = icon_size
        self.adapter = adapter if adapter is not None else QueryAdapter()

    def train(self, mode=True):
        super().train(mode)
        # The retrieval encoder is always frozen/eval.  The front network is
        # trained end-to-end so its BatchNorm statistics may adapt.
        self.encoder.eval()
        return self

    def predict_soft(self, shots):
        feats = self.front.backbone(shots)
        center_logits, size_map = self.front.dense_outputs(feats)
        box = soft_box_from_maps(center_logits, size_map)
        roi = self.front.roi_head(feats, box[:, None, :])
        box = box + roi["box_delta"][:, 0]
        box = torch.cat([
            box[:, :2].clamp(0.0, 1.0),
            box[:, 2:].clamp(min=0.03, max=1.0),
        ], dim=1)
        roi = self.front.roi_head(feats, box[:, None, :])
        return {
            "box": box,
            "bg": roi["bg"][:, 0].clamp(0.0, 1.0),
            "domain_prob": torch.sigmoid(roi["domain_logit"][:, 0]),
            "invert_prob": torch.sigmoid(roi["invert_logit"][:, 0]),
            "presence_prob": torch.sigmoid(roi["presence_logit"][:, 0]),
            "center_logits": center_logits,
            "size_map": size_map,
        }

    def encode(self, shots, return_aux=False):
        out = self.predict_soft(shots)
        box, bg = out["box"], out["bg"]
        inv, dom, pres = out["invert_prob"], out["domain_prob"], out["presence_prob"]
        q, mask = soft_roi_crop(
            shots, box, bg, inv,
            canvas=self.canvas, icon_size=self.icon_size,
        )
        cond = make_cond(box, bg, dom, inv, pres)
        if self.use_adapter:
            q = self.adapter(q, cond)
        z, local = self.encoder.encode(q)
        if return_aux:
            out.update({"q": q, "mask": mask, "cond": cond})
            out.update({"z": z, "local": local})
            return out
        return z, local

    def forward(self, shots):
        return self.encode(shots)[0]
