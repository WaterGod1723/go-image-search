"""Region/ROI front-end network (M2).

Unlike the single global regression front network, this model predicts a dense
centre heat-map and size map, produces several proposals, and computes all
attributes from ROI-pooled features of each candidate.  It does not predict a
pixel mask.

Outputs for each proposal:
  * box (cx, cy, w, h) + a learned residual refinement
  * candidate-conditioned presence logit
  * style (mono/colour), polarity, local background colour
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from front_net import _conv_bn


def _pool_region(fmap, boxes, soft=0.08):
    """ROI mean-pool features for boxes [B,K,4] (cx,cy,w,h normalized).

    Uses a soft box mask so the pooling is differentiable and works on MPS.
    Returns [B,K,C].
    """
    b, c, h, w = fmap.shape
    k = boxes.shape[1]
    xs = (torch.arange(w, device=fmap.device, dtype=fmap.dtype) + 0.5) / w
    ys = (torch.arange(h, device=fmap.device, dtype=fmap.dtype) + 0.5) / h
    cx, cy = boxes[..., 0], boxes[..., 1]
    bw, bh = boxes[..., 2].clamp(min=1e-3), boxes[..., 3].clamp(min=1e-3)
    x0, x1 = cx - bw / 2.0, cx + bw / 2.0
    y0, y1 = cy - bh / 2.0, cy + bh / 2.0
    mx = torch.sigmoid((xs[None, None, :] - x0[..., None]) / soft) * \
        torch.sigmoid((x1[..., None] - xs[None, None, :]) / soft)
    my = torch.sigmoid((ys[None, None, :] - y0[..., None]) / soft) * \
        torch.sigmoid((y1[..., None] - ys[None, None, :]) / soft)
    mask = my.unsqueeze(-1) * mx.unsqueeze(-2)             # [B,K,H,W]
    denom = mask.sum(dim=(2, 3)).clamp(min=1e-4)
    pooled = torch.einsum("bkhw,bchw->bkc", mask, fmap) / denom.unsqueeze(-1)
    return pooled


class RegionFrontNet(nn.Module):
    """Dense proposals + ROI-conditioned front-end attributes."""

    def __init__(self, widths=(24, 48, 96, 128), hidden=192, max_proposals=5):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.widths = widths
        self.max_proposals = max_proposals
        self.stem = nn.Sequential(_conv_bn(3, c1, stride=2), _conv_bn(c1, c1))       # 32
        self.stage1 = nn.Sequential(_conv_bn(c1, c1), _conv_bn(c1, c1))              # 32
        self.stage2 = nn.Sequential(_conv_bn(c1, c2, stride=2), _conv_bn(c2, c2))    # 16
        self.stage3 = nn.Sequential(_conv_bn(c2, c3, stride=2), _conv_bn(c3, c3))    # 8
        self.stage4 = nn.Sequential(_conv_bn(c3, c4, stride=2), _conv_bn(c4, c4))    # 4

        self.proj2 = nn.Conv2d(c2, c1, 1)
        self.proj3 = nn.Conv2d(c3, c1, 1)
        self.dense = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.center_head = nn.Conv2d(c1, 1, 1)
        self.size_head = nn.Conv2d(c1, 2, 1)

        # inner f2 + inner f3 + background ring (outer f2 - inner f2)
        feat_dim = c2 + c3 + c2
        self.attr_fc = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.SiLU(inplace=True),
        )
        self.box_head = nn.Linear(hidden, 4)
        self.domain_head = nn.Linear(hidden, 1)
        self.invert_head = nn.Linear(hidden, 1)
        self.bg_head = nn.Linear(hidden, 3)
        self.presence_head = nn.Linear(hidden, 1)

    def backbone(self, x):
        f1 = self.stage1(self.stem(x))
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4

    def dense_outputs(self, feats):
        f1, f2, f3, _ = feats
        p = f1 + self.proj2(F.interpolate(f2, size=f1.shape[-2:], mode="bilinear",
                                          align_corners=False))
        p = p + self.proj3(F.interpolate(f3, size=f1.shape[-2:], mode="bilinear",
                                         align_corners=False))
        p = self.dense(p)
        return self.center_head(p), torch.sigmoid(self.size_head(p))

    def roi_head(self, feats, boxes):
        """boxes [B,K,4] -> attributes for each candidate."""
        _, f2, f3, _ = feats
        inner2 = _pool_region(f2, boxes, soft=0.10)
        inner3 = _pool_region(f3, boxes, soft=0.14)
        outer2 = _pool_region(f2, boxes * torch.tensor([1.0, 1.0, 1.7, 1.7],
                                                      device=boxes.device, dtype=boxes.dtype),
                              soft=0.10)
        ring = outer2 - inner2
        h = self.attr_fc(torch.cat([inner2, inner3, ring], dim=-1))
        return {
            "box_delta": 0.15 * torch.tanh(self.box_head(h)),
            "domain_logit": self.domain_head(h).squeeze(-1),
            "invert_logit": self.invert_head(h).squeeze(-1),
            "bg": torch.sigmoid(self.bg_head(h)),
            "presence_logit": self.presence_head(h).squeeze(-1),
            "hidden": h,
        }

    def make_proposals(self, center_logits, size_map, topk=None):
        """Select local-maxima peaks and form boxes [B,K,4]."""
        topk = topk or self.max_proposals
        b, _, h, w = center_logits.shape
        prob = torch.sigmoid(center_logits[:, 0])
        localmax = F.max_pool2d(prob[:, None], 3, stride=1, padding=1)[:, 0]
        peak = (prob >= localmax - 1e-6) * prob
        scores, indices = peak.flatten(1).topk(min(topk, h * w), dim=1)
        # If all peaks are zero, still return the global maximum as one proposal.
        ys = (indices // w).float()
        xs = (indices % w).float()
        centers = torch.stack([(xs + 0.5) / w, (ys + 0.5) / h], dim=-1)
        # Gather sizes at the selected cells.
        idx = indices[..., None].expand(-1, -1, 2)
        flat_size = size_map.flatten(2).transpose(1, 2)       # [B,HW,2]
        sizes = flat_size.gather(1, idx)
        boxes = torch.cat([centers, sizes.clamp(min=0.03)], dim=-1)
        return boxes, scores

    def proposals(self, feats, topk=None):
        center_logits, size_map = self.dense_outputs(feats)
        boxes, peak_scores = self.make_proposals(center_logits, size_map, topk)
        roi = self.roi_head(feats, boxes)
        refined = (boxes + roi["box_delta"]).clamp(0.0, 1.0)
        # Proposal ranking uses dense objectness; candidate presence is a
        # separate ROI attribute consumed by the verifier / rejection step.
        score = peak_scores
        order = score.argsort(dim=1, descending=True)
        gather = order.unsqueeze(-1)
        out = {
            "boxes": boxes.gather(1, gather.expand(-1, -1, 4)),
            "refined_boxes": refined.gather(1, gather.expand(-1, -1, 4)),
            "scores": score.gather(1, order),
            "peak_scores": peak_scores.gather(1, order),
            "presence_logit": roi["presence_logit"].gather(1, order),
            "domain_logit": roi["domain_logit"].gather(1, order),
            "invert_logit": roi["invert_logit"].gather(1, order),
            "bg": roi["bg"].gather(1, order.unsqueeze(-1).expand(-1, -1, 3)),
            "center_logits": center_logits,
            "size_map": size_map,
        }
        return out

    def forward(self, x):
        feats = self.backbone(x)
        out = self.proposals(feats)
        out["best_idx"] = out["scores"].argmax(dim=1)
        return out

    def predict_best(self, x):
        """Return top-1 proposal attributes as [B,...] tensors."""
        out = self.forward(x)
        idx = out["best_idx"]
        b = x.shape[0]
        ar = torch.arange(b, device=x.device)
        return {
            "box": out["refined_boxes"][ar, idx],
            "raw_box": out["boxes"][ar, idx],
            "score": out["scores"][ar, idx],
            "presence_logit": out["presence_logit"][ar, idx],
            "domain_logit": out["domain_logit"][ar, idx],
            "invert_logit": out["invert_logit"][ar, idx],
            "bg": out["bg"][ar, idx],
            "proposals": out["refined_boxes"],
            "proposal_scores": out["scores"],
            "proposal_presence": out["presence_logit"],
            "proposal_domain": out["domain_logit"],
            "proposal_invert": out["invert_logit"],
            "proposal_bg": out["bg"],
        }


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
