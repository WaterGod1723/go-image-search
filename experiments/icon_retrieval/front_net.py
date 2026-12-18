"""No-mask multi-output front-end network for screenshot queries.

The network predicts compact, downstream-usable information from a screenshot:
  * icon centre + width/height (translation and scale)
  * icon style (monochrome vs colour)
  * contrast polarity (light icon on dark background or vice versa)
  * local background colour
  * icon-presence confidence

It deliberately does not predict a pixel mask.  A downstream query builder uses
the geometry to crop the icon, fills the canvas with the predicted background,
and optionally inverts monochrome queries whose polarity is reversed relative to
the white-background gallery.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
CANVAS = 64
ICON_SIZE = 44
DEFAULT_CKPT = "runs/front_net/best.pt"


def _conv_bn(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class QueryFrontNet(nn.Module):
    """Small multi-task CNN: screenshot -> geometry + style/context outputs."""

    def __init__(self, widths=(24, 48, 96, 128), hidden=192):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stem = nn.Sequential(_conv_bn(3, c1, stride=2), _conv_bn(c1, c1))       # 32
        self.stage1 = nn.Sequential(_conv_bn(c1, c1), _conv_bn(c1, c1))              # 32
        self.stage2 = nn.Sequential(_conv_bn(c1, c2, stride=2), _conv_bn(c2, c2))    # 16
        self.stage3 = nn.Sequential(_conv_bn(c2, c3, stride=2), _conv_bn(c3, c3))    # 8
        self.stage4 = nn.Sequential(_conv_bn(c3, c4, stride=2), _conv_bn(c4, c4))    # 4

        # Centre heat-map with a light 32x32 FPN path (2 px resolution at input).
        self.center_proj = nn.Conv2d(c2, c1, 1)
        self.center_head = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, 1),
        )

        feat_dim = 2 * c2 + 2 * c4
        self.attr_fc = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.SiLU(inplace=True),
        )
        self.size_head = nn.Linear(hidden, 2)       # w, h (normalized, sigmoid)
        self.domain_head = nn.Linear(hidden, 1)     # 0 mono, 1 colour
        self.invert_head = nn.Linear(hidden, 1)     # mono light-on-dark -> 1
        self.bg_head = nn.Linear(hidden, 3)         # background RGB
        self.presence_head = nn.Linear(hidden, 1)   # icon exists

    def forward(self, x):
        f1 = self.stage1(self.stem(x))       # [B,c1,32,32]
        f2 = self.stage2(f1)                 # [B,c2,16,16]
        f3 = self.stage3(f2)                 # [B,c3,8,8]
        f4 = self.stage4(f3)                 # [B,c4,4,4]

        p2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        center_logits = self.center_head(f1 + self.center_proj(p2))  # [B,1,32,32]
        b, _, h, w = center_logits.shape
        prob = F.softmax(center_logits.flatten(1), dim=1).view(b, 1, h, w)
        xs = (torch.arange(w, device=x.device, dtype=prob.dtype) + 0.5) / w
        ys = (torch.arange(h, device=x.device, dtype=prob.dtype) + 0.5) / h
        cx = (prob.sum(2).squeeze(1) * xs).sum(1)
        cy = (prob.sum(3).squeeze(1) * ys).sum(1)
        center = torch.stack([cx, cy], dim=1)

        pooled = torch.cat([
            f2.mean(dim=(2, 3)), f2.amax(dim=(2, 3)),
            f4.mean(dim=(2, 3)), f4.amax(dim=(2, 3)),
        ], dim=1)
        a = self.attr_fc(pooled)
        size = torch.sigmoid(self.size_head(a))
        bg = torch.sigmoid(self.bg_head(a))
        return {
            "center": center,
            "size": size,
            "center_logits": center_logits,
            "domain_logit": self.domain_head(a).squeeze(1),
            "invert_logit": self.invert_head(a).squeeze(1),
            "bg": bg,
            "presence_logit": self.presence_head(a).squeeze(1),
        }


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _luminance(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _local_bg(shot, mask):
    """Estimate local background RGB from pixels near, but outside, the icon.

    Used only to create training labels / evaluation oracle, never at inference.
    shot: [3,H,W] float32 [0,1], mask: [H,W] float32 [0,1].
    """
    ys, xs = np.where(mask > 0.08)
    if len(xs) == 0:
        rgb = shot.reshape(3, -1)
        return np.median(rgb, axis=1).astype(np.float32)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    h, w = mask.shape
    pad = 8
    rx0, rx1 = max(0, x0 - pad), min(w, x1 + pad)
    ry0, ry1 = max(0, y0 - pad), min(h, y1 + pad)
    sub_m = mask[ry0:ry1, rx0:rx1]
    sub_rgb = shot[:, ry0:ry1, rx0:rx1]
    sel = sub_m < 0.03
    if int(sel.sum()) >= 10:
        return np.median(sub_rgb[:, sel], axis=1).astype(np.float32)
    border = np.concatenate(
        [shot[:, 0, :], shot[:, -1, :], shot[:, :, 0], shot[:, :, -1]], axis=1
    )
    return np.median(border, axis=1).astype(np.float32)


def compute_front_targets(data):
    """Derive compact supervision from a screenshots dataset dict.

    Returns dict with boxes [N,4] (cx,cy,w,h in [0,1]), bg [N,3], domain [N],
    invert [N].  `invert` is 1 only for monochrome icons that are lighter than
    their local background (gallery mono icons are dark-on-white).
    """
    shots = data["shots"].float() / 255.0
    masks = data["masks"].float() / 255.0
    domains = data["domains"].long()
    n = shots.shape[0]
    boxes = torch.zeros(n, 4)
    bgs = torch.zeros(n, 3)
    invert = torch.zeros(n)
    for i in range(n):
        shot = shots[i].numpy()
        mask = masks[i, 0].numpy()
        ys, xs = np.where(mask > 0.08)
        if len(xs) == 0:
            box = torch.tensor([0.5, 0.5, 1.0, 1.0])
        else:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            box = torch.tensor([
                (x0 + x1) / 2.0 / CANVAS, (y0 + y1) / 2.0 / CANVAS,
                (x1 - x0) / float(CANVAS), (y1 - y0) / float(CANVAS),
            ])
        bg = _local_bg(shot, mask)
        boxes[i] = box
        bgs[i] = torch.from_numpy(bg)
        if int(domains[i]) == 0 and mask.sum() > 0:
            lum = 0.299 * shot[0] + 0.587 * shot[1] + 0.114 * shot[2]
            sel = mask > 0.5
            if not sel.any():
                sel = mask > 0.08
            icon_lum = float(lum[sel].mean())
            bg_lum = float(_luminance(bg))
            invert[i] = 1.0 if icon_lum > bg_lum else 0.0
    return {"boxes": boxes, "bg": bgs, "domain": domains.float(), "invert": invert}


def erase_icon(shot, mask, bg):
    """Create a synthetic no-icon negative by replacing icon pixels with local bg."""
    if shot.dim() == 4:
        bg = bg[:, :, None, None]
    else:
        bg = bg[:, None, None]
    return shot * (1.0 - mask) + bg * mask


def box_iou(a, b):
    """a, b: [N,4] cx,cy,w,h normalized -> IoU per sample."""
    ax0, ay0 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2
    ax1, ay1 = a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx0, by0 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2
    bx1, by1 = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = (torch.minimum(ax1, bx1) - torch.maximum(ax0, bx0)).clamp(min=0)
    ih = (torch.minimum(ay1, by1) - torch.maximum(ay0, by0)).clamp(min=0)
    inter = iw * ih
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return inter / union.clamp(min=1e-6)


@torch.no_grad()
def predict_front(model, image_tensor, device):
    """Predict front outputs for a single [3,64,64] float tensor in [0,1]."""
    model.eval()
    out = model(image_tensor.unsqueeze(0).to(device))
    return {k: v[0].detach().cpu() for k, v in out.items()}


def screenshot_to_letterbox_tensor(im, canvas=CANVAS):
    """Resize a screenshot preserving aspect ratio and pad to a square canvas.

    Returns (tensor [3,canvas,canvas], meta=(orig_w, orig_h, new_w, new_h, ox, oy)).
    """
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    arr = np.asarray(im, dtype=np.uint8)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    pad = np.median(border, axis=0).astype(np.uint8)
    scale = min(canvas / float(w), canvas / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGB", (canvas, canvas), tuple(int(v) for v in pad))
    ox = (canvas - nw) // 2
    oy = (canvas - nh) // 2
    out.paste(resized, (ox, oy))
    tensor = torch.from_numpy(
        (np.asarray(out, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy()
    )
    return tensor, (w, h, nw, nh, ox, oy)


def map_letterbox_box(box, meta, canvas=CANVAS):
    """Map a cx,cy,w,h box in letterboxed canvas coords to original-image coords."""
    w, h, nw, nh, ox, oy = meta
    cx, cy, bw, bh = [float(v) for v in box]
    x0 = max(0.0, min(float(canvas), (cx - bw / 2.0) * canvas) - ox) / nw
    x1 = max(0.0, min(float(canvas), (cx + bw / 2.0) * canvas) - ox) / nw
    y0 = max(0.0, min(float(canvas), (cy - bh / 2.0) * canvas) - oy) / nh
    y1 = max(0.0, min(float(canvas), (cy + bh / 2.0) * canvas) - oy) / nh
    return torch.tensor([(x0 + x1) / 2.0, (y0 + y1) / 2.0,
                         max(1e-3, x1 - x0), max(1e-3, y1 - y0)])


@torch.no_grad()
def predict_front_letterboxed(model, im, device):
    """Predict front outputs for a PIL image, preserving its aspect ratio."""
    t, meta = screenshot_to_letterbox_tensor(im)
    out = predict_front(model, t, device)
    out["box"] = map_letterbox_box(
        torch.cat([out["center"], out["size"]]), meta
    )
    out["letterbox_meta"] = meta
    return out


def box_to_pixels(box, w=CANVAS, h=CANVAS, pad=1.0):
    cx, cy, bw, bh = [float(v) for v in box]
    bw, bh = bw * pad, bh * pad
    x0 = max(0, min(w - 1, int(round((cx - bw / 2) * w))))
    y0 = max(0, min(h - 1, int(round((cy - bh / 2) * h))))
    x1 = max(x0 + 1, min(w, int(round((cx + bw / 2) * w))))
    y1 = max(y0 + 1, min(h, int(round((cy + bh / 2) * h))))
    return x0, y0, x1, y1


def build_query_tensor(shot_pil, box, bg=None, invert=False, use_bg=False,
                       pad=1.0, canvas=CANVAS, icon_size=ICON_SIZE):
    """Build a 64x64 query from a screenshot using predicted geometry/context.

    shot_pil: PIL RGB image (original screenshot).
    box: normalized cx,cy,w,h.
    bg: predicted/known background RGB in [0,1] (only used if use_bg).
    invert: reverse contrast polarity (monochrome light-on-dark -> dark-on-light).
    """
    im = ImageOps.exif_transpose(shot_pil).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = box_to_pixels(box, w, h, pad=pad)
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    scale = icon_size / float(max(cw, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    crop = crop.resize((nw, nh), Image.LANCZOS)
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    if invert:
        arr = 1.0 - arr
    if use_bg and bg is not None:
        fill = np.asarray(bg, dtype=np.float32).reshape(3)
        if invert:
            fill = 1.0 - fill
    else:
        fill = np.ones(3, dtype=np.float32)
    out = np.ones((canvas, canvas, 3), dtype=np.float32) * fill[None, None, :]
    ox = (canvas - nw) // 2
    oy = (canvas - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = arr
    return torch.from_numpy(out.transpose(2, 0, 1).astype(np.float32))


def save_front_ckpt(path, model, epoch, metrics, args=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": epoch,
                "metrics": metrics, "args": args or {}}, path)
