"""Learned icon-region extractor for screenshot-style queries.

A small fully-convolutional segmentation network predicts the icon alpha mask
from an arbitrary screenshot (background, label text, cards, etc.).  The mask
is then used to crop / clean the query before the existing icon embedding
model is applied.  This is intentionally learned rather than rule-based so
new icon styles and background layouts do not need hand-written rules.
"""

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

CANVAS = 64


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class SaliencyNet(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128)):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.enc1 = _block(3, c1)
        self.enc2 = _block(c1, c2)
        self.enc3 = _block(c2, c3)
        self.bottleneck = _block(c3, c4)
        self.up3 = nn.Sequential(nn.Conv2d(c4 + c3, c3, 3, padding=1), nn.BatchNorm2d(c3), nn.SiLU(inplace=True))
        self.up2 = nn.Sequential(nn.Conv2d(c3 + c2, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.SiLU(inplace=True))
        self.up1 = nn.Sequential(nn.Conv2d(c2 + c1, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.SiLU(inplace=True))
        self.head = nn.Conv2d(c1, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)                 # 64
        e2 = self.enc2(F.max_pool2d(e1, 2))  # 32
        e3 = self.enc3(F.max_pool2d(e2, 2))  # 16
        b = self.bottleneck(F.max_pool2d(e3, 2))  # 8
        u3 = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        u3 = self.up3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(u3, scale_factor=2, mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, e1], dim=1))
        return self.head(u1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_mask(model, image_tensor, device, threshold=0.5):
    """image_tensor: [3,64,64] float [0,1] -> soft mask [1,64,64] CPU."""
    model.eval()
    x = image_tensor.unsqueeze(0).to(device)
    logits = model(x)
    return torch.sigmoid(logits)[0].cpu()


def screenshot_to_tensor(im):
    """Resize a full query screenshot to the 64x64 segmentation input without
    any hand-written foreground/background rules."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    arr = np.asarray(im.resize((CANVAS, CANVAS), Image.LANCZOS), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def select_main_region(mask64, threshold=0.25, dilate=5):
    """Pick the strongest connected region cluster of a learned saliency mask.

    Small isolated false positives (e.g. label strokes far below the icon) are
    discarded.  Nearby strokes of the same icon are merged by a small dilation,
    so disconnected line-icon parts stay together.  Returns (bbox, soft mask)
    in 64x64 mask coordinates or (None, None).
    """
    m = mask64[0].numpy()
    support = torch.from_numpy((m > threshold).astype(np.float32))[None, None]
    d = F.max_pool2d(support, dilate, stride=1, padding=dilate // 2)[0, 0].numpy() > 0
    h, w = d.shape
    vis = np.zeros_like(d, dtype=bool)
    best = None
    best_score = -1.0
    for y in range(h):
        for x in range(w):
            if not d[y, x] or vis[y, x]:
                continue
            q = deque([(y, x)])
            vis[y, x] = True
            pts = []
            while q:
                cy, cx = q.popleft()
                pts.append((cy, cx))
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and d[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx))
            ys = [p[0] for p in pts]
            xs = [p[1] for p in pts]
            y0, y1, x0, x1 = min(ys), max(ys) + 1, min(xs), max(xs) + 1
            score = float(m[y0:y1, x0:x1].sum())
            if score > best_score:
                best_score = score
                best = (x0, y0, x1, y1)
    if best is None or best_score <= 0:
        return None, None
    return best, m


def mask_to_clean_crop(original_im, mask64, canvas=CANVAS, icon_size=44):
    """Use the predicted 64x64 icon mask to clean the original screenshot and
    crop it to the normalized 64x64 icon input used by the gallery encoder.

    The strongest saliency region is selected, upsampled to the original image
    resolution and used as alpha; this keeps source pixels instead of a blurry
    64px resize.
    """
    im = ImageOps.exif_transpose(original_im).convert("RGB")
    w, h = im.size
    bbox, m = select_main_region(mask64)
    if bbox is None:
        raise ValueError("no icon region predicted")
    mx0, my0, mx1, my1 = bbox
    # map the mask-space bbox back to source pixels
    sx, sy = w / float(mask64.shape[-1]), h / float(mask64.shape[-2])
    x0, y0 = int(np.floor(mx0 * sx)), int(np.floor(my0 * sy))
    x1, y1 = int(np.ceil(mx1 * sx)), int(np.ceil(my1 * sy))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 1, x1)), min(h, max(y0 + 1, y1))
    m_up = F.interpolate(mask64[None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    alpha = torch.clamp((m_up - 0.10) / 0.50, 0.0, 1.0).numpy()
    arr = np.asarray(im, dtype=np.float32) / 255.0
    # If the screenshot has a uniform background colour, do not treat closed
    # background-coloured areas inside the outline (e.g. red card showing
    # through a line icon) as icon pixels.
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist_border = np.sqrt(((border - bg) ** 2).sum(-1))
    if float((dist_border < 0.06).mean()) > 0.75:
        dist = np.sqrt(((arr - bg) ** 2).sum(-1))
        color_alpha = np.clip((dist - 0.03) / 0.10, 0.0, 1.0).astype(np.float32)
        alpha = alpha * color_alpha
    rgb = arr[y0:y1, x0:x1]
    alpha = alpha[y0:y1, x0:x1]
    from icon_utils import normalize_icon, composite_tensor
    rgb64, a64 = normalize_icon(rgb, alpha, canvas=canvas, icon_size=icon_size)
    return composite_tensor(rgb64, a64, bg=[1.0, 1.0, 1.0])


def mask_bbox(mask64):
    m = mask64[0].numpy()
    ys, xs = np.where(m > 0.25)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
