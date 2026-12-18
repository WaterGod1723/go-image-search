"""Synthetic screenshot generator for learned query-region extraction.

Builds screenshot-like images (icon + optional label text + varied background,
card, scale and placement) from the public Lucide / Twemoji training icons.
Only train/val splits are used; the user's custom directory is never touched.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from evaluate import load_masks
from evaluate_color import load_color_icons
from icon_utils import rgba_to_pil

ROOT = Path(__file__).resolve().parent
CANVAS = 64
FONT_PATHS = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
]
CN_LABELS = [
    "工作台", "银行", "客服", "完成登记", "住宅", "火车", "支付", "设置", "首页",
    "账单", "搜索", "图标", "会员", "出行", "保险", "收入", "培训", "餐饮", "礼品",
    "医疗", "维修", "租赁", "理财", "购物", "工资", "缴费", "外卖", "学习",
]
EN_LABELS = [
    "home", "search", "settings", "account", "dashboard", "support_agent", "train",
    "icon", "profile", "payment", "bill", "report", "menu", "grid_view", "fact_check",
    "shopping", "medical", "insurance", "wallet", "delivery", "service", "work",
]


def _load_font(size, rng=None):
    paths = [p for p in FONT_PATHS if Path(p).exists()]
    if rng is not None and paths:
        paths = [rng.choice(paths)]
    for p in paths:
        try:
            return ImageFont.truetype(p, max(6, int(size)))
        except Exception:
            continue
    return ImageFont.load_default()


def _bg_color(rng):
    style = rng.random()
    if style < 0.30:
        v = rng.uniform(0.94, 1.0)
        return np.array([v, v, v], dtype=np.float32)
    if style < 0.45:
        base = np.array([rng.uniform(0.75, 1.0) for _ in range(3)], dtype=np.float32)
        return base
    if style < 0.65:
        v = rng.uniform(0.03, 0.22)
        tint = rng.uniform(-0.02, 0.02)
        return np.clip(np.array([v, v, v]) + tint, 0, 1).astype(np.float32)
    if style < 0.75:
        # saturated selection / card color such as red / blue / green
        c = np.array([rng.uniform(0.55, 1.0), rng.uniform(0.02, 0.25), rng.uniform(0.02, 0.25)])
        order = [0, 1, 2]
        rng.shuffle(order)
        return c[order].astype(np.float32)
    return np.array([rng.uniform(0.05, 0.95) for _ in range(3)], dtype=np.float32)


def _lum(c):
    return float(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])


def _text_color(bg):
    if _lum(bg) > 0.5:
        v = rng_val(0.25, 0.55)
    else:
        v = rng_val(0.65, 0.95)
    return int(v * 255)


def rng_val(lo, hi):
    return random.uniform(lo, hi)


def _icon_rgba(imask, rgb, alpha, domain, bg, rng, mono_color=None):
    """Return canonical 64x64 RGBA PIL image, optionally colour-jittered."""
    if domain == 0:
        # mono mask: dark strokes on light bg, light strokes on dark bg
        a = imask.numpy().astype(np.float32)
        if rng.random() < 0.45:
            k = 3
            a = F.max_pool2d(torch.from_numpy(a)[None, None], k, stride=1, padding=k // 2)[0, 0].numpy()
            a = np.clip(a, 0, 1)
        if mono_color is None:
            if _lum(bg) > 0.5:
                mono_color = rng.uniform(0.08, 0.38)
            else:
                mono_color = rng.uniform(0.72, 0.98)
        v = mono_color
        rgb_icon = np.ones((64, 64, 3), dtype=np.float32) * v
        arr = np.concatenate([rgb_icon, a[..., None]], axis=-1)
        return rgba_to_pil(*[arr[..., :3], arr[..., 3]])
    r = rgb.numpy().astype(np.float32)
    if r.ndim == 3 and r.shape[0] == 3:
        r = r.transpose(1, 2, 0)
    a = alpha.numpy().astype(np.float32)
    if a.ndim == 3:
        a = a[0]
    # mild brightness / saturation jitter so the extractor does not rely on exact colours
    if rng.random() < 0.6:
        br = rng.uniform(0.85, 1.15)
        gray = r.mean(axis=-1, keepdims=True)
        sat = rng.uniform(0.85, 1.15)
        r = np.clip((gray + (r - gray) * sat) * br, 0, 1)
    # style augmentation: add a dark hand-drawn-looking outline to some coloured icons
    if domain == 1 and rng.random() < 0.65:
        k = 3 if rng.random() < 0.6 else 5
        at = torch.from_numpy(a)[None, None]
        dil = F.max_pool2d(at, k, stride=1, padding=k // 2)[0, 0].numpy()
        edge = np.clip(dil - a, 0, 1)
        if edge.max() > 0.05:
            oc = np.array([rng.uniform(0.08, 0.22), rng.uniform(0.06, 0.18), rng.uniform(0.05, 0.16)],
                          dtype=np.float32)
            out_a = np.clip(a + edge, 0, 1)
            w = edge[..., None] / np.maximum(out_a[..., None], 1e-6)
            r = (r * (1 - w) + oc[None, None, :] * w).astype(np.float32)
            a = out_a.astype(np.float32)
    return rgba_to_pil(r, a)


def synthesize_one(imask, rgb, alpha, domain, rng):
    """Return (screenshot [3,64,64] float32, mask [1,64,64] float32)."""
    # choose low-res screenshot canvas
    aspect = rng.uniform(0.72, 1.55) if rng.random() < 0.75 else rng.uniform(0.78, 1.28)
    H = rng.randint(112, 176)
    W = max(80, min(208, int(round(H * aspect))))
    bg = _bg_color(rng)
    canvas = Image.new("RGB", (W, H), tuple((bg * 255).astype(np.uint8)))

    # occasional UI card / selection rectangle
    if rng.random() < 0.18:
        card = _bg_color(rng)
        m = rng.randint(0, int(min(W, H) * 0.08))
        d = ImageDraw.Draw(canvas)
        d.rectangle([m, m, W - m, H - m], fill=tuple((card * 255).astype(np.uint8)))
        # keep icon/text on the card; remove card only from target mask
        bg = card

    mono_color = None
    if domain == 0:
        if _lum(bg) > 0.5:
            mono_color = rng.uniform(0.08, 0.38)
        else:
            mono_color = rng.uniform(0.72, 0.98)
    icon_im = _icon_rgba(imask, rgb, alpha, domain, bg, rng, mono_color=mono_color)
    has_text = rng.random() < 0.86
    max_side = min(W, H)
    if has_text:
        frac = rng.uniform(0.32, 0.55) if rng.random() < 0.70 else rng.uniform(0.24, 0.38)
        cy = rng.uniform(0.04, 0.11) * H
        text_y = None
    else:
        frac = rng.uniform(0.50, 0.92)
        cy = rng.uniform(0.04, 0.18) * H
    size = max(10, int(round(max_side * frac)))
    iw, ih = icon_im.size
    s = size / max(iw, ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    # avoid overflow
    if nw > W - 4:
        sc = (W - 4) / nw
        nw, nh = max(1, int(nw * sc)), max(1, int(nh * sc))
    if nh > H - 4:
        sc = (H - 4) / nh
        nw, nh = max(1, int(nw * sc)), max(1, int(nh * sc))
    icon_resized = icon_im.resize((nw, nh), Image.LANCZOS)
    cx_frac = 0.5 + rng.uniform(-0.08, 0.08) if has_text else 0.5
    x0 = int(round(cx_frac * W - nw / 2))
    y0 = int(round(cy * H)) if has_text else int(round((H - nh) / 2 + rng.uniform(-0.05, 0.05) * H))
    x0 = max(0, min(W - nw, x0))
    y0 = max(0, min(H - nh, y0))
    icon_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    icon_layer.alpha_composite(icon_resized, (x0, y0))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), icon_layer).convert("RGB")
    mask_layer = Image.new("L", (W, H), 0)
    mask_layer.paste(icon_resized.getchannel("A"), (x0, y0))

    text_layer = Image.new("L", (W, H), 0)
    text_color_val = 0
    if has_text:
        tdraw = ImageDraw.Draw(text_layer)
        nlines = 1 if rng.random() < 0.65 else 2
        text_bottom = y0 + nh
        gap = int(H * rng.uniform(0.025, 0.075))
        # strong dark or light label text, like real UI screenshots
        style = rng.random()
        if domain == 0 and mono_color is not None and style < 0.50:
            text_color_val = int(np.clip(mono_color * 255 + rng.uniform(-18, 28), 0, 255))
        elif style < 0.50:
            text_color_val = int(rng.uniform(0.08, 0.38) * 255)
        elif style < 0.84:
            text_color_val = int(rng.uniform(0.70, 0.98) * 255)
        else:
            text_color_val = int(rng.uniform(0.36, 0.65) * 255)
        if abs(_lum(bg) * 255 - text_color_val) < 30:
            text_color_val = 30 if text_color_val > 128 else 225
        for li in range(nlines):
            if rng.random() < 0.58:
                txt = rng.choice(CN_LABELS)
            else:
                txt = rng.choice(EN_LABELS)
                if rng.random() < 0.30:
                    txt += ".png"
            fs = int(max(8, H * rng.uniform(0.105, 0.20)))
            font = _load_font(fs, rng)
            bbox = tdraw.textbbox((0, 0), txt, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = int(W / 2 - tw / 2 + rng.uniform(-0.05, 0.05) * W)
            if tw < W - 4:
                tx = max(2, min(W - tw - 2, tx))
            else:
                tx = 2
            line_h = int(th * 1.38)
            if li == 0:
                ty = min(H - 2 - th - (nlines - 1) * line_h, text_bottom + gap)
                ty = max(1, ty)
            ty_line = ty + li * line_h
            if ty_line + th > H - 2:
                break
            tdraw.text((tx, ty_line), txt, fill=255, font=font)
        if text_color_val > 0 and text_layer.getbbox() is not None:
            solid = Image.new("RGB", (W, H), (text_color_val, text_color_val, text_color_val))
            canvas = Image.composite(solid, canvas, text_layer)

    # resize to network input, masks to same grid
    shot = np.asarray(canvas.resize((CANVAS, CANVAS), Image.LANCZOS), dtype=np.float32) / 255.0
    m = np.asarray(mask_layer.resize((CANVAS, CANVAS), Image.LANCZOS), dtype=np.float32) / 255.0
    tmask = np.asarray(text_layer.resize((CANVAS, CANVAS), Image.LANCZOS), dtype=np.float32) / 255.0
    tmask = tmask * (1.0 - m)  # text only outside icon
    shot_t = torch.from_numpy(shot.transpose(2, 0, 1).astype(np.float32))
    m_t = torch.from_numpy(m[None].astype(np.float32))
    t_t = torch.from_numpy(tmask[None].astype(np.float32))
    return shot_t, m_t, t_t


def build_split(mono_masks, mono_names, color_rgb, color_alpha, color_names, variants, seed):
    rng = random.Random(seed)
    shots, masks, texts, domains, names = [], [], [], [], []
    t0 = time.time()
    for domain in (0, 1):
        n = mono_masks.shape[0] if domain == 0 else color_rgb.shape[0]
        for i in range(n):
            for v in range(variants):
                if domain == 0:
                    shot, m, tm = synthesize_one(mono_masks[i, 0], None, None, 0, rng)
                    nm = mono_names[i]
                else:
                    shot, m, tm = synthesize_one(None, color_rgb[i], color_alpha[i], 1, rng)
                    nm = color_names[i]
                shots.append(shot)
                masks.append(m)
                texts.append(tm)
                domains.append(domain)
                names.append(nm)
    shots = torch.stack(shots)
    masks = torch.stack(masks)
    texts = torch.stack(texts)
    print(f"built {len(shots)} screenshots in {time.time()-t0:.1f}s "
          f"mean icon area {masks.mean().item():.3f} mean text area {texts.mean().item():.3f}", flush=True)
    return {
        "shots": (shots * 255).round().clamp(0, 255).to(torch.uint8),
        "masks": (masks * 255).round().clamp(0, 255).to(torch.uint8),
        "texts": (texts * 255).round().clamp(0, 255).to(torch.uint8),
        "domains": torch.tensor(domains, dtype=torch.uint8),
        "names": names,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data_screens")
    parser.add_argument("--train-variants", type=int, default=3)
    parser.add_argument("--val-variants", type=int, default=2)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    mono_tr = load_masks(mono["train"]); mono_va = load_masks(mono["val"])
    col_tr_rgb, col_tr_a = load_color_icons(color["train"])
    col_va_rgb, col_va_a = load_color_icons(color["val"])
    tr = build_split(mono_tr, mono["train"], col_tr_rgb, col_tr_a, color["train"],
                     args.train_variants, args.seed)
    tr["meta"] = {"split": "train", "variants": args.train_variants, "seed": args.seed}
    torch.save(tr, out_dir / "train.pt")
    va = build_split(mono_va, mono["val"], col_va_rgb, col_va_a, color["val"],
                     args.val_variants, args.seed + 1)
    va["meta"] = {"split": "val", "variants": args.val_variants, "seed": args.seed + 1}
    torch.save(va, out_dir / "val.pt")
    print("saved", out_dir / "train.pt", out_dir / "val.pt")


if __name__ == "__main__":
    main()
