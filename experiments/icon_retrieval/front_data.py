"""Generate target-like 64x64 screenshots for the front network.

Matches the layout distribution of the controlled scale-0.6-1 evaluation:
64x64 canvas, icon glyph longest side ~22-48 px, small labels below the icon,
random backgrounds/cards and style-preserving mono/color augmentation.
Only public train/val icons are used.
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
from screen_data import CN_LABELS, EN_LABELS, FONT_PATHS, _bg_color, _icon_rgba, _lum

ROOT = Path(__file__).resolve().parent
CANVAS = 64


def _font(size, rng):
    paths = [p for p in FONT_PATHS if Path(p).exists()]
    if paths:
        paths = [rng.choice(paths)]
    for p in paths:
        try:
            return ImageFont.truetype(p, max(6, int(size)))
        except Exception:
            continue
    return ImageFont.load_default()


def synthesize_one(imask, rgb, alpha, domain, rng):
    bg = _bg_color(rng)
    if rng.random() < 0.12:
        card = _bg_color(rng)
        m = rng.randint(0, 4)
        # draw the card directly onto the final RGB canvas below; store params
        card_params = (m, card)
        bg = card
    else:
        card_params = None
    lum = _lum(bg)
    mono_color = None
    if domain == 0:
        mono_color = rng.uniform(0.08, 0.38) if lum > 0.5 else rng.uniform(0.72, 0.98)
    icon_im = _icon_rgba(imask, rgb, alpha, domain, bg, rng, mono_color=mono_color)

    # Stronger stroke-thickness augmentation for monochrome glyphs.  Real UI
    # icon sets (Material etc.) often have thicker strokes than Lucide.
    if domain == 0 and rng.random() < 0.6:
        arr = np.asarray(icon_im).copy()
        a = torch.from_numpy(arr[..., 3].astype(np.float32) / 255.0)[None, None]
        k = rng.choice([3, 5, 7])
        a = F.max_pool2d(a, k, stride=1, padding=k // 2)[0, 0].clamp(0, 1)
        arr[..., 3] = (a.numpy() * 255.0).astype(np.uint8)
        icon_im = Image.fromarray(arr, "RGBA")

    # Crop the styled glyph to its visible bbox and resize longest side to target.
    arr = np.asarray(icon_im)
    ys, xs = np.where(arr[..., 3] > 8)
    if len(xs) == 0:
        ys, xs = np.array([0]), np.array([0])
    gx0, gx1 = int(xs.min()), int(xs.max()) + 1
    gy0, gy1 = int(ys.min()), int(ys.max()) + 1
    glyph = icon_im.crop((gx0, gy0, gx1, gy1))
    has_text = rng.random() < 0.85
    if has_text:
        target = 44.0 * rng.uniform(0.45, 1.05)
    else:
        target = 44.0 * rng.uniform(0.50, 1.25)
    gw, gh = glyph.size
    scale = target / float(max(gw, gh))
    nw = max(1, int(round(gw * scale)))
    nh = max(1, int(round(gh * scale)))
    glyph = glyph.resize((nw, nh), Image.LANCZOS)

    x0 = int(round(CANVAS / 2 + rng.uniform(-3, 3) - nw / 2))
    x0 = max(0, min(CANVAS - nw, x0))
    if has_text:
        y0 = int(rng.uniform(2, 8))
    else:
        y0 = int(round((CANVAS - nh) / 2 + rng.uniform(-4, 4)))
    y0 = max(0, min(CANVAS - nh, y0))

    canvas = Image.new("RGB", (CANVAS, CANVAS), tuple((np.clip(bg, 0, 1) * 255).astype(np.uint8)))
    if card_params is not None:
        m, card = card_params
        d = ImageDraw.Draw(canvas)
        d.rectangle([m, m, CANVAS - m, CANVAS - m],
                    fill=tuple((np.clip(card, 0, 1) * 255).astype(np.uint8)))
    layer = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    layer.alpha_composite(glyph, (x0, y0))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")
    mask_layer = Image.new("L", (CANVAS, CANVAS), 0)
    mask_layer.paste(glyph.getchannel("A"), (x0, y0))

    text_layer = Image.new("L", (CANVAS, CANVAS), 0)
    if has_text:
        draw = ImageDraw.Draw(canvas)
        txt = rng.choice(CN_LABELS) if rng.random() < 0.55 else (
            rng.choice(EN_LABELS) + (".png" if rng.random() < 0.25 else "")
        )
        fs = rng.uniform(6.5, 11.5)
        f = _font(fs, rng)
        bbox = draw.textbbox((0, 0), txt, font=f)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = int(CANVAS / 2 - tw / 2 + rng.uniform(-2, 2))
        tx = max(1, min(CANVAS - tw - 1, tx))
        max_gap = CANVAS - y0 - nh - th - 2
        if max_gap >= 1:
            # Wide range of icon-label gaps, including the large gaps seen in
            # real UI screenshots where the label sits near the bottom.
            gap = rng.uniform(1, min(28, max_gap))
            ty = int(round(y0 + nh + gap))
            ty = max(1, min(CANVAS - th - 1, ty))
            tv = int(rng.uniform(0.06, 0.36) * 255) if lum > 0.5 else int(rng.uniform(0.70, 0.98) * 255)
            if abs(lum * 255 - tv) < 30:
                tv = 20 if lum > 0.5 else 235
            # use a text mask so the icon mask remains clean
            tdraw = ImageDraw.Draw(text_layer)
            tdraw.text((tx, ty), txt, fill=255, font=f)
            if text_layer.getbbox() is not None:
                solid = Image.new("RGB", (CANVAS, CANVAS), (tv, tv, tv))
                canvas = Image.composite(solid, canvas, text_layer)

    shot = np.asarray(canvas, dtype=np.float32) / 255.0
    m = np.asarray(mask_layer, dtype=np.float32) / 255.0
    return (torch.from_numpy(shot.transpose(2, 0, 1).astype(np.float32)),
            torch.from_numpy(m[None].astype(np.float32)))


def build_split(mono_masks, mono_names, color_rgb, color_alpha, color_names, variants, seed):
    rng = random.Random(seed)
    shots, masks, domains, names = [], [], [], []
    t0 = time.time()
    for domain in (0, 1):
        n = mono_masks.shape[0] if domain == 0 else color_rgb.shape[0]
        for i in range(n):
            for v in range(variants):
                if domain == 0:
                    shot, m = synthesize_one(mono_masks[i, 0], None, None, 0, rng)
                    nm = mono_names[i]
                else:
                    shot, m = synthesize_one(None, color_rgb[i], color_alpha[i], 1, rng)
                    nm = color_names[i]
                shots.append(shot)
                masks.append(m)
                domains.append(domain)
                names.append(nm)
    shots = torch.stack(shots)
    masks = torch.stack(masks)
    print(f"built {len(shots)} target-like screenshots in {time.time()-t0:.1f}s "
          f"mean icon area {masks.mean().item():.3f}", flush=True)
    return {
        "shots": (shots * 255).round().clamp(0, 255).to(torch.uint8),
        "masks": (masks * 255).round().clamp(0, 255).to(torch.uint8),
        "domains": torch.tensor(domains, dtype=torch.uint8),
        "names": names,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data_screens_v3")
    parser.add_argument("--train-variants", type=int, default=4)
    parser.add_argument("--val-variants", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2025)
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
