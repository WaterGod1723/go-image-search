"""High-resolution (128x128) synthetic screenshots for pre-compression tests.

Monochrome icons are rendered from the public Lucide TTF at 128 px.  Colored
icons use the public 72x72 Twemoji source and are normalized onto the same
128 px canvas.  Only the public train/val splits are used; the user's
screenshots are never read here.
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

from icon_utils import normalize_icon, rgba_to_pil
from screen_data import (
    CN_LABELS, EN_LABELS, FONT_PATHS, _bg_color, _load_font, _lum,
)

ROOT = Path(__file__).resolve().parent
CANVAS = 128
SCALE = CANVAS / 64.0


def render_mono_hr(names, canvas=CANVAS, font_size=88):
    raw = ROOT / "data" / "raw" / "lucide"
    codepoints = json.loads((raw / "codepoints.json").read_text())
    font = ImageFont.truetype(str(raw / "lucide.ttf"), font_size)
    masks = []
    for name in names:
        ch = chr(codepoints[name])
        im = Image.new("L", (canvas, canvas), 0)
        draw = ImageDraw.Draw(im)
        bbox = draw.textbbox((0, 0), ch, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w <= 0 or h <= 0:
            masks.append(torch.zeros(canvas, canvas, dtype=torch.float32))
            continue
        x = (canvas - w) / 2.0 - bbox[0]
        y = (canvas - h) / 2.0 - bbox[1]
        draw.text((x, y), ch, font=font, fill=255)
        masks.append(torch.from_numpy(
            np.asarray(im, dtype=np.float32) / 255.0
        ))
    return torch.stack(masks, 0)


def load_color_hr(names, canvas=CANVAS, icon_size=88):
    raw = ROOT / "data_color" / "raw" / "twemoji" / "72x72"
    rgbs, alphas = [], []
    for name in names:
        p = raw / f"{name}.png"
        if p.exists():
            im = Image.open(p).convert("RGBA")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            rgb, alpha = normalize_icon(arr[..., :3], arr[..., 3],
                                        canvas=canvas, icon_size=icon_size)
        else:
            # Fallback for any icon whose raw file is absent.
            im = Image.open(ROOT / "data_color" / "icons" / f"{name}.png").convert("RGBA")
            im = im.resize((canvas, canvas), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            rgb, alpha = arr[..., :3], arr[..., 3]
        rgbs.append(rgb)
        alphas.append(alpha)
    return (torch.from_numpy(np.stack(rgbs)).permute(0, 3, 1, 2),
            torch.from_numpy(np.stack(alphas))[:, None])


def _odd_k(k64, scale):
    return max(3, int(round(k64 * scale)) | 1)


def _icon_rgba_hr(imask, rgb, alpha, domain, bg, rng, canvas):
    scale = canvas / 64.0
    lum = _lum(bg)
    if domain == 0:
        a = (imask.numpy().astype(np.float32)
             if torch.is_tensor(imask) else np.asarray(imask, dtype=np.float32))
        if rng.random() < 0.45:
            k = _odd_k(3, scale)
            a = F.max_pool2d(torch.from_numpy(a)[None, None], k,
                             stride=1, padding=k // 2)[0, 0].numpy()
            a = np.clip(a, 0, 1)
        if lum > 0.5:
            v = rng.uniform(0.08, 0.38)
        else:
            v = rng.uniform(0.72, 0.98)
        rgb_icon = np.ones((canvas, canvas, 3), dtype=np.float32) * v
        arr = np.concatenate([rgb_icon, a[..., None]], axis=-1)
        return rgba_to_pil(arr[..., :3], arr[..., 3])

    r = rgb.numpy().astype(np.float32)
    if r.shape[0] == 3:
        r = r.transpose(1, 2, 0)
    a = alpha.numpy().astype(np.float32)
    if a.ndim == 3:
        a = a[0]
    if rng.random() < 0.6:
        br = rng.uniform(0.85, 1.15)
        gray = r.mean(axis=-1, keepdims=True)
        sat = rng.uniform(0.85, 1.15)
        r = np.clip((gray + (r - gray) * sat) * br, 0, 1)
    if rng.random() < 0.65:
        k64 = 3 if rng.random() < 0.6 else 5
        k = _odd_k(k64, scale)
        at = torch.from_numpy(a)[None, None]
        dil = F.max_pool2d(at, k, stride=1, padding=k // 2)[0, 0].numpy()
        edge = np.clip(dil - a, 0, 1)
        if edge.max() > 0.05:
            oc = np.array([
                rng.uniform(0.08, 0.22),
                rng.uniform(0.06, 0.18),
                rng.uniform(0.05, 0.16),
            ], dtype=np.float32)
            out_a = np.clip(a + edge, 0, 1)
            w = edge[..., None] / np.maximum(out_a[..., None], 1e-6)
            r = (r * (1 - w) + oc[None, None, :] * w).astype(np.float32)
            a = out_a.astype(np.float32)
    return rgba_to_pil(r, a)


def synthesize_one_hr(imask, rgb, alpha, domain, rng, canvas=CANVAS, icon_scale=1.0,
                     random_pos=False):
    scale = canvas / 64.0
    bg = _bg_color(rng)
    card_params = None
    if rng.random() < 0.12:
        card = _bg_color(rng)
        m = rng.randint(0, int(round(4 * scale)))
        card_params = (m, card)
        bg = card
    lum = _lum(bg)
    icon_im = _icon_rgba_hr(imask, rgb, alpha, domain, bg, rng, canvas)

    # Match the stronger stroke augmentation used by the 64px front dataset.
    if domain == 0 and rng.random() < 0.6:
        arr = np.asarray(icon_im).copy()
        a = torch.from_numpy(arr[..., 3].astype(np.float32) / 255.0)[None, None]
        k64 = rng.choice([3, 5, 7])
        k = _odd_k(k64, scale)
        a = F.max_pool2d(a, k, stride=1, padding=k // 2)[0, 0].clamp(0, 1)
        arr[..., 3] = (a.numpy() * 255.0).astype(np.uint8)
        icon_im = Image.fromarray(arr, "RGBA")

    arr = np.asarray(icon_im)
    ys, xs = np.where(arr[..., 3] > 8)
    if len(xs) == 0:
        ys, xs = np.array([0]), np.array([0])
    gx0, gx1 = int(xs.min()), int(xs.max()) + 1
    gy0, gy1 = int(ys.min()), int(ys.max()) + 1
    glyph = icon_im.crop((gx0, gy0, gx1, gy1))

    has_text = rng.random() < 0.85
    if has_text:
        target = 44.0 * scale * icon_scale * rng.uniform(0.45, 1.05)
    else:
        target = 44.0 * scale * icon_scale * rng.uniform(0.50, 1.25)
    gw, gh = glyph.size
    sc = target / float(max(gw, gh))
    nw = max(1, int(round(gw * sc)))
    nh = max(1, int(round(gh * sc)))
    glyph = glyph.resize((nw, nh), Image.LANCZOS)

    if random_pos:
        x0 = rng.randint(0, max(0, canvas - nw))
        y0 = rng.randint(0, max(0, canvas - nh))
    else:
        x0 = int(round(canvas / 2 + rng.uniform(-3, 3) * scale - nw / 2))
        x0 = max(0, min(canvas - nw, x0))
        if has_text:
            y0 = int(rng.uniform(2 * scale, 8 * scale))
        else:
            y0 = int(round((canvas - nh) / 2 + rng.uniform(-4, 4) * scale))
        y0 = max(0, min(canvas - nh, y0))

    shot = Image.new("RGB", (canvas, canvas),
                     tuple((np.clip(bg, 0, 1) * 255).astype(np.uint8)))
    if card_params is not None:
        m, card = card_params
        d = ImageDraw.Draw(shot)
        d.rectangle([m, m, canvas - m, canvas - m],
                    fill=tuple((np.clip(card, 0, 1) * 255).astype(np.uint8)))
    layer = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    layer.alpha_composite(glyph, (x0, y0))
    shot = Image.alpha_composite(shot.convert("RGBA"), layer).convert("RGB")

    if has_text:
        draw = ImageDraw.Draw(shot)
        txt = rng.choice(CN_LABELS) if rng.random() < 0.55 else (
            rng.choice(EN_LABELS) + (".png" if rng.random() < 0.25 else "")
        )
        fs = rng.uniform(6.5, 11.5) * scale
        font = _load_font(fs, rng)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = int(canvas / 2 - tw / 2 + rng.uniform(-2, 2) * scale)
        tx = max(1, min(canvas - tw - 1, tx))
        max_gap = canvas - y0 - nh - th - int(round(2 * scale))
        if max_gap >= 1:
            gap = rng.uniform(1.0 * scale, min(28.0 * scale, max_gap))
            ty = int(round(y0 + nh + gap))
            ty = max(1, min(canvas - th - 1, ty))
            if lum > 0.5:
                tv = int(rng.uniform(0.06, 0.36) * 255)
            else:
                tv = int(rng.uniform(0.70, 0.98) * 255)
            if abs(lum * 255 - tv) < 30:
                tv = 20 if lum > 0.5 else 235
            draw.text((tx, ty), txt, fill=(tv, tv, tv), font=font)

    shot = np.asarray(shot, dtype=np.float32) / 255.0
    mask = np.zeros((1, canvas, canvas), dtype=np.float32)
    mask[0, y0:y0 + nh, x0:x0 + nw] = np.asarray(
        glyph.getchannel("A"), dtype=np.float32) / 255.0
    return (torch.from_numpy(shot.transpose(2, 0, 1).astype(np.float32)),
            torch.from_numpy(mask))


def build_split(mono_masks, color_rgb, color_alpha, mono_names, color_names,
                variants, seed, canvas=CANVAS):
    rng = random.Random(seed)
    shots, domains, names = [], [], []
    t0 = time.time()
    for domain in (0, 1):
        n = mono_masks.shape[0] if domain == 0 else color_rgb.shape[0]
        nm_list = mono_names if domain == 0 else color_names
        for i in range(n):
            for _ in range(variants):
                if domain == 0:
                    shot, _ = synthesize_one_hr(
                        mono_masks[i], None, None, 0, rng, canvas=canvas)
                else:
                    shot, _ = synthesize_one_hr(
                        None, color_rgb[i], color_alpha[i], 1, rng, canvas=canvas)
                shots.append((shot * 255).round().clamp(0, 255).to(torch.uint8))
                domains.append(domain)
                names.append(nm_list[i])
    shots = torch.stack(shots, 0)
    print(f"built {len(shots)} {canvas}px screenshots in "
          f"{time.time()-t0:.1f}s", flush=True)
    return {
        "shots": shots,
        "domains": torch.tensor(domains, dtype=torch.uint8),
        "names": names,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data_screens_hr")
    parser.add_argument("--train-variants", type=int, default=2)
    parser.add_argument("--val-variants", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--canvas", type=int, default=CANVAS)
    args = parser.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    mono_tr = render_mono_hr(mono["train"], canvas=args.canvas)
    mono_va = render_mono_hr(mono["val"], canvas=args.canvas)
    col_tr_rgb, col_tr_a = load_color_hr(color["train"], canvas=args.canvas)
    col_va_rgb, col_va_a = load_color_hr(color["val"], canvas=args.canvas)
    tr = build_split(mono_tr, col_tr_rgb, col_tr_a, mono["train"], color["train"],
                     args.train_variants, args.seed, canvas=args.canvas)
    tr["meta"] = {"split": "train", "variants": args.train_variants,
                  "seed": args.seed, "canvas": args.canvas}
    torch.save(tr, out_dir / "train.pt")
    va = build_split(mono_va, col_va_rgb, col_va_a, mono["val"], color["val"],
                     args.val_variants, args.seed + 1, canvas=args.canvas)
    va["meta"] = {"split": "val", "variants": args.val_variants,
                  "seed": args.seed + 1, "canvas": args.canvas}
    torch.save(va, out_dir / "val.pt")
    print("saved", out_dir / "train.pt", out_dir / "val.pt", flush=True)


if __name__ == "__main__":
    main()
