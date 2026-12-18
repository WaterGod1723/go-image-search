"""Build a local-view stress-test dataset from the public icon splits.

Three query variants per icon:
  0 clean: random icon position, normal text/background
  1 occluded: a rectangle removes 35-55% of the icon bbox
  2 local: only a 45-65% window of the icon bbox remains (upscaled to 128)

Train uses the public train icons, val uses public val icons, and test uses
the previously unused public test icons.  The user's 15 screenshots are never
touched here.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hr_screen_data import (
    CANVAS, build_split, load_color_hr, render_mono_hr, synthesize_one_hr,
)

ROOT = Path(__file__).resolve().parent


def _border_fill(shot):
    arr = np.asarray(shot)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    return np.median(border, axis=0).astype(np.float32)


def _bbox(mask):
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[0]
    ys, xs = np.where(arr > 0.05)
    if len(xs) == 0:
        return 0, 0, arr.shape[-1], arr.shape[-2]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _shift_to_random_center(shot, mask, rng, canvas=CANVAS):
    """Shift the whole rendered screenshot so the icon is not position-predictable."""
    arr = np.asarray(shot).transpose(1, 2, 0).astype(np.float32)
    marr = np.asarray(mask[0]).astype(np.float32)
    x0, y0, x1, y1 = _bbox(marr)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    bw, bh = x1 - x0, y1 - y0
    min_cx, max_cx = bw / 2.0 + 3.0, canvas - bw / 2.0 - 3.0
    min_cy, max_cy = bh / 2.0 + 3.0, canvas - bh / 2.0 - 3.0
    if min_cx > max_cx:
        min_cx = max_cx = canvas / 2.0
    if min_cy > max_cy:
        min_cy = max_cy = canvas / 2.0
    tx = rng.uniform(min_cx, max_cx)
    ty = rng.uniform(min_cy, max_cy)
    dx = int(round(tx - cx))
    dy = int(round(ty - cy))

    fill = _border_fill(arr)
    out = np.empty_like(arr)
    out[:] = fill
    sx0, sx1 = max(0, -dx), min(canvas, canvas - dx)
    sy0, sy1 = max(0, -dy), min(canvas, canvas - dy)
    out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = arr[sy0:sy1, sx0:sx1]
    mout = np.zeros_like(marr)
    mout[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = marr[sy0:sy1, sx0:sx1]
    return (torch.from_numpy(out.transpose(2, 0, 1).copy()),
            torch.from_numpy(mout.copy()))


def _occlude(shot, mask, rng, canvas=CANVAS, frac=(0.35, 0.55)):
    arr = np.asarray(shot).copy()
    x0, y0, x1, y1 = _bbox(mask)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    ow = max(3, int(round(bw * rng.uniform(*frac))))
    oh = max(3, int(round(bh * rng.uniform(*frac))))
    ox = rng.randint(x0, max(x0, x1 - ow))
    oy = rng.randint(y0, max(y0, y1 - oh))
    fill = _border_fill(arr)
    arr[oy:oy + oh, ox:ox + ow, :] = fill
    return torch.from_numpy(arr)


def _local_crop(shot, mask, rng, canvas=CANVAS, frac=(0.45, 0.65)):
    x0, y0, x1, y1 = _bbox(mask)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    ww = max(4, int(round(bw * rng.uniform(*frac))))
    hh = max(4, int(round(bh * rng.uniform(*frac))))
    wx0 = rng.randint(x0, max(x0, x1 - ww))
    wy0 = rng.randint(y0, max(y0, y1 - hh))
    crop = shot[:, wy0:wy0 + hh, wx0:wx0 + ww]
    crop = crop[None]
    crop = F.interpolate(crop, size=(canvas, canvas), mode="bilinear",
                         align_corners=False)[0]
    return crop


def make_variant(shot, mask, rng, variant):
    shot, mask = _shift_to_random_center(shot, mask, rng)
    if variant == 1:
        shot = _occlude(shot, mask, rng)
    elif variant == 2:
        shot = _local_crop(shot, mask, rng)
    return shot.clamp(0.0, 1.0), mask


def build_local_split(mono_masks, color_rgb, color_alpha, mono_names, color_names,
                      variants, seed, canvas=CANVAS):
    rng = random.Random(seed)
    shots, domains, names, labels, vids = [], [], [], [], []
    t0 = time.time()
    for domain in (0, 1):
        n = mono_masks.shape[0] if domain == 0 else color_rgb.shape[0]
        nm_list = mono_names if domain == 0 else color_names
        offset = 0 if domain == 0 else len(mono_names)
        for i in range(n):
            for variant in range(variants):
                if domain == 0:
                    shot, mask = synthesize_one_hr(
                        mono_masks[i], None, None, 0, rng, canvas=canvas)
                else:
                    shot, mask = synthesize_one_hr(
                        None, color_rgb[i], color_alpha[i], 1, rng, canvas=canvas)
                shot, _ = make_variant(shot, mask, rng, variant)
                shots.append((shot * 255).round().clamp(0, 255).to(torch.uint8))
                domains.append(domain)
                names.append(nm_list[i])
                labels.append(offset + i)
                vids.append(variant)
    shots = torch.stack(shots, 0)
    print(f"built {len(shots)} local-view screenshots in {time.time()-t0:.1f}s",
          flush=True)
    return {
        "shots": shots,
        "domains": torch.tensor(domains, dtype=torch.uint8),
        "names": names,
        "labels": torch.tensor(labels, dtype=torch.long),
        "variants": torch.tensor(vids, dtype=torch.uint8),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data_views")
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=202604)
    args = parser.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    for split, seed in (("train", args.seed), ("val", args.seed + 1),
                        ("test", args.seed + 2)):
        mono_masks = render_mono_hr(mono[split])
        color_rgb, color_alpha = load_color_hr(color[split])
        d = build_local_split(
            mono_masks, color_rgb, color_alpha, mono[split], color[split],
            args.variants, seed)
        d["meta"] = {
            "split": split, "variants": args.variants, "seed": seed,
            "canvas": CANVAS, "mono": len(mono[split]),
            "color": len(color[split]),
        }
        torch.save(d, out_dir / f"{split}.pt")
        print(f"saved {out_dir / f'{split}.pt'}", flush=True)


if __name__ == "__main__":
    main()
