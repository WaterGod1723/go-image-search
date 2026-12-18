"""Build 128px screenshot data with icon masks for active-cropping RL.

The icon is intentionally smaller than in the saliency dataset so a coarse
3x3 glimpse can remove surrounding text/background before the icon becomes
too small for the frozen 64px encoder.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from hr_screen_data import load_color_hr, render_mono_hr, synthesize_one_hr

ROOT = Path(__file__).resolve().parent


def build(split, variants, seed, canvas=128, icon_scale=0.55, random_pos=False):
    mono = json.loads((ROOT / "data/splits.json").read_text())
    color = json.loads((ROOT / "data_color/splits.json").read_text())
    mono_names, color_names = mono[split], color[split]
    mm = render_mono_hr(mono_names, canvas=canvas)
    cr, ca = load_color_hr(color_names, canvas=canvas)
    rng = random.Random(seed)
    shots, masks, domains, gids, names = [], [], [], [], []
    t0 = time.time()
    for domain, (n, nm_list) in enumerate(((len(mono_names), mono_names),
                                           (len(color_names), color_names))):
        for i in range(n):
            for _ in range(variants):
                if domain == 0:
                    shot, mask = synthesize_one_hr(
                        mm[i], None, None, 0, rng, canvas=canvas,
                        icon_scale=icon_scale, random_pos=random_pos)
                else:
                    shot, mask = synthesize_one_hr(
                        None, cr[i], ca[i], 1, rng, canvas=canvas,
                        icon_scale=icon_scale, random_pos=random_pos)
                shots.append((shot * 255).round().clamp(0, 255).to(torch.uint8))
                masks.append((mask * 255).round().clamp(0, 255).to(torch.uint8))
                domains.append(domain)
                gids.append(i + (len(mono_names) if domain == 1 else 0))
                names.append(nm_list[i])
    out = {
        "shots": torch.stack(shots),
        "masks": torch.stack(masks),
        "domains": torch.tensor(domains, dtype=torch.uint8),
        "labels": torch.tensor(gids, dtype=torch.int64),
        "names": names,
        "meta": {"split": split, "variants": variants, "seed": seed,
                 "canvas": canvas, "icon_scale": icon_scale,
                 "random_pos": random_pos,
                 "gallery_size": len(mono_names) + len(color_names)},
    }
    el = time.time() - t0
    print(f"{split}: {len(shots)} shots in {el:.1f}s "
          f"gallery={out['meta']['gallery_size']} "
          f"mean mask area={out['masks'].float().mean().item() / 255:.3f}",
          flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data_rl")
    p.add_argument("--train-variants", type=int, default=2)
    p.add_argument("--val-variants", type=int, default=2)
    p.add_argument("--test-variants", type=int, default=2)
    p.add_argument("--icon-scale", type=float, default=0.55)
    p.add_argument("--random-pos", action="store_true")
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for split, variants, seed in (("train", args.train_variants, args.seed),
                                  ("val", args.val_variants, args.seed + 1),
                                  ("test", args.test_variants, args.seed + 2)):
        d = build(split, variants, seed, icon_scale=args.icon_scale,
                  random_pos=args.random_pos)
        torch.save(d, out / f"{split}.pt")


if __name__ == "__main__":
    main()
