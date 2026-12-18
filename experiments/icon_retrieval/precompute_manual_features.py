"""Cache handcrafted feature groups for the manual-fusion experiment.

Only public train/val/test splits are processed.  The 15 user screenshots are
never read here; they are reserved for the final holdout evaluation.
"""

import argparse
import json
from pathlib import Path

import torch

from manual_features import compute_manual_features
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/manual_fusion/features")
    parser.add_argument("--chunk", type=int, default=256)
    args = parser.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    for split in ("train", "val", "test"):
        roi = torch.load(ROOT / "runs/part_aware/roi" / f"{split}.pt",
                         map_location="cpu", weights_only=False)
        gallery = load_gallery_images(split)
        qf = compute_manual_features(roi["shots"], chunk=args.chunk)
        gf = compute_manual_features(gallery, chunk=args.chunk)
        n_mono = len(mono[split])
        n_color = len(color[split])
        n_icons = n_mono + n_color
        n_variants = int(roi["shots"].shape[0] // n_icons)
        assert n_variants * n_icons == int(roi["shots"].shape[0])

        cache = {
            "labels": roi["labels"],
            "variants": roi["variants"],
            "domains": roi["domains"],
            "n_icons": n_icons,
            "n_mono": n_mono,
            "n_color": n_color,
            "n_variants": n_variants,
            "g_domains": torch.cat([
                torch.zeros(n_mono, dtype=torch.uint8),
                torch.ones(n_color, dtype=torch.uint8),
            ]),
        }
        for name in qf:
            cache[name] = qf[name]
            cache[f"g_{name}"] = gf[name]
        torch.save(cache, out_dir / f"{split}.pt")
        print(f"{split}: queries={roi['shots'].shape[0]} "
              f"gallery={gallery.shape[0]} "
              f"dims={ {k: v.shape[1] for k, v in qf.items()} } saved",
              flush=True)


if __name__ == "__main__":
    main()
