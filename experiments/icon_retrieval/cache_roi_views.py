"""Build and cache RegionFront ROI crops for data_views splits.

The query screenshot is first resized to 64x64 only for the existing ROI
front.  The predicted normalized box/background is then applied to the original
128x128 screenshot through query_pipeline.build_query_batch.  The output is a
64x64 canonical query crop used by the part-aware encoder.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_region_front
from query_pipeline import build_query_batch
from train_views import load_split

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--out-dir", default="runs/part_aware/roi")
    parser.add_argument("--chunk", type=int, default=128)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    front = load_region_front(ROOT / args.front_ckpt, device)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        d = load_split(split)
        qs, boxes = [], []
        for s in range(0, d["shots"].shape[0], args.chunk):
            x = d["shots"][s:s + args.chunk].float().div(255).to(device)
            small = F.interpolate(x, size=(64, 64), mode="bilinear",
                                  align_corners=False)
            out = front.predict_best(small)
            box = out["box"]
            bg = out["bg"]
            inv = torch.sigmoid(out["invert_logit"])
            q = build_query_batch(x, box, bg, inv, use_bg=True)
            qs.append((q.clamp(0, 1) * 255).round().to(torch.uint8).cpu())
            boxes.append(box.cpu())
        q = torch.cat(qs, 0)
        boxes = torch.cat(boxes, 0)
        out = {
            "shots": q,
            "labels": d["labels"],
            "variants": d["variants"],
            "domains": d["domains"],
            "boxes": boxes,
            "meta": {"split": split, "source": "RegionFrontNet ROI crop",
                     "front_ckpt": args.front_ckpt},
        }
        p = out_dir / f"{split}.pt"
        torch.save(out, p)
        print(f"saved {p} shots={tuple(q.shape)}", flush=True)


if __name__ == "__main__":
    main()
