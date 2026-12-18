"""Handcrafted HOG baseline on the same RegionFront ROI query pipeline."""

import json
from pathlib import Path

import torch

from arch_common import topk_metrics
from shape_features import hog_descriptor
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def run():
    out = {}
    for split in ("val", "test"):
        roi = torch.load(ROOT / "runs/part_aware/roi" / f"{split}.pt",
                         map_location="cpu", weights_only=False)
        gallery = load_gallery_images(split)
        qs = []
        for s in range(0, roi["shots"].shape[0], 256):
            qs.append(hog_descriptor(roi["shots"][s:s + 256].float().div(255)))
        q = torch.cat(qs, 0)
        g = hog_descriptor(gallery)
        score = q @ g.T
        orders = score.argsort(dim=1, descending=True)
        r = {"all": topk_metrics(orders, roi["labels"])}
        for name, v in (("clean", 0), ("occluded", 1), ("local", 2)):
            m = roi["variants"] == v
            r[name] = topk_metrics(orders[m], roi["labels"][m])
        out[split] = r
        print(split, {k: (round(v["top1"], 3), round(v["top5"], 3))
                      for k, v in r.items()}, flush=True)
    (ROOT / "runs/part_aware/hog_roi.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
