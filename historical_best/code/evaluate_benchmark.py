#!/usr/bin/env python3
"""Reproduce the regular benchmark for the packaged historical best model.

The package intentionally does not contain the datasets (they are generated
from the public icon assets, see README).  Point --data-root at the original
repository checkout, which supplies:

    data/splits.json, data/icons/
    data_color/splits.json, data_color/icons/
    data_rl_pos_8v/<split>.pt

Example:
    python3 code/evaluate_benchmark.py --split test --candidates 100 \
      --out results/test_metrics.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pipeline import BG, FG, Pipeline, metrics_from_order


def load_public_gallery(data_root, split):
    """Build the clean gallery exactly as the original evaluation does."""
    data_root = Path(data_root)
    mono_names = json.loads((data_root / "data" / "splits.json").read_text())[split]
    color_names = json.loads((data_root / "data_color" / "splits.json").read_text())[split]

    images, names = [], []
    for name in mono_names:
        with Image.open(data_root / "data" / "icons" / f"{name}.png") as im:
            mask = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        images.append(mask[None] * FG[:, None, None] + (1.0 - mask[None]) * BG[:, None, None])
        names.append(name)
    for name in color_names:
        with Image.open(data_root / "data_color" / "icons" / f"{name}.png") as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        rgb = rgba[..., :3].transpose(2, 0, 1)
        alpha = rgba[..., 3:4].transpose(2, 0, 1)
        images.append(rgb * alpha + (1.0 - alpha))
        names.append(name)
    return torch.from_numpy(np.stack(images).astype(np.float32)), names


def main():
    default_data_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=str(default_data_root),
                   help="original repo root containing data/ and data_rl_pos_8v/")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--weights", default=None, help="weights directory (default: ../weights)")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--candidates", type=int, default=100)
    p.add_argument("--encode-batch", type=int, default=16)
    p.add_argument("--rerank-batch", type=int, default=8)
    p.add_argument("--out", default="", help="optional JSON output path")
    args = p.parse_args()

    data_root = Path(args.data_root)
    t0 = time.time()
    pipeline = Pipeline(args.weights, args.device)
    gallery, names = load_public_gallery(data_root, args.split)
    index = pipeline.build_index_from_tensors(gallery, names=names)
    print(f"gallery={len(names)} queries={args.split} device={pipeline.device}", flush=True)

    split_path = data_root / "data_rl_pos_8v" / f"{args.split}.pt"
    d = torch.load(split_path, map_location="cpu", weights_only=False, mmap=True)
    shots = d["shots"]
    labels = d["labels"].long()
    if labels.min() < 0 or labels.max() >= len(names):
        raise ValueError("query labels do not match the gallery order")

    qz, qmap, amap = pipeline.encode_queries(shots, batch=args.encode_batch)
    global_order, rerank_order = pipeline.rerank_queries(
        qz, qmap, amap, index, candidate_topk=args.candidates,
        batch=args.rerank_batch)

    result = {
        "split": args.split,
        "n_queries": int(labels.numel()),
        "n_gallery": len(names),
        "candidates": int(min(args.candidates, len(names))),
        "weights": str(args.weights) if args.weights else "weights/",
        "global": metrics_from_order(global_order, labels),
        "rerank": metrics_from_order(rerank_order, labels),
        "elapsed_s": None,
    }
    domains = d.get("domains")
    if domains is not None:
        domains = domains.long()
        result["by_domain"] = {}
        for value, name in ((0, "mono"), (1, "color")):
            sel = domains == value
            if not bool(sel.any()):
                continue
            result["by_domain"][name] = {
                "global": metrics_from_order(global_order[sel], labels[sel]),
                "rerank": metrics_from_order(rerank_order[sel], labels[sel]),
            }
    result["elapsed_s"] = round(time.time() - t0, 1)

    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
