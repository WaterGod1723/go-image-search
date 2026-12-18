"""Inspect learned view boxes: diversity, area, per-view retrieval."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder, topk_metrics
from train_views import build_gallery, load_split
from view_arch import ViewSetModel, ViewLocalModel

ROOT = Path(__file__).resolve().parent


def box_stats(boxes):
    # boxes [N,K,4]
    cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    area = w * h
    x1, x2 = cx - w / 2, cx + w / 2
    y1, y2 = cy - h / 2, cy + h / 2
    iw = (torch.minimum(x2[:, :, None], x2[:, None, :])
          - torch.maximum(x1[:, :, None], x1[:, None, :])).clamp(min=0)
    ih = (torch.minimum(y2[:, :, None], y2[:, None, :])
          - torch.maximum(y1[:, :, None], y1[:, None, :])).clamp(min=0)
    inter = iw * ih
    union = area[:, :, None] + area[:, None, :] - inter
    iou = inter / union.clamp(min=1e-6)
    k = boxes.shape[1]
    eye = torch.eye(k, dtype=torch.bool)[None]
    iou = iou.masked_fill(eye, float("nan"))
    return {
        "mean_area": area.mean(dim=0).tolist(),
        "area_median": area.median(dim=0).values.tolist(),
        "mean_center": boxes[..., :2].mean(dim=0).tolist(),
        "std_center": boxes[..., :2].std(dim=0).tolist(),
        "mean_pair_iou": float(torch.nanmean(iou).item()),
        "frac_iou_gt_0.5": float(((iou > 0.5).float().nanmean(dim=(1, 2)) > 0).float().mean().item()),
        "mean_pair_iou_per_sample": iou.nanmean(dim=(1, 2)).tolist(),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="learned_mean")
    parser.add_argument("--root", default="runs/view_arch2")
    parser.add_argument("--split", default="val")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = load_encoder(ROOT / "runs/color_mix_ft_balanced/best.pt", device)
    d = load_split(args.split)
    gz, gtok, _ = build_gallery(args.split, encoder, device)
    use_attn = args.variant != "learned_mean"
    use_local = "maxsim" in args.variant
    cls = ViewLocalModel if use_local else ViewSetModel
    partition = "partition" in args.variant
    model = cls(encoder, k=4, use_proposer=True,
                use_attention=use_attn, partition=partition).to(device)
    ckpt = torch.load(ROOT / args.root / args.variant / "best.pt",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    pooled, toks, boxes = [], [], []
    for s in range(0, d["shots"].shape[0], 256):
        x = d["shots"][s:s + 256].float().div(255).to(device)
        p, z, tok, b = model.encode(x)
        pooled.append(p.cpu())
        toks.append(tok.cpu())
        boxes.append(b.cpu())
    pooled = torch.cat(pooled, 0)
    toks = torch.cat(toks, 0)
    boxes = torch.cat(boxes, 0)
    labels = d["labels"]
    variants = d["variants"]
    stats = box_stats(boxes)
    res = {"box_stats": {k: v for k, v in stats.items() if k != "mean_pair_iou_per_sample"},
           "per_view": []}
    orders = (pooled @ gz.T).argsort(dim=1, descending=True)
    res["pooled"] = {
        "all": topk_metrics(orders, labels),
        "clean": topk_metrics(orders[variants == 0], labels[variants == 0]),
        "occluded": topk_metrics(orders[variants == 1], labels[variants == 1]),
        "local": topk_metrics(orders[variants == 2], labels[variants == 2]),
    }
    for k in range(toks.shape[1]):
        z = F.normalize(toks[:, k], dim=-1)
        o = (z @ gz.T).argsort(dim=1, descending=True)
        res["per_view"].append({
            "clean": topk_metrics(o[variants == 0], labels[variants == 0]),
            "occluded": topk_metrics(o[variants == 1], labels[variants == 1]),
            "local": topk_metrics(o[variants == 2], labels[variants == 2]),
        })
    print(json.dumps({
        "box": {k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in res["box_stats"].items()},
        "pooled": {k: round(v["top1"], 3) for k, v in res["pooled"].items()},
        "per_view": [{k: round(v[k]["top1"], 3) for k in ("clean", "occluded", "local")}
                     for v in res["per_view"]],
    }, indent=2))
    out = ROOT / args.root / f"inspect_{args.variant}_{args.split}.json"
    out.write_text(json.dumps(res, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
