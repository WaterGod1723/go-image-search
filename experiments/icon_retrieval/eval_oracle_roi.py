"""Diagnostic: how much can the trained dense reranker gain with oracle ROI?

Replaces the attention-heatmap bbox with the ground-truth icon mask bbox for
val/test queries, re-encodes only the query maps, and evaluates the existing
best reranker checkpoint without retraining.  Also reports IoU between the
heatmap bbox and the oracle bbox.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

from arch_common import load_encoder
from screen_attn import SpatialAttentionHead
from screen_rerank_heatmap import DenseHeatmapPairScorer, aligned_roi, heatmap_boxes
from train_screen_rerank_heatmap import evaluate, metrics_from_order

ROOT = Path(__file__).resolve().parent


def masks_to_boxes(masks, margin=0.25, threshold=0.05):
    """masks [N,1,128,128] -> [N,4] bbox in 16x16 feature cells."""
    m = masks[:, 0] > threshold
    n, h, w = m.shape
    xs = torch.arange(w).view(1, 1, w).float()
    ys = torch.arange(h).view(1, h, 1).float()
    x0 = torch.where(m, xs, torch.full_like(xs, float(w))).amin(dim=(1, 2))
    x1 = torch.where(m, xs + 1, torch.zeros_like(xs)).amax(dim=(1, 2))
    y0 = torch.where(m, ys, torch.full_like(ys, float(h))).amin(dim=(1, 2))
    y1 = torch.where(m, ys + 1, torch.zeros_like(ys)).amax(dim=(1, 2))
    empty = x1 <= x0
    x0 = torch.where(empty, torch.zeros_like(x0), x0)
    y0 = torch.where(empty, torch.zeros_like(y0), y0)
    x1 = torch.where(empty, torch.full_like(x1, float(w)), x1)
    y1 = torch.where(empty, torch.full_like(y1, float(h)), y1)
    sx, sy = 16.0 / w, 16.0 / h
    x0 = (x0 * sx - margin).clamp(min=0.0, max=16.0)
    y0 = (y0 * sy - margin).clamp(min=0.0, max=16.0)
    x1 = (x1 * sx + margin).clamp(min=0.0, max=16.0)
    y1 = (y1 * sy + margin).clamp(min=0.0, max=16.0)
    x1 = torch.maximum(x1, (x0 + 1.0).clamp(max=16.0))
    y1 = torch.maximum(y1, (y0 + 1.0).clamp(max=16.0))
    return torch.stack([x0, y0, x1, y1], dim=1)


def box_iou(a, b):
    ix0 = torch.maximum(a[:, 0], b[:, 0])
    iy0 = torch.maximum(a[:, 1], b[:, 1])
    ix1 = torch.minimum(a[:, 2], b[:, 2])
    iy1 = torch.minimum(a[:, 3], b[:, 3])
    inter = (ix1 - ix0).clamp_min(0) * (iy1 - iy0).clamp_min(0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa + bb - inter).clamp_min(1e-6)


@torch.no_grad()
def encode_oracle_queries(enc, head, shots, masks, device, batch=128,
                          margin=0.25, mask_amap=False):
    enc.eval(); head.eval()
    maps, amaps = [], []
    for s in range(0, len(shots), batch):
        x = shots[s:s + batch].float().div(255.0).to(device)
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        z, attn = head(f)
        boxes = masks_to_boxes(masks[s:s + batch], margin=margin)
        fc = f.detach().float().cpu()
        if mask_amap:
            # use the ground-truth mask itself, aligned to 8x8, as the condition map
            m = masks[s:s + batch, 0].float()
            m16 = F.adaptive_max_pool2d(m[:, None], (16, 16))[:, 0]
            am = aligned_roi(m16.unsqueeze(1), boxes, out=8)
        else:
            am = aligned_roi(attn.detach().float().cpu().view(-1, 1, 16, 16),
                             boxes, out=8)
        am = am / am.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        maps.append(aligned_roi(fc, boxes, out=8).half())
        amaps.append(am.half())
    return torch.cat(maps, 0), torch.cat(amaps, 0)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-ckpt", default="runs/screen_attn_finetune_pos_8v/encoder_best.pt")
    p.add_argument("--attn-ckpt", default="runs/screen_attn_finetune_pos_8v/head_best.pt")
    p.add_argument("--rerank-ckpt", default="runs/screen_rerank_heatmap/best.pt")
    p.add_argument("--cache-dir", default="runs/screen_rerank_heatmap/cache")
    p.add_argument("--out", default="runs/screen_rerank_heatmap/oracle_roi.json")
    p.add_argument("--margin", type=float, default=0.25)
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"]); head.eval()
    model = DenseHeatmapPairScorer().to(device)
    ck = torch.load(ROOT / args.rerank_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()

    out = {"args": vars(args), "splits": {}}
    for split in ("val", "test"):
        cache = torch.load(ROOT / args.cache_dir / f"{split}.pt", map_location="cpu", weights_only=False)
        data = torch.load(ROOT / "data_rl_pos_8v" / f"{split}.pt", map_location="cpu", weights_only=False)
        boxes_oracle = masks_to_boxes(data["masks"], margin=args.margin)
        # attention bbox for IoU: reuse encoder/head
        with torch.no_grad():
            attn_boxes = []
            for s in range(0, len(data["shots"]), 256):
                x = data["shots"][s:s+256].float().div(255.0).to(device)
                f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
                z, attn = head(f)
                attn_boxes.append(heatmap_boxes(attn, grid=16, mass=0.9, margin=args.margin))
            attn_boxes = torch.cat(attn_boxes, 0).cpu()
        iou = box_iou(attn_boxes, boxes_oracle)
        qmap_o, amap_o = encode_oracle_queries(enc, head, data["shots"], data["masks"], device,
                                               margin=args.margin, mask_amap=False)
        qmap_m, amap_m = encode_oracle_queries(enc, head, data["shots"], data["masks"], device,
                                               margin=args.margin, mask_amap=True)
        res = {"iou_mean": float(iou.mean()), "iou_median": float(iou.median())}
        for name, qm, am in (("oracle_box_attn_map", qmap_o, amap_o),
                             ("oracle_box_mask_map", qmap_m, amap_m)):
            c = dict(cache)
            c["qmap"], c["amap"] = qm, am
            m = evaluate(model, c, device)
            res[name] = m
            print(split, name, "rerank", m["rerank"], flush=True)
        out["splits"][split] = res
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
