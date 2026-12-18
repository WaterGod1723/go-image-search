"""Multi-scale RegionFront ROI hypotheses for the frozen part-aware encoder.

RegionFront returns one ROI box.  A local query can be damaged by a too-tight
or too-loose crop, so we additionally try scaled boxes (0.8x, 1.0x, 1.2x),
encode all crops, and take the best query-to-candidate evidence across scales.

This is inference only; no labels or test data are used to fit anything.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_region_front
from part_matching_common import (
    FEATURE_DIR, ROOT, fmt_metrics, metrics_from_orders, save_results,
)
from part_aware import PartAwareIconNet
from query_pipeline import build_query_batch
from train_views import load_split


def full_orders(global_order, top, sorted_idx):
    qn = top.shape[0]
    first = top.gather(1, sorted_idx)
    used = torch.zeros_like(global_order, dtype=torch.bool)
    used.scatter_(1, top, True)
    tail = global_order[~used].view(qn, -1)
    return torch.cat([first, tail], 1)


def eval_orders(orders, d):
    out = metrics_from_orders(orders, d["labels"], d["variants"])
    out["recall50"] = float(
        (orders[:, :50] == d["labels"][:, None]).any(dim=1).float().mean())
    return out


@torch.no_grad()
def main(split, scales):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PartAwareIconNet(token_dim=128).to(device)
    st = torch.load(ROOT / "runs/part_aware/unfrozen/best.pt",
                    map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    model.eval()
    front = load_region_front(ROOT / "runs/region_front/best.pt", device)
    raw = load_split(split)
    roi = torch.load(ROOT / "runs/part_aware/roi" / f"{split}.pt",
                     map_location="cpu", weights_only=False)
    feat = torch.load(FEATURE_DIR / f"{split}.pt", map_location="cpu",
                      weights_only=False)
    gz, gtok = feat["gz"], feat["gtok"]
    # Recompute the front's bg/invert for all queries (boxes come from cache,
    # but the cache does not store these two fields).
    qz_all, qt_all = [], []
    for s in range(0, raw["shots"].shape[0], 128):
        x = raw["shots"][s:s + 128].float().div(255).to(device)
        small = F.interpolate(x, size=(64, 64), mode="bilinear",
                              align_corners=False)
        out = front.predict_best(small)
        bg = out["bg"].cpu()
        inv = torch.sigmoid(out["invert_logit"]).cpu()
        # use the cached box to keep the exact reference scale 1.0
        box = roi["boxes"][s:s + 128]
        for scale in scales:
            xs = raw["shots"][s:s + 128].float().div(255).to(device)
            b = box.to(device).clone()
            b[:, 2] = (b[:, 2] * scale).clamp(0.05, 1.0)
            b[:, 3] = (b[:, 3] * scale).clamp(0.05, 1.0)
            q = build_query_batch(xs, b, bg=bg.to(device),
                                  invert=(inv.to(device) > 0.5), use_bg=True)
            z, t = model.encode(q)
            qz_all.append(z.cpu())
            qt_all.append(t.cpu())
    qz_s = [torch.cat(qz_all[i::len(scales)], 0) for i in range(len(scales))]
    qt_s = [torch.cat(qt_all[i::len(scales)], 0) for i in range(len(scales))]
    for i, scale in enumerate(scales):
        gs = qz_s[i] @ gz.T
        go = gs.argsort(dim=1, descending=True)
        top = go[:, :50]
        cand = gtok[top]
        ts = torch.einsum("qtd,qkgd->qktg", qt_s[i], cand).amax(-1).mean(-1)
        ho = full_orders(go, top, ts.argsort(dim=1, descending=True))
        print(f"scale {scale}: global {fmt_metrics(eval_orders(go, feat))}",
              flush=True)
        print(f"scale {scale}: hybrid {fmt_metrics(eval_orders(ho, feat))}",
              flush=True)

    # Max evidence over query scales at the gallery-score level.
    gscore = torch.stack([z @ gz.T for z in qz_s], 0).amax(0)
    go = gscore.argsort(dim=1, descending=True)
    top = go[:, :50]
    cand = gtok[top]
    tscore = []
    for i in range(len(scales)):
        s = torch.einsum("qtd,qkgd->qktg", qt_s[i], cand).amax(-1).mean(-1)
        tscore.append(s)
    tscore = torch.stack(tscore, 0).amax(0)
    ho = full_orders(go, top, tscore.argsort(dim=1, descending=True))
    res = {"global": eval_orders(go, feat),
           "hybrid": eval_orders(ho, feat),
           "scales": list(scales)}
    print("fused global", fmt_metrics(res["global"]), flush=True)
    print("fused hybrid", fmt_metrics(res["hybrid"]), flush=True)
    (ROOT / 'runs/part_aware/multi_roi').mkdir(parents=True, exist_ok=True)
    path = save_results(f"multi_roi/{split}.json",
                        {"args": {"scales": list(scales)}, "metrics": res})
    print("saved", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--scales", default="0.8,1.0,1.2")
    args = parser.parse_args()
    main(args.split, tuple(float(x) for x in args.scales.split(",") if x))
