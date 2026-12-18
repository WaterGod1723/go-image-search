"""Spatial token template matching for partial queries.

The part-aware token map is 8x8.  A local query crop should correspond to a
sub-window of the full icon's 8x8 map at some scale.  For candidate windows of
size s x s (s in 3..6) we pool the query grid to s x s and slide it over the
candidate grid; the best normalized cosine over all positions/scales is the
score.  This is a non-learned geometric verifier, trained on nothing.

Candidate set is global top-50.  No test labels are used for tuning.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from part_matching_common import (
    FEATURE_DIR, fmt_metrics, metrics_from_orders, save_results,
)


def full_orders(global_order, top, sorted_idx):
    qn = top.shape[0]
    first = top.gather(1, sorted_idx)
    used = torch.zeros_like(global_order, dtype=torch.bool)
    used.scatter_(1, top, True)
    tail = global_order[~used].view(qn, -1)
    return torch.cat([first, tail], 1)


def norms(x):
    return F.normalize(x, dim=-1, eps=1e-8)


@torch.no_grad()
def window_scores(qtok, gtok, scales=(3, 4, 5, 6)):
    """qtok [B,8,8,D], gtok [B,K,8,8,D] -> [B,K] best-window score."""
    b, k, h, w, d = gtok.shape
    q = qtok.permute(0, 3, 1, 2)                      # B,D,8,8
    g = gtok.permute(0, 1, 4, 2, 3).reshape(b * k, d, h, w)
    best = torch.full((b, k), -2.0, device=gtok.device, dtype=gtok.dtype)
    for s in scales:
        if s > h or s > w:
            continue
        qs = F.interpolate(q, size=(s, s), mode="bilinear",
                           align_corners=False).permute(0, 2, 3, 1)
        qs = norms(qs).reshape(b, s * s, d)
        # [B*K, D*s*s, P] -> [B,K,P,s*s,D]
        win = F.unfold(g, kernel_size=s, stride=1)
        p = win.shape[-1]
        win = win.reshape(b, k, d, s, s, p).permute(0, 1, 5, 3, 4, 2)
        win = norms(win).reshape(b, k, p, s * s, d)
        sim = torch.einsum("bnd,bkpnd->bkp", qs, win) / float(s * s)
        best = torch.maximum(best, sim.amax(dim=-1))
    return best


def eval_orders(orders, d):
    out = metrics_from_orders(orders, d["labels"], d["variants"])
    out["recall50"] = float(
        (orders[:, :50] == d["labels"][:, None]).any(dim=1).float().mean())
    return out


@torch.no_grad()
def rerank(split, scales, mode="window", batch=8, subset=0):
    d = torch.load(FEATURE_DIR / f"{split}.pt", map_location="cpu",
                   weights_only=False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    qz, qtok = d["qz"], d["qtok"]
    gz, gtok = d["gz"], d["gtok"]
    if subset:
        qz, qtok = qz[:subset], qtok[:subset]
        labels, variants = d["labels"][:subset], d["variants"][:subset]
    else:
        labels, variants = d["labels"], d["variants"]
    dd = {"labels": labels, "variants": variants}
    global_order = (qz @ gz.T).argsort(dim=1, descending=True)
    top = global_order[:, :min(50, gz.shape[0])]
    orders, t0 = [], time.time()
    for s in range(0, qz.shape[0], batch):
        q = qtok[s:s + batch].to(device).reshape(-1, 8, 8, 128)
        cand = gtok[top[s:s + batch]].to(device).reshape(-1, 50, 8, 8, 128)
        if mode == "window":
            score = window_scores(q, cand, scales)
        elif mode == "maxsim":
            sim = torch.einsum("bqd,bkgd->bkqg", q.reshape(q.shape[0], 64, 128),
                               cand.reshape(cand.shape[0], 50, 64, 128))
            score = sim.amax(dim=-1).mean(dim=-1)
        else:
            raise ValueError(mode)
        local = score.argsort(dim=1, descending=True)
        orders.append(full_orders(global_order[s:s + batch], top[s:s + batch],
                                  local.cpu()))
        if s == 0:
            print("batch 0 done", flush=True)
    orders = torch.cat(orders, 0)
    res = eval_orders(orders, dd)
    print(mode, "scales", scales, fmt_metrics(res),
          "recall50", res["recall50"], f"{time.time()-t0:.1f}s", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--scales", default="3,4,5,6")
    parser.add_argument("--mode", choices=["window", "maxsim"], default="window")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--subset", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    scales = tuple(int(x) for x in args.scales.split(",") if x)
    t0 = time.time()
    res = rerank(args.split, scales, args.mode, args.batch, args.subset)
    name = f"part_geometry/{args.split}_{args.mode}"
    if args.tag:
        name += "_" + args.tag
    (Path(__file__).resolve().parent / "runs/part_aware/part_geometry").mkdir(
        parents=True, exist_ok=True)
    out = {"args": vars(args), "elapsed_s": time.time() - t0, "metrics": res}
    print("saved", save_results(name + ".json", out), flush=True)


if __name__ == "__main__":
    main()
