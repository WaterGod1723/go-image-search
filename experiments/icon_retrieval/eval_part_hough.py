"""Hough-style geometric consistency for local token matches.

For every query token we take its best gallery-token match and its grid
coordinate.  Under a similarity transform x_g = s*x_q + t, matches from the
same candidate icon should vote into the same (s, tx, ty) bin.  The best bin's
normalized vote mass is a non-learned geometry score.  Candidate set is global
top-50, same as the other rerankers.

No labels/test data are used; scale range is fixed from the synthetic local
crop design (45-65% of the icon bbox).
"""

import argparse
import time
from pathlib import Path

import torch

from part_matching_common import (
    FEATURE_DIR, fmt_metrics, metrics_from_orders, save_results,
)


SCALES = (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
BIN = 1.0
TMIN, TMAX = -5, 8
NB = int((TMAX - TMIN) / BIN)


def full_orders(global_order, top, sorted_idx):
    qn = top.shape[0]
    first = top.gather(1, sorted_idx)
    used = torch.zeros_like(global_order, dtype=torch.bool)
    used.scatter_(1, top, True)
    tail = global_order[~used].view(qn, -1)
    return torch.cat([first, tail], 1)


def norm(x):
    return torch.nn.functional.normalize(x, dim=-1, eps=1e-8)


@torch.no_grad()
def hough_score(qtok, gtok, scales=SCALES, tau=0.4):
    """qtok [B,8,8,D], gtok [B,K,8,8,D] -> [B,K]."""
    b, k, h, w, d = gtok.shape
    q = norm(qtok.reshape(b, 64, d))
    g = norm(gtok.reshape(b, k, 64, d))
    sim = torch.einsum("bqd,bkgd->bkqg", q, g)      # B,K,64,64
    vals, idx = torch.max(sim, dim=-1)              # B,K,64
    qy = torch.arange(64, device=qtok.device) // 8
    qx = torch.arange(64, device=qtok.device) % 8
    gy = idx // 8
    gx = idx % 8
    weights = (vals - tau).clamp_min(0.0)
    total = weights.sum(dim=-1).clamp_min(1e-8)     # B,K
    best = torch.zeros_like(total)
    for s in scales:
        tx = (gx - s * qx[None, None, :]).round() + (-TMIN)
        ty = (gy - s * qy[None, None, :]).round() + (-TMIN)
        ok = (tx >= 0) & (tx < NB) & (ty >= 0) & (ty < NB)
        binidx = (ty.clamp(0, NB - 1) * NB +
                  tx.clamp(0, NB - 1)).long()
        # Flatten candidate ids so bincount returns per-candidate histograms.
        cand = torch.arange(b * k, device=qtok.device).reshape(b, k, 1)
        flat = (cand * (NB * NB) + binidx)
        flat = flat[ok]
        w = weights[ok]
        hist = torch.bincount(flat.reshape(-1), weights=w.reshape(-1),
                              minlength=b * k * NB * NB).reshape(b, k, -1)
        best = torch.maximum(best, hist.amax(dim=-1))
    return best / total


def eval_orders(orders, d):
    out = metrics_from_orders(orders, d["labels"], d["variants"])
    out["recall50"] = float(
        (orders[:, :50] == d["labels"][:, None]).any(dim=1).float().mean())
    return out


@torch.no_grad()
def rerank(split, mode="hough", tau=0.4, batch=8, subset=0):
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
        if mode == "hough":
            score = hough_score(q, cand, tau=tau)
        elif mode == "maxsim":
            qf = q.reshape(q.shape[0], 64, 128)
            gf = cand.reshape(cand.shape[0], 50, 64, 128)
            score = torch.einsum("bqd,bkgd->bkqg", qf, gf).amax(
                dim=-1).mean(dim=-1)
        elif mode == "hough_maxsim":
            qf = q.reshape(q.shape[0], 64, 128)
            gf = cand.reshape(cand.shape[0], 50, 64, 128)
            ms = torch.einsum("bqd,bkgd->bkqg", qf, gf).amax(
                dim=-1).mean(dim=-1)
            hs = hough_score(q, cand, tau=tau) * 0.1
            score = ms + hs
        else:
            raise ValueError(mode)
        local = score.argsort(dim=1, descending=True)
        orders.append(full_orders(global_order[s:s + batch], top[s:s + batch],
                                  local.cpu()))
        if s == 0:
            print("batch 0 done", flush=True)
    orders = torch.cat(orders, 0)
    res = eval_orders(orders, dd)
    print(mode, "tau", tau, fmt_metrics(res), "recall50", res["recall50"],
          f"{time.time()-t0:.1f}s", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--mode", choices=["hough", "maxsim", "hough_maxsim"],
                        default="hough")
    parser.add_argument("--tau", type=float, default=0.4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--subset", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    t0 = time.time()
    res = rerank(args.split, args.mode, args.tau, args.batch, args.subset)
    name = f"part_hough/{args.split}_{args.mode}"
    if args.tag:
        name += "_" + args.tag
    (Path(__file__).resolve().parent / "runs/part_aware/part_hough").mkdir(
        parents=True, exist_ok=True)
    out = {"args": vars(args), "elapsed_s": time.time() - t0, "metrics": res}
    print("saved", save_results(name + ".json", out), flush=True)


if __name__ == "__main__":
    main()
