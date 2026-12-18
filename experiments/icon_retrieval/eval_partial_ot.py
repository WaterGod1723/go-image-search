"""Partial token matching rerankers on frozen part-aware features.

Candidate set is the global top-50 (same as the reported hybrid baseline).
Methods:
  maxsim          - original fixed token MaxSim reranker
  dustbin_maxsim  - only tokens with best similarity above tau contribute
  partial_ot      - Sinkhorn partial OT with a dustbin (balanced augmented OT:
                    up to rho of query/gallery mass may be discarded)

Dustbin cost is a tunable baseline; it is selected on validation only.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from part_matching_common import (
    FEATURE_DIR, fmt_metrics, metrics_from_orders, save_results,
)


def maxsim_from_sim(sim):
    """sim [B,K,Q,G] -> [B,K]."""
    return sim.amax(dim=-1).mean(dim=-1)


def dustbin_maxsim_from_sim(sim, tau):
    """Per-query-token best match, ignoring weak matches below tau."""
    best = sim.amax(dim=-1)
    return (best - tau).clamp_min(0.0).mean(dim=-1)


def partial_ot_cost(sim, eps=0.1, rho=0.25, dust=1.0, iters=12):
    """Sinkhorn partial OT cost with dustbin.

    sim [B,K,Q,G].  A dustbin row/column absorbs up to rho of the mass on
    each side.  Lower cost is better.
    """
    b, k, q, g = sim.shape
    nq, ng = q + 1, g + 1
    cost = torch.full((b, k, nq, ng), float(dust),
                      device=sim.device, dtype=sim.dtype)
    cost[:, :, :q, :g] = (1.0 - sim).clamp_min(0.0)
    cost[:, :, q, g] = 0.0
    kernel = torch.exp(-cost / eps)
    a = torch.full((nq,), 1.0 / q, device=sim.device, dtype=sim.dtype)
    a[-1] = rho
    bb = torch.full((ng,), 1.0 / g, device=sim.device, dtype=sim.dtype)
    bb[-1] = rho
    u = torch.ones((b, k, nq, 1), device=sim.device, dtype=sim.dtype)
    v = torch.ones((b, k, ng), device=sim.device, dtype=sim.dtype)
    for _ in range(iters):
        u = a[None, None, :, None] / (
            torch.matmul(kernel, v.unsqueeze(-1)) + 1e-12)
        v = bb[None, None, :] / (
            torch.matmul(kernel.transpose(-1, -2), u).squeeze(-1) + 1e-12)
    p = u * kernel * v[:, :, None, :]
    return (p * cost).sum(dim=(-1, -2))


def full_orders(global_order, top, sorted_idx):
    """Put ranked top-K first, then the remaining global-order candidates."""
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
def rerank(split, method, tau=0.5, eps=0.1, rho=0.25, dust=1.0,
           iters=12, batch=24, subset=0):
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
    orders = []
    t0 = time.time()
    for s in range(0, qz.shape[0], batch):
        q = qtok[s:s + batch].to(device)
        cand = gtok[top[s:s + batch]].to(device)       # B,K,T,D
        sim = torch.einsum("bqd,bkgd->bkqg", q, cand)
        if method == "maxsim":
            score = maxsim_from_sim(sim)
        elif method == "dustbin":
            score = dustbin_maxsim_from_sim(sim, tau)
        elif method == "ot":
            score = -partial_ot_cost(sim, eps, rho, dust, iters)
        else:
            raise ValueError(method)
        local = score.argsort(dim=1, descending=True)
        orders.append(full_orders(global_order[s:s + batch], top[s:s + batch],
                                  local.cpu()))
        if s == 0:
            print(f"batch {s} done", flush=True)
    orders = torch.cat(orders, 0)
    res = eval_orders(orders, dd)
    print(method, fmt_metrics(res), "recall50", res["recall50"],
          f"{time.time()-t0:.1f}s", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--method", choices=["maxsim", "dustbin", "ot"],
                        default="maxsim")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--rho", type=float, default=0.25)
    parser.add_argument("--dust", type=float, default=1.0)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--subset", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    t0 = time.time()
    res = rerank(args.split, args.method, args.tau, args.eps, args.rho,
                 args.dust, args.iters, args.batch, args.subset)
    name = f"partial_ot/{args.split}_{args.method}"
    if args.tag:
        name += "_" + args.tag
    (Path(__file__).resolve().parent / "runs/part_aware/partial_ot").mkdir(
        parents=True, exist_ok=True)
    out = {"args": vars(args), "elapsed_s": time.time() - t0, "metrics": res}
    path = save_results(name + ".json", out)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
