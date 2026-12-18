"""Part-dictionary retrieval on frozen part-aware tokens.

Train a spherical k-means codebook on clean train-gallery tokens.  Each icon
is represented by a histogram over codebook entries; IDF is computed from the
train gallery and then frozen for val/test.  Queries are ROI token histograms.
Scores:
  cosine   - TF-IDF cosine between query and icon histograms
  overlap  - IDF-weighted multiset containment (asymmetric)
  binary   - IDF-weighted set containment (presence, not count)

No labels, no test/target data, and no user screenshots are used to fit the
codebook or IDF.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from part_matching_common import (
    FEATURE_DIR, ROOT, fmt_metrics, metrics_from_orders, save_results,
)

CODES = (0, 1, 2)


def spherical_kmeans(tokens, k, sample=40000, iters=12, seed=42, device="cpu"):
    """Cosine k-means on a token sample; returns normalized centroids."""
    g = torch.Generator().manual_seed(seed)
    n = tokens.shape[0]
    idx = torch.randperm(n, generator=g)[:min(sample, n)]
    x = tokens.index_select(0, idx).float().to(device)
    x = torch.nn.functional.normalize(x, dim=-1)
    init = torch.randperm(x.shape[0], generator=g)[:k]
    cents = x[init].clone()
    for it in range(iters):
        sim = x @ cents.T
        assign = sim.argmax(dim=1)
        new = torch.zeros_like(cents)
        new.index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).to(x.dtype)
        # Empty clusters are re-seeded from random sample tokens.
        empty = counts == 0
        if empty.any():
            ri = torch.randint(0, x.shape[0], (int(empty.sum()),), generator=g).to(device)
            new[empty] = x[ri]
            counts[empty] = 1
        cents = torch.nn.functional.normalize(new / counts[:, None], dim=-1)
        if it == 0 or (it + 1) % 4 == 0:
            print(f"  kmeans {it+1}/{iters}", flush=True)
    return cents.cpu()


@torch.no_grad()
def codebook_hist(tokens, cents, device="cpu", chunk=64):
    """tokens [N,T,D] -> histogram [N,K] and presence [N,K]."""
    cents = cents.to(device)
    hist, pres = [], []
    for s in range(0, tokens.shape[0], chunk):
        x = tokens[s:s + chunk].float().to(device)
        a = (x @ cents.T).argmax(dim=-1)                 # N,T
        h = torch.zeros(x.shape[0], cents.shape[0], device=device)
        h.scatter_add_(1, a, torch.ones_like(a, dtype=h.dtype))
        hist.append(h.cpu())
        pres.append((h > 0).cpu())
    return torch.cat(hist, 0), torch.cat(pres, 0)


def eval_orders(orders, d):
    out = metrics_from_orders(orders, d["labels"], d["variants"])
    out["recall50"] = float((orders[:, :50] == d["labels"][:, None]).any(dim=1).float().mean())
    for name, v in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = d["variants"] == v
        if m.any():
            out.setdefault(name + "_recall50", float(
                (orders[m, :50] == d["labels"][m][:, None]).any(dim=1).float().mean()))
    return out


def score_matrix(qh, gh, idf, mode):
    """Return [Q,N] score matrix.  All inputs are CPU float tensors."""
    if mode == "cosine":
        q = qh * idf
        g = gh * idf
        q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-8)
        g = g / g.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return q @ g.T
    # Asymmetric containment: how much of the query's IDF mass is present
    # in the gallery icon.  min counts for overlap; binary for presence.
    q = qh * idf
    if mode == "overlap":
        g = gh * idf
        qden = q.sum(dim=1).clamp_min(1e-8)
        out = []
        for s in range(0, q.shape[0], 64):
            qb = q[s:s + 64, None, :]
            gb = g[None, :, :]
            out.append(torch.minimum(qb, gb).sum(dim=-1) / qden[s:s + 64, None])
        return torch.cat(out, 0)
    if mode == "binary":
        q = (qh > 0).float() * idf
        g = (gh > 0).float() * idf
        qden = q.sum(dim=1).clamp_min(1e-8)
        out = []
        for s in range(0, q.shape[0], 64):
            qb = q[s:s + 64, None, :]
            gb = g[None, :, :]
            out.append((qb * gb).sum(dim=-1) / qden[s:s + 64, None])
        return torch.cat(out, 0)
    raise ValueError(mode)


def make_rrf(global_sim, dict_sim, w=1.0, k=60):
    """Reciprocal-rank fusion; returns descending index order."""
    gr = global_sim.argsort(dim=1, descending=True).argsort(dim=1).float()
    dr = dict_sim.argsort(dim=1, descending=True).argsort(dim=1).float()
    score = 1.0 / (k + gr + 1.0) + w / (k + dr + 1.0)
    return score.argsort(dim=1, descending=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--sample", type=int, default=40000)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-tokens", choices=["gallery", "both"],
                        default="gallery",
                        help="both adds training ROI query tokens to k-means")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    train = torch.load(FEATURE_DIR / "train.pt", map_location="cpu", weights_only=False)
    d = torch.load(FEATURE_DIR / f"{args.split}.pt", map_location="cpu", weights_only=False)
    fit_tokens = train["gtok"].reshape(-1, train["gtok"].shape[-1])
    if args.fit_tokens == "both":
        train_q = torch.load(FEATURE_DIR / "train_q.pt",
                             map_location="cpu", weights_only=False)
        # Balance the two token distributions instead of letting the larger
        # query split dominate the codebook.
        g = fit_tokens
        q = train_q["qtok"].reshape(-1, train_q["qtok"].shape[-1])
        fit_tokens = torch.cat([g[:args.sample // 2], q[:args.sample // 2]], 0)
    cents = spherical_kmeans(fit_tokens,
                             args.k, args.sample, args.iters, args.seed, str(device))
    print(f"codebook k={args.k} {time.time()-t0:.1f}s", flush=True)
    gh, gp = codebook_hist(train["gtok"], cents, device="cpu")
    df = (gh > 0).float().sum(0)
    idf = torch.log(torch.tensor(gh.shape[0] + 1.0) / (df + 1.0)) + 1.0
    print("idf min/max/mean", float(idf.min()), float(idf.max()), float(idf.mean()), flush=True)

    tg_hist, tg_pres = codebook_hist(d["gtok"], cents, device="cpu")
    q_hist, q_pres = codebook_hist(d["qtok"], cents, device="cpu")

    gsim = (d["qz"] @ d["gz"].T)
    results = {
        "split": args.split, "k": args.k, "sample": args.sample,
        "iters": args.iters, "seed": args.seed,
        "fit_tokens": args.fit_tokens,
        "codebook_fit": ("train gallery + train ROI tokens"
                         if args.fit_tokens == "both" else "train gallery tokens only"),
        "idf_fit": "train gallery tokens only",
        "methods": {},
    }
    methods = {
        "global": gsim,
        "dict_cosine": score_matrix(q_hist, tg_hist, idf, "cosine"),
        "dict_overlap": score_matrix(q_hist, tg_hist, idf, "overlap"),
        "dict_binary": score_matrix(q_pres, tg_pres, idf, "binary"),
    }
    for name, sim in methods.items():
        orders = sim.argsort(dim=1, descending=True)
        results["methods"][name] = eval_orders(orders, d)
        print(name, fmt_metrics(results["methods"][name]),
              "recall50", results["methods"][name]["recall50"], flush=True)

        # RRF with the global ranking; chosen weight is inspected on val.
        for w in (0.5, 1.0, 2.0):
            ro = make_rrf(gsim, sim, w=w)
            nm = f"rrf_global_{name}_w{w:g}"
            results["methods"][nm] = eval_orders(ro, d)
            print(nm, fmt_metrics(results["methods"][nm]),
                  "recall50", results["methods"][nm]["recall50"], flush=True)

    # Save the prototypes for inspection / later candidate-union runs.
    tag = f"k{args.k}_{args.fit_tokens}"
    (ROOT / "runs/part_aware" / "part_dictionary").mkdir(parents=True, exist_ok=True)
    out = args.out or f"part_dictionary/{args.split}_{tag}"
    results["elapsed_s"] = time.time() - t0
    path = save_results(out + ".json", results)
    torch.save({"cents": cents, "idf": idf, "k": args.k,
                "fit_tokens": args.fit_tokens},
               ROOT / "runs/part_aware" / "part_dictionary" / f"{tag}.pt")
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
