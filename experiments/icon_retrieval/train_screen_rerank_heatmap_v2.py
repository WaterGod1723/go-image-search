"""Train/evaluate improved dense heatmap pair rerankers (v2).

Uses the same cache format as train_screen_rerank_heatmap.py.  New options:
attention-weighted pooling, product channel, soft query gating, larger hidden
width and top-K > 10 (top lists are extended from cached global embeddings).
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from screen_rerank_heatmap import aligned_roi, foreground_boxes, heatmap_boxes
from screen_rerank_heatmap_v2 import DenseHeatmapPairScorerV2
from train_screen_rerank_heatmap import (
    candidate_batch, encode_gallery, encode_queries, evaluate, metrics_from_order,
    random_shift,
)

ROOT = Path(__file__).resolve().parent


def extend_top(cache, topk):
    """Make sure cache['top'] has K columns using cached global embeddings."""
    if cache["top"].shape[1] >= topk:
        return cache
    sims = cache["qz"] @ cache["gz"].T
    vals, idx = sims.topk(topk, dim=1)
    cache["top"] = idx.to(torch.int32)
    cache["gsim"] = vals.float()
    return cache


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="runs/screen_rerank_heatmap_v2")
    p.add_argument("--cache-dir", default="runs/screen_rerank_heatmap/cache")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--shift", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--product", action="store_true")
    p.add_argument("--pool", choices=["mean", "attn"], default="mean")
    p.add_argument("--soft-weight", action="store_true")
    p.add_argument("--feature-dropout", type=float, default=0.0)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    caches = {}
    for split in ("train", "val", "test"):
        path = ROOT / args.cache_dir / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(f"missing cache {path}; run baseline cache build first")
        c = torch.load(path, map_location="cpu", weights_only=False)
        c = extend_top(c, args.topk)
        caches[split] = c
    tr, va, te = caches["train"], caches["val"], caches["test"]
    if args.limit_train:
        n = min(args.limit_train, tr["labels"].shape[0])
        for k in ("qmap", "amap", "qz", "labels", "top", "gsim"):
            tr[k] = tr[k][:n]
    print(f"device={device} topk={args.topk} hidden={args.hidden} "
          f"product={args.product} pool={args.pool} soft={args.soft_weight} "
          f"train={tr['labels'].shape[0]} val={va['labels'].shape[0]} "
          f"test={te['labels'].shape[0]}", flush=True)

    model = DenseHeatmapPairScorerV2(
        hidden=args.hidden, dropout=args.dropout, product=args.product,
        pool=args.pool, soft_weight=args.soft_weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = tr["labels"].shape[0]
    steps = (n + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best, best_epoch, best_val, best_state = -1.0, -1, None, None
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen)
        tot, cnt, t0 = 0.0, 0, time.time()
        for s in range(0, n, args.batch):
            idx = order[s:s + args.batch]
            top, gs, lab, target = candidate_batch(tr, idx, train=True)
            qmap = tr["qmap"][idx].float().to(device)
            amap = tr["amap"][idx].float().to(device)
            qmap, amap = random_shift(qmap, amap, args.shift)
            if args.noise > 0:
                qmap = qmap + torch.randn_like(qmap) * args.noise
            if args.feature_dropout > 0 and model.training:
                keep = (torch.rand(qmap.shape[0], qmap.shape[1], 1, 1,
                                   device=device) > args.feature_dropout).float()
                qmap = qmap * keep / (1.0 - args.feature_dropout)
            gmap = tr["gmap"][top].float().to(device)
            scores = model(qmap, gmap, amap, gs.to(device))
            loss = F.cross_entropy(scores, target.to(device),
                                   label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss.detach().cpu()) * len(idx)
            cnt += len(idx)
        vm = evaluate(model, va, device)
        msg = (f"ep {ep:2d}/{args.epochs} loss={tot / max(cnt, 1):.4f} "
               f"val global={vm['global']['top1']:.3f}/{vm['global']['top5']:.3f} "
               f"rerank={vm['rerank']['top1']:.3f}/{vm['rerank']['top5']:.3f} "
               f"top10={vm['rerank']['top10']:.3f} "
               f"alpha={float(model.alpha.detach().cpu()):.3f} "
               f"time={time.time() - t0:.1f}s")
        score = vm["rerank"]["top1"] + 0.2 * vm["rerank"]["top5"]
        if score > best:
            best, best_epoch, best_val = score, ep, vm
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            msg += " *"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": tot / max(cnt, 1), "val": vm})
        if device.type == "mps":
            torch.mps.empty_cache()

    model.load_state_dict(best_state)
    test_m = evaluate(model, te, device)
    torch.save({"model": best_state, "val": best_val, "args": vars(args),
                "best_epoch": best_epoch}, out_dir / "best.pt")
    out = {"args": vars(args), "best_epoch": best_epoch, "val": best_val,
           "test": test_m, "history": history}
    (out_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"best epoch={best_epoch}", flush=True)
    print("val ", best_val, flush=True)
    print("test", test_m, flush=True)
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
