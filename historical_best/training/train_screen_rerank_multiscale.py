"""Train/evaluate a multi-scale, higher-resolution dense pair reranker.

Caches query and gallery maps by fusing stage-3 (128ch) and stage-2 (64ch)
features, both ROI-aligned to a canonical grid (default 16x16).  Stage-1
global embeddings and top-K candidates are built with the existing attention
pipeline.  The model projects the 192-channel fused maps to 64 channels before
dense pairwise comparison, keeping MPS memory and compute reasonable.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from screen_attn import SpatialAttentionHead
from screen_rerank_heatmap import aligned_roi, foreground_boxes, heatmap_boxes
from screen_rerank_multiscale import DenseHeatmapPairScorerMultiScale
from train_screen_rerank_heatmap import (
    candidate_batch, evaluate, random_shift,
)
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_queries_ms(enc, head, shots, device, grid=16, batch=128,
                      mass=0.9, margin=0.25):
    """Return [N,192,grid,grid], attention map, and global embedding."""
    n = shots.shape[0]
    maps = torch.empty(n, 192, grid, grid, dtype=torch.float16)
    amaps = torch.empty(n, 1, grid, grid, dtype=torch.float16)
    zs = torch.empty(n, 128, dtype=torch.float32)
    enc.eval()
    head.eval()
    for s in range(0, n, batch):
        e = min(n, s + batch)
        x = shots[s:e].float().div(255.0).to(device)
        f2 = enc.stage2(enc.stage1(enc.stem(x)))
        f3 = enc.stage3(f2)
        z, attn = head(f3)
        boxes = heatmap_boxes(attn, grid=16, mass=mass, margin=margin).cpu()
        f2c = f2.detach().float().cpu()
        f3c = f3.detach().float().cpu()
        ac = attn.detach().float().cpu()
        # stage-2 is 2x the stage-3 grid for both 128px shots and 64px icons
        m3 = aligned_roi(f3c, boxes, out=grid)
        m2 = aligned_roi(f2c, boxes * 2.0, out=grid)
        maps[s:e] = torch.cat([m3, m2], dim=1).half()
        am = aligned_roi(ac.view(-1, 1, 16, 16), boxes, out=grid)
        am = am / am.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        amaps[s:e] = am.half()
        zs[s:e] = z.float().cpu()
    return maps, amaps, zs


@torch.no_grad()
def encode_gallery_ms(enc, images, device, grid=16, batch=128, margin=0.25):
    """Return [N,192,grid,grid] canonical gallery maps and global embeddings."""
    n = images.shape[0]
    maps = torch.empty(n, 192, grid, grid, dtype=torch.float16)
    zs = torch.empty(n, 128, dtype=torch.float32)
    enc.eval()
    for s in range(0, n, batch):
        e = min(n, s + batch)
        xb = images[s:e]
        boxes = foreground_boxes(xb, side=8, margin=margin)
        x = xb.to(device)
        f2 = enc.stage2(enc.stage1(enc.stem(x)))
        f3 = enc.stage3(f2)
        f2c = f2.detach().float().cpu()
        f3c = f3.detach().float().cpu()
        m3 = aligned_roi(f3c, boxes, out=grid)
        m2 = aligned_roi(f2c, boxes * 2.0, out=grid)
        maps[s:e] = torch.cat([m3, m2], dim=1).half()
        zs[s:e] = F.normalize(enc(x), dim=-1).float().cpu()
    return maps, zs


@torch.no_grad()
def build_cache(split, enc, head, device, topk=20, grid=16,
                data_dir="data_rl_pos_8v"):
    d = torch.load(ROOT / data_dir / f"{split}.pt",
                   map_location="cpu", weights_only=False)
    shots = d["shots"]
    labels = d["labels"].long()
    print(f"[cache] {split}: queries={len(shots)} grid={grid}", flush=True)
    t0 = time.time()
    qmap, amap, qz = encode_queries_ms(enc, head, shots, device, grid=grid)
    print(f"  queries encoded in {time.time() - t0:.1f}s", flush=True)
    gal = load_gallery_images(split)
    gmap, gz = encode_gallery_ms(enc, gal, device, grid=grid)
    top, gsim = [], []
    for s in range(0, len(qz), 512):
        sims = qz[s:s + 512] @ gz.T
        vals, idx = sims.topk(topk, dim=1)
        top.append(idx.to(torch.int32))
        gsim.append(vals.float())
    top = torch.cat(top, 0)
    gsim = torch.cat(gsim, 0)
    return {
        "qmap": qmap, "amap": amap, "qz": qz, "labels": labels,
        "top": top, "gsim": gsim, "gmap": gmap, "gz": gz,
        "meta": {"split": split, "variants": int(d["meta"]["variants"]),
                 "topk": topk, "grid": grid, "n_queries": len(shots),
                 "n_gallery": len(gz)},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="runs/screen_rerank_multiscale16")
    p.add_argument("--cache-dir", default="runs/screen_rerank_multiscale16/cache")
    p.add_argument("--data-dir", default="data_rl_pos_8v")
    p.add_argument("--encoder-ckpt",
                   default="runs/screen_attn_finetune_pos_8v/encoder_best.pt")
    p.add_argument("--attn-ckpt",
                   default="runs/screen_attn_finetune_pos_8v/head_best.pt")
    p.add_argument("--num-heads", type=int, default=1)
    p.add_argument("--grid", type=int, default=16)
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--proj", type=int, default=64)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--shift", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--feature-dropout", type=float, default=0.05)
    p.add_argument("--pos-encoding", action="store_true")
    p.add_argument("--domain-adapter", action="store_true")
    p.add_argument("--pool", choices=["mean", "attn", "attn_mean"],
                   default="attn")
    p.add_argument("--rerank-heads", type=int, default=1)
    p.add_argument("--rerank-mode", choices=["pool", "feature", "external"],
                   default="pool")
    p.add_argument("--rerank-div-weight", type=float, default=0.01)
    p.add_argument("--headmaps-dir", default="")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    cache_dir = ROOT / args.cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu",
                    weights_only=False)
    head = SpatialAttentionHead(
        pool=st.get("pool", "attn"),
        num_heads=st.get("num_heads", args.num_heads),
        moe_experts=st.get("moe_experts", 0),
        moe_topk=st.get("moe_topk", 2),
        moe_hidden=st.get("moe_hidden", 64)).to(device)
    head.load_state_dict(st["model"])
    head.eval()
    print(f"device={device} grid={args.grid} topk={args.topk} "
          f"encoder={args.encoder_ckpt}", flush=True)

    caches = {}
    for split in [x.strip() for x in args.splits.split(",") if x.strip()]:
        path = cache_dir / f"{split}.pt"
        if not path.exists():
            c = build_cache(split, enc, head, device, topk=args.topk,
                            grid=args.grid, data_dir=args.data_dir)
            torch.save(c, path)
            print(f"[cache] saved {path} shape={tuple(c['qmap'].shape)}",
                  flush=True)
        c = torch.load(path, map_location="cpu", weights_only=False)
        if args.headmaps_dir:
            hm_path = ROOT / args.headmaps_dir / f"{split}.pt"
            hm = torch.load(hm_path, map_location="cpu", weights_only=False)
            c["headmaps"] = hm["heads"]
        caches[split] = c
        print(f"[cache] loaded {split}: qmap={tuple(c['qmap'].shape)} "
              f"gmap={tuple(c['gmap'].shape)}", flush=True)
    if args.cache_only:
        print("cache ready", flush=True)
        return

    tr, va, te = caches["train"], caches["val"], caches["test"]
    if args.limit_train:
        n = min(args.limit_train, tr["labels"].shape[0])
        for k in ("qmap", "amap", "qz", "labels", "top", "gsim", "headmaps"):
            if k in tr:
                tr[k] = tr[k][:n]

    model = DenseHeatmapPairScorerMultiScale(
        in_ch=192, proj=args.proj, hidden=args.hidden, dropout=args.dropout,
        product=True, pool=args.pool, soft_weight=True,
        pos_encoding=args.pos_encoding, domain_adapter=args.domain_adapter,
        attn_heads=args.rerank_heads, attn_mode=args.rerank_mode
    ).to(device)
    if args.init_ckpt:
        ck = torch.load(ROOT / args.init_ckpt, map_location="cpu",
                        weights_only=False)
        src = ck["model"]
        dst = model.state_dict()
        copied, skipped = 0, 0
        for k, v in src.items():
            if k not in dst:
                skipped += 1
                continue
            target = dst[k]
            if target.shape == v.shape:
                target.copy_(v.to(target.device))
                copied += 1
            elif target.ndim == 4 and target.shape[0] == v.shape[0] and \
                    target.shape[2:] == v.shape[2:]:
                d = min(target.shape[1], v.shape[1])
                target[:, :d].copy_(v[:, :d].to(target.device))
                if target.shape[1] > d:
                    target[:, d:].zero_()
                copied += 1
            else:
                skipped += 1
        print(f"warmstart {args.init_ckpt}: copied={copied} skipped={skipped}",
              flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd)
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
        div_tot = 0.0
        for s in range(0, n, args.batch):
            idx = order[s:s + args.batch]
            top, gs, lab, target = candidate_batch(tr, idx, train=True)
            qmap = tr["qmap"][idx].float().to(device)
            amap = tr["amap"][idx].float().to(device)
            headmaps = (tr["headmaps"][idx].float().to(device)
                        if "headmaps" in tr else None)
            if args.shift > 0:
                if headmaps is not None:
                    qmap, amap, headmaps = random_shift(
                        qmap, amap, args.shift, extra=headmaps)
                else:
                    qmap, amap = random_shift(qmap, amap, args.shift)
            if args.feature_dropout > 0 and model.training:
                keep = (torch.rand(qmap.shape[0], qmap.shape[1], 1, 1,
                                   device=device) > args.feature_dropout).float()
                qmap = qmap * keep / (1.0 - args.feature_dropout)
            gmap = tr["gmap"][top].float().to(device)
            if args.rerank_heads > 1:
                scores, aux = model(qmap, gmap, amap, gs.to(device),
                                    return_aux=True, headmaps=headmaps)
                loss = F.cross_entropy(scores, target.to(device),
                                       label_smoothing=args.label_smoothing)
                loss = loss + args.rerank_div_weight * aux["div"]
                div_tot += float(aux["div"].detach().cpu()) * len(idx)
            else:
                scores = model(qmap, gmap, amap, gs.to(device))
                loss = F.cross_entropy(scores, target.to(device),
                                       label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach().cpu()) * len(idx)
            cnt += len(idx)
        vm = evaluate(model, va, device)
        msg = (f"ep {ep:2d}/{args.epochs} loss={tot / max(cnt, 1):.4f} "
               f"val global={vm['global']['top1']:.3f}/{vm['global']['top5']:.3f} "
               f"rerank={vm['rerank']['top1']:.3f}/{vm['rerank']['top5']:.3f} "
               f"top10={vm['rerank']['top10']:.3f} "
               f"alpha={float(model.alpha.detach().cpu()):.3f}")
        if args.pool == "attn_mean":
            msg += f" lambda={float(torch.sigmoid(model.pool_logit).detach().cpu()):.3f}"
        if args.rerank_heads > 1:
            msg += f" div={div_tot / max(cnt, 1):.4f}"
        msg += f" time={time.time() - t0:.1f}s"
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
    (out_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False,
                                                 indent=2))
    print(f"best epoch={best_epoch}", flush=True)
    print("val ", best_val, flush=True)
    print("test", test_m, flush=True)
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
