"""Train and evaluate the heatmap-aligned dense pair reranker.

Stage 1 is the fine-tuned spatial-attention model stored in
``runs/screen_attn_finetune_pos_8v``.  We cache its top-K global candidates,
per-query aligned stage-3 feature maps, and canonical candidate feature maps,
then train a small pairwise convolutional scorer on the cached maps.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from screen_attn import SpatialAttentionHead
from screen_rerank_heatmap import (
    DenseHeatmapPairScorer, aligned_roi, foreground_boxes, heatmap_boxes,
)
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_queries(enc, head, shots, device, batch=128, mass=0.9, margin=0.25):
    """Return aligned query maps, heatmaps, and global embeddings."""
    n = shots.shape[0]
    maps, amaps, zs = [], [], []
    enc.eval()
    head.eval()
    for s in range(0, n, batch):
        x = shots[s:s + batch].float().div(255.0).to(device)
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        z, attn = head(f)
        boxes = heatmap_boxes(attn, grid=16, mass=mass, margin=margin)
        # torchvision roi_align is very slow on MPS; this tiny crop is done on CPU.
        fc = f.detach().float().cpu()
        ac = attn.detach().float().cpu()
        bc = boxes.cpu()
        m = aligned_roi(fc, bc, out=8)
        am = aligned_roi(ac.view(-1, 1, 16, 16), bc, out=8)
        am = am / am.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        maps.append(m.half())
        amaps.append(am.half())
        zs.append(z.float().cpu())
    return torch.cat(maps, 0), torch.cat(amaps, 0), torch.cat(zs, 0)


@torch.no_grad()
def encode_gallery(enc, images, device, batch=128, margin=0.25):
    """Return canonical candidate maps + global embeddings."""
    maps, zs = [], []
    enc.eval()
    for s in range(0, images.shape[0], batch):
        xb = images[s:s + batch]
        boxes = foreground_boxes(xb, side=8, margin=margin)
        x = xb.to(device)
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        maps.append(aligned_roi(f.detach().float().cpu(), boxes, out=8).half())
        z = F.normalize(enc(x), dim=-1)
        zs.append(z.float().cpu())
    return torch.cat(maps, 0), torch.cat(zs, 0)


@torch.no_grad()
def build_cache(split, enc, head, device, topk=10, mass=0.9, margin=0.25):
    d = torch.load(ROOT / "data_rl_pos_8v" / f"{split}.pt",
                   map_location="cpu", weights_only=False)
    shots = d["shots"]
    labels = d["labels"].long()
    print(f"[cache] {split}: queries={len(shots)}", flush=True)
    qmap, amap, qz = encode_queries(enc, head, shots, device, mass=mass,
                                    margin=margin)
    gal = load_gallery_images(split)
    gmap, gz = encode_gallery(enc, gal, device, margin=margin)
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
                 "topk": topk, "mass": mass, "margin": margin,
                 "n_queries": len(shots), "n_gallery": len(gz)},
    }


def candidate_batch(cache, idx, train=False):
    """Build candidates and global scores; force the positive into the list for training."""
    top = cache["top"][idx].long().clone()
    gs = cache["gsim"][idx].clone()
    lab = cache["labels"][idx].long()
    if train:
        hit = (top == lab[:, None])
        has = hit.any(dim=1)
        miss = ~has
        if miss.any():
            mi = torch.where(miss)[0]
            top[mi, -1] = lab[mi]
            # recompute the forced candidate's global cosine
            gdot = (cache["qz"][idx][mi] * cache["gz"][lab[mi]]).sum(dim=1)
            gs[mi, -1] = gdot
    hit = (top == lab[:, None])
    target = hit.float().argmax(dim=1)
    return top, gs, lab, target


def random_shift(qmap, amap, max_shift=1):
    """Apply an independent integer spatial jitter to each query map."""
    if max_shift <= 0:
        return qmap, amap
    b = qmap.shape[0]
    dx = torch.randint(-max_shift, max_shift + 1, (b,), device=qmap.device)
    dy = torch.randint(-max_shift, max_shift + 1, (b,), device=qmap.device)
    outs = torch.empty_like(qmap)
    outa = torch.empty_like(amap)
    for sx in range(-max_shift, max_shift + 1):
        for sy in range(-max_shift, max_shift + 1):
            sel = (dx == sx) & (dy == sy)
            if not sel.any():
                continue
            q = torch.roll(qmap[sel], shifts=(sy, sx), dims=(-2, -1))
            a = torch.roll(amap[sel], shifts=(sy, sx), dims=(-2, -1))
            if sy == 1:
                q[:, :, 0, :] = 0
                a[:, :, 0, :] = 0
            elif sy == -1:
                q[:, :, -1, :] = 0
                a[:, :, -1, :] = 0
            if sx == 1:
                q[:, :, :, 0] = 0
                a[:, :, :, 0] = 0
            elif sx == -1:
                q[:, :, :, -1] = 0
                a[:, :, :, -1] = 0
            outs[sel] = q
            outa[sel] = a
    return outs, outa


def metrics_from_order(order, labels):
    hit = order == labels[:, None]
    present = hit.any(dim=1)
    rank = hit.float().argmax(dim=1) + 1
    n = max(1, labels.shape[0])
    return {
        "n": int(labels.shape[0]),
        "top1": float(hit[:, 0].float().sum() / n),
        "top5": float(hit[:, :5].any(dim=1).float().sum() / n),
        "top10": float(hit[:, :10].any(dim=1).float().sum() / n),
        "mrr": float((1.0 / rank.float() * present.float()).sum() / n),
        "candidate_recall": float(present.float().sum() / n),
    }


@torch.no_grad()
def evaluate(model, cache, device, batch=128):
    model.eval()
    orders, globals_, top_orders = [], [], []
    n = cache["labels"].shape[0]
    for s in range(0, n, batch):
        idx = torch.arange(s, min(n, s + batch))
        top, gs, lab, _ = candidate_batch(cache, idx, train=False)
        qmap = cache["qmap"][idx].float().to(device)
        amap = cache["amap"][idx].float().to(device)
        gmap = cache["gmap"][top].float().to(device)
        scores = model(qmap, gmap, amap, gs.to(device))
        order = scores.argsort(dim=1, descending=True).cpu()
        cand = top.gather(1, order)
        orders.append(cand)
        top_orders.append(top)
        globals_.append(lab)
    labels = torch.cat(globals_, 0)
    rerank_order = torch.cat(orders, 0)
    global_order = torch.cat(top_orders, 0)
    glob = metrics_from_order(global_order, labels)
    rer = metrics_from_order(rerank_order, labels)
    # recovery statistics among global top-1 errors that are in top-10
    hit_g = global_order == labels[:, None]
    hit_r = rerank_order == labels[:, None]
    present = hit_g.any(dim=1)
    wrong = ~hit_g[:, 0]
    eligible = wrong & present
    recovered = eligible & hit_r[:, 0]
    rank_g = hit_g.float().argmax(dim=1) + 1
    by_rank = {}
    for lo, hi in ((2, 5), (6, 10)):
        m = present & (rank_g >= lo) & (rank_g <= hi)
        by_rank[f"{lo}-{hi}"] = {
            "n": int(m.sum()),
            "recovered": int((m & hit_r[:, 0]).sum()),
            "recovery_rate": float((m & hit_r[:, 0]).sum() / max(1, m.sum())),
        }
    return {
        "global": glob,
        "rerank": rer,
        "recovery": {
            "eligible": int(eligible.sum()),
            "recovered": int(recovered.sum()),
            "recovery_rate": float(recovered.sum() / max(1, eligible.sum())),
            "by_global_rank": by_rank,
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-ckpt",
                   default="runs/screen_attn_finetune_pos_8v/encoder_best.pt")
    p.add_argument("--attn-ckpt",
                   default="runs/screen_attn_finetune_pos_8v/head_best.pt")
    p.add_argument("--out-dir", default="runs/screen_rerank_heatmap")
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
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--rebuild-cache", action="store_true")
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
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    head.eval()
    print(f"device={device} encoder={args.encoder_ckpt} head={args.attn_ckpt}",
          flush=True)

    caches = {}
    for split in ("train", "val", "test"):
        path = cache_dir / f"{split}.pt"
        if args.rebuild_cache or not path.exists():
            t0 = time.time()
            c = build_cache(split, enc, head, device, topk=args.topk)
            torch.save(c, path)
            print(f"[cache] saved {path} in {time.time() - t0:.1f}s",
                  flush=True)
        c = torch.load(path, map_location="cpu", weights_only=False)
        caches[split] = c
        print(f"[cache] loaded {split}: {tuple(c['qmap'].shape)} "
              f"cand={tuple(c['gmap'].shape)}", flush=True)

    tr = caches["train"]
    if args.limit_train:
        n = min(args.limit_train, tr["labels"].shape[0])
        for k in ("qmap", "amap", "qz", "labels", "top", "gsim"):
            tr[k] = tr[k][:n]
    va = caches["val"]
    te = caches["test"]

    model = DenseHeatmapPairScorer(hidden=args.hidden,
                                   dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd)
    n = tr["labels"].shape[0]
    steps = (n + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    best_epoch = -1
    best_state = None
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
            gmap = tr["gmap"][top].float().to(device)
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
               f"alpha={float(model.alpha.detach().cpu()):.3f} "
               f"time={time.time() - t0:.1f}s")
        score = vm["rerank"]["top1"] + 0.2 * vm["rerank"]["top5"]
        if score > best:
            best = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            msg += " *"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": tot / max(cnt, 1), "val": vm})
        if device.type == "mps":
            torch.mps.empty_cache()

    model.load_state_dict(best_state)
    test_m = evaluate(model, te, device)
    val_m = evaluate(model, va, device)
    torch.save({"model": best_state, "val": val_m, "args": vars(args),
                "best_epoch": best_epoch}, out_dir / "best.pt")
    out = {"args": vars(args), "best_epoch": best_epoch,
           "val": val_m, "test": test_m, "history": history}
    (out_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False,
                                                 indent=2))
    print(f"best epoch={best_epoch}", flush=True)
    print("val ", val_m, flush=True)
    print("test", test_m, flush=True)
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
