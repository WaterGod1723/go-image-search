"""Train a spatial-attention query head on full 128px screenshots.

No image cropping is used: the frozen encoder's stage-3 feature map (16x16)
is pooled with a learned softmax heatmap.  The clean gallery encoder is
untouched, so the comparison isolates the query-side attention mechanism.

Configs are written as ``pool:mask_weight``.  The default runs:
  attn:0.0   pure retrieval loss
  attn:0.1   retrieval + weak mask supervision
  mean:0.0   same projection with uniform mean pooling (control)
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from rl_active import encode_gallery
from screen_attn import SpatialAttentionHead
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


def extract_stage3(encoder, shots, device, batch=128):
    """128px screenshots -> stage-3 [N,128,16,16] features (float16 on CPU)."""
    n = shots.shape[0]
    out = torch.empty(n, 128, 16, 16, dtype=torch.float16)
    encoder.eval()
    with torch.no_grad():
        for s in range(0, n, batch):
            x = shots[s:s + batch].float().div(255.0).to(device)
            f = encoder.stage3(encoder.stage2(encoder.stage1(encoder.stem(x))))
            out[s:s + x.shape[0]] = f.detach().half().cpu()
    return out


def mask_cells(masks, side=16):
    """[N,1,128,128] uint8 masks -> [N, side*side] mean mask per cell."""
    m = masks.float().div(255.0)
    return F.adaptive_avg_pool2d(m, (side, side)).flatten(1).half()


def load_features(path, encoder, device, limit=0):
    d = torch.load(path, map_location="cpu", weights_only=False)
    n = len(d["labels"]) if not limit else min(limit, len(d["labels"]))
    shots = d["shots"][:n]
    masks = d["masks"][:n]
    labels = d["labels"][:n].long()
    variants = int(d["meta"]["variants"])
    feats = extract_stage3(encoder, shots, device)
    mc = mask_cells(masks)
    del d, shots, masks
    return feats, mc, labels, variants


@torch.no_grad()
def evaluate_head(head, feats, mask_cells_flat, labels, gallery_z,
                  device, batch=256, mask_threshold=0.05):
    head.eval()
    zs, atts, ents, in_masks, covers, att_losses = [], [], [], [], [], []
    log_n = math.log(feats.shape[-2] * feats.shape[-1])
    for s in range(0, feats.shape[0], batch):
        f = feats[s:s + batch].float().to(device)
        z, attn = head(f)
        mc = mask_cells_flat[s:s + batch].float().to(device)
        support = (mc > mask_threshold).float()
        cover = support.mean(dim=1)
        in_mask = (attn * support).sum(dim=1)
        ent = -(attn.clamp_min(1e-8) * attn.clamp_min(1e-8).log()).sum(dim=1) / log_n
        target = mc / mc.sum(dim=1, keepdim=True).clamp_min(1e-6)
        att_loss = -(target * attn.clamp_min(1e-8).log()).sum(dim=1)
        zs.append(z.float().cpu())
        atts.append(attn.float().cpu())
        ents.append(ent.float().cpu())
        in_masks.append(in_mask.float().cpu())
        covers.append(cover.float().cpu())
        att_losses.append(att_loss.float().cpu())
    z = torch.cat(zs, 0)
    att = torch.cat(atts, 0)
    sims = z @ gallery_z.T
    top = sims.topk(5, dim=1).indices
    hit = top == labels[:, None]
    t1 = hit[:, 0]
    t5 = hit.any(dim=1)
    rank = hit.float().argmax(dim=1) + 1
    mrr = (1.0 / rank.float() * t5.float()).mean()
    in_mask = torch.cat(in_masks, 0)
    cover = torch.cat(covers, 0)
    return {
        "top1": float(t1.float().mean()),
        "top5": float(t5.float().mean()),
        "mrr": float(mrr),
        "att_in_mask": float(in_mask.mean()),
        "mask_coverage": float(cover.mean()),
        "att_lift": float(in_mask.mean() / cover.mean().clamp_min(1e-6)),
        "entropy": float(torch.cat(ents, 0).mean()),
        "att_loss": float(torch.cat(att_losses, 0).mean()),
        "n": int(labels.shape[0]),
    }


def train_one(cfg, train, val, test, gal_train, gal_val, gal_test,
              device, args):
    pool, mask_weight = cfg
    n_variants = train["variants"]
    n_icons = train["labels"].shape[0] // n_variants
    steps = (n_icons + args.batch - 1) // args.batch
    head = SpatialAttentionHead(pool=pool).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * steps), eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best_score = -1e9
    best_state = None
    best_val = None
    best_epoch = -1
    history = []
    for ep in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(n_icons, generator=gen)
        tot, cnt = 0.0, 0
        t0 = time.time()
        for s in range(0, n_icons, args.batch):
            icons = order[s:s + args.batch]
            v = torch.randint(0, n_variants, (len(icons),), generator=gen)
            idx = icons * n_variants + v
            f = train["feats"][idx].float().to(device)
            mc = train["mask_cells"][idx].float().to(device)
            z, attn = head(f)
            gz = gal_train[icons].to(device)
            logits = z @ gz.T / args.temp
            target = torch.arange(len(icons), device=device)
            loss = F.cross_entropy(logits, target)
            att_loss = torch.tensor(0.0, device=device)
            if mask_weight > 0:
                mt = mc / mc.sum(dim=1, keepdim=True).clamp_min(1e-6)
                att_loss = -(mt * attn.clamp_min(1e-8).log()).sum(dim=1).mean()
                loss = loss + mask_weight * att_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach().cpu()) * len(icons)
            cnt += len(icons)
        if ep % args.eval_every == 0 or ep == args.epochs:
            vm = evaluate_head(head, val["feats"], val["mask_cells"],
                               val["labels"], gal_val, device,
                               mask_threshold=args.mask_threshold)
            score = vm["top1"] + 0.2 * vm["top5"]
            msg = (f"  ep {ep:3d}/{args.epochs} loss={tot / max(cnt, 1):.4f} "
                   f"val top1={vm['top1']:.3f} top5={vm['top5']:.3f} "
                   f"att={vm['att_in_mask']:.3f} cover={vm['mask_coverage']:.3f} "
                   f"ent={vm['entropy']:.3f} time={time.time() - t0:.1f}s")
            if score > best_score:
                best_score = score
                best_val = vm
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone()
                              for k, v in head.state_dict().items()}
                msg += " *"
            print(msg, flush=True)
        history.append({"epoch": ep, "loss": tot / max(cnt, 1)})
    head.load_state_dict(best_state)
    tm = evaluate_head(head, test["feats"], test["mask_cells"],
                       test["labels"], gal_test, device,
                       mask_threshold=args.mask_threshold) if test is not None else None
    return head, best_state, best_val, tm, best_epoch, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data_rl_pos")
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--out-dir", default="runs/screen_attn")
    p.add_argument("--configs", default="attn:0.0,attn:0.1,mean:0.0")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=0.1)
    p.add_argument("--mask-threshold", type=float, default=0.05)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    for q in enc.parameters():
        q.requires_grad_(False)
    enc.eval()
    print(f"device={device} data={args.data_dir} encoder={args.encoder_ckpt}",
          flush=True)

    t0 = time.time()
    print("loading/extracting train features...", flush=True)
    tr_f, tr_m, tr_l, tr_v = load_features(
        ROOT / args.data_dir / "train.pt", enc, device, args.limit_train)
    print(f"  train feats={tuple(tr_f.shape)} masks={tuple(tr_m.shape)} "
          f"labels={len(tr_l)} variants={tr_v} ({time.time() - t0:.1f}s)",
          flush=True)
    print("loading/extracting val/test features...", flush=True)
    va_f, va_m, va_l, va_v = load_features(
        ROOT / args.data_dir / "val.pt", enc, device, args.limit_val)
    te_f, te_m, te_l, te_v = load_features(
        ROOT / args.data_dir / "test.pt", enc, device, args.limit_val)
    print(f"  val={tuple(va_f.shape)} test={tuple(te_f.shape)}", flush=True)

    gal_tr = encode_gallery(enc, load_gallery_images("train"), device)
    gal_va = encode_gallery(enc, load_gallery_images("val"), device)
    gal_te = encode_gallery(enc, load_gallery_images("test"), device)
    print(f"  galleries={tuple(gal_tr.shape)}/{tuple(gal_va.shape)}/"
          f"{tuple(gal_te.shape)}", flush=True)

    train = {"feats": tr_f, "mask_cells": tr_m, "labels": tr_l,
             "variants": tr_v}
    val = {"feats": va_f, "mask_cells": va_m, "labels": va_l,
           "variants": va_v}
    test = {"feats": te_f, "mask_cells": te_m, "labels": te_l,
            "variants": te_v}
    results = {"args": vars(args), "configs": {}}
    for ci, text in enumerate(args.configs.split(",")):
        text = text.strip()
        pool, w = text.split(":")
        cfg = (pool, float(w))
        print(f"=== {pool} mask_weight={w} ===", flush=True)
        head, state, vm, tm, ep, hist = train_one(
            cfg, train, val, test, gal_tr, gal_va, gal_te, device, args)
        key = f"{pool}_m{w}"
        torch.save({"model": state, "pool": pool, "mask_weight": float(w),
                    "val": vm, "test": tm, "best_epoch": ep,
                    "args": vars(args)}, out_dir / f"{key}_best.pt")
        (out_dir / f"{key}_history.json").write_text(
            json.dumps(hist, indent=2))
        results["configs"][key] = {
            "pool": pool, "mask_weight": float(w),
            "best_epoch": ep, "val": vm, "test": tm,
        }
        print(f"  best epoch={ep} val={vm}", flush=True)
        if tm is not None:
            print(f"  test={tm}", flush=True)
    (out_dir / "eval.json").write_text(json.dumps(results, ensure_ascii=False,
                                                 indent=2))
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
