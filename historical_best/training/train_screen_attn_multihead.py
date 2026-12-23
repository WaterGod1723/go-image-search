"""Fast Stage-1 ablation: multi-head spatial attention on frozen encoder features.

The encoder is the fine-tuned 8-view encoder from
``runs/screen_attn_finetune_pos_8v``.  Stage-3 query features and clean gallery
embeddings are extracted once, then 2-head and 4-head attention heads are
trained with the same listwise contrastive objective plus mask attention
supervision.  The encoder and gallery embeddings stay fixed across configs, so
differences come only from the query attention head.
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
from train_screen_attn import load_features
from train_screen_rerank_heatmap import metrics_from_order
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate(head, feats, mask_cells, labels, gallery_z, device,
             batch=256, mask_threshold=0.05):
    head.eval()
    zs, atts, in_masks, covers, ents = [], [], [], [], []
    log_n = math.log(feats.shape[-2] * feats.shape[-1])
    for s in range(0, feats.shape[0], batch):
        f = feats[s:s + batch].float().to(device)
        z, attn = head(f)
        mc = mask_cells[s:s + batch].float().to(device)
        support = (mc > mask_threshold).float()
        cover = support.mean(dim=1)
        in_mask = (attn * support).sum(dim=1)
        ent = -(attn.clamp_min(1e-8) * attn.clamp_min(1e-8).log()).sum(dim=1) / log_n
        zs.append(z.float().cpu())
        atts.append(attn.float().cpu())
        in_masks.append(in_mask.float().cpu())
        covers.append(cover.float().cpu())
        ents.append(ent.float().cpu())
    z = torch.cat(zs, 0)
    attn = torch.cat(atts, 0)
    sims = z @ gallery_z.T
    order = sims.argsort(dim=1, descending=True)
    order = order[:, :20]
    metrics = metrics_from_order(order, labels)
    metrics.update({
        "att_in_mask": float(torch.cat(in_masks).mean()),
        "mask_coverage": float(torch.cat(covers).mean()),
        "entropy": float(torch.cat(ents).mean()),
    })
    return metrics


def train_one(num_heads, data, gals, device, args, baseline_ckpt=None):
    head = SpatialAttentionHead(
        pool="attn", num_heads=num_heads,
        moe_experts=args.moe_experts, moe_topk=args.moe_topk,
        moe_hidden=args.moe_hidden).to(device)
    if baseline_ckpt is not None and num_heads == 1:
        st = torch.load(baseline_ckpt, map_location="cpu", weights_only=False)
        head.load_state_dict(st["model"])
    n_variants = data["train"]["variants"]
    n_icons = data["train"]["labels"].shape[0] // n_variants
    steps = (n_icons + args.batch - 1) // args.batch
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * steps), eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed + num_heads)
    best_score, best_state, best_val, best_epoch = -1e9, None, None, -1
    for ep in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(n_icons, generator=gen)
        total, total_ce, total_mask, total_div, total_bal, cnt = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0)
        t0 = time.time()
        for s in range(0, n_icons, args.batch):
            icons = order[s:s + args.batch]
            v = torch.randint(0, n_variants, (len(icons),), generator=gen)
            idx = icons * n_variants + v
            f = data["train"]["feats"][idx].float().to(device)
            mc = data["train"]["mask_cells"][idx].float().to(device)
            if args.moe_experts > 0:
                z, attn_mean, heads, moe_aux = head(
                    f, return_heads=True, return_moe=True)
            else:
                z, attn_mean, heads = head(f, return_heads=True)
                moe_aux = None
            gz = gals["train"][icons].to(device)
            logits = z @ gz.T / args.temp
            target = torch.arange(len(icons), device=device)
            ce = F.cross_entropy(logits, target)
            loss = ce
            at_loss = torch.tensor(0.0, device=device)
            if args.mask_weight > 0:
                mt = mc / mc.sum(dim=1, keepdim=True).clamp_min(1e-6)
                heads_for_mask = (heads if heads is not None
                                  else attn_mean[:, None, :])
                logh = heads_for_mask.clamp_min(1e-8).log()
                at_loss = -(mt[:, None, :] * logh).sum(-1).mean()
                loss = loss + args.mask_weight * at_loss
            div = torch.tensor(0.0, device=device)
            if heads is not None and num_heads > 1 and args.div_weight > 0:
                gram = torch.bmm(heads, heads.transpose(1, 2))
                off_mask = 1.0 - torch.eye(
                    num_heads, device=heads.device, dtype=heads.dtype)[None]
                div = ((gram * off_mask) ** 2).sum(dim=(1, 2))
                div = (div / (num_heads * (num_heads - 1))).mean()
                loss = loss + args.div_weight * div
            bal = torch.tensor(0.0, device=device)
            if moe_aux is not None and args.balance_weight > 0:
                bal = moe_aux["balance"]
                loss = loss + args.balance_weight * bal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach().cpu()) * len(icons)
            total_ce += float(ce.detach().cpu()) * len(icons)
            total_mask += float(at_loss.detach().cpu()) * len(icons)
            total_div += float(div.detach().cpu()) * len(icons)
            total_bal += float(bal.detach().cpu()) * len(icons)
            cnt += len(icons)
        vm = evaluate(head, data["val"]["feats"], data["val"]["mask_cells"],
                      data["val"]["labels"], gals["val"], device)
        score = vm["top1"] + 0.2 * vm["top5"]
        mark = ""
        if score > best_score:
            best_score, best_val, best_epoch = score, vm, ep
            best_state = {k: v.detach().cpu().clone()
                          for k, v in head.state_dict().items()}
            mark = " *"
        print(f"heads={num_heads} ep {ep:2d}/{args.epochs} "
              f"loss={total/max(cnt,1):.4f} ce={total_ce/max(cnt,1):.4f} "
              f"mask={total_mask/max(cnt,1):.3f} div={total_div/max(cnt,1):.4f} "
              f"bal={total_bal/max(cnt,1):.3f} "
              f"val top1={vm['top1']:.3f} top5={vm['top5']:.3f} "
              f"mrr={vm['mrr']:.3f} att={vm['att_in_mask']:.3f} "
              f"time={time.time()-t0:.1f}s{mark}", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    head.load_state_dict(best_state)
    tm = evaluate(head, data["test"]["feats"], data["test"]["mask_cells"],
                  data["test"]["labels"], gals["test"], device)
    return head, best_state, best_val, tm, best_epoch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data_rl_pos_8v")
    p.add_argument("--encoder-ckpt",
                   default="runs/screen_attn_finetune_pos_8v/encoder_best.pt")
    p.add_argument("--baseline-head",
                   default="runs/screen_attn_finetune_pos_8v/head_best.pt")
    p.add_argument("--out-dir", default="runs/screen_attn_multihead")
    p.add_argument("--heads", default="2,4")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=0.1)
    p.add_argument("--mask-weight", type=float, default=0.1)
    p.add_argument("--div-weight", type=float, default=0.01)
    p.add_argument("--moe-experts", type=int, default=0)
    p.add_argument("--moe-topk", type=int, default=2)
    p.add_argument("--moe-hidden", type=int, default=64)
    p.add_argument("--balance-weight", type=float, default=0.01)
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
    print(f"device={device} encoder={args.encoder_ckpt}", flush=True)

    data = {}
    for split in ("train", "val", "test"):
        f, m, l, v = load_features(
            ROOT / args.data_dir / f"{split}.pt", enc, device)
        data[split] = {"feats": f, "mask_cells": m, "labels": l, "variants": v}
        print(f"{split}: feats={tuple(f.shape)}", flush=True)
    gals = {}
    for split in ("train", "val", "test"):
        gals[split] = encode_gallery(enc, load_gallery_images(split), device)
    print(f"galleries={tuple(gals['val'].shape)}/{tuple(gals['test'].shape)}",
          flush=True)

    results = {"args": vars(args), "configs": {}}
    base = SpatialAttentionHead(pool="attn", num_heads=1).to(device)
    bs = torch.load(ROOT / args.baseline_head, map_location="cpu",
                    weights_only=False)
    base.load_state_dict(bs["model"])
    base_val = evaluate(base, data["val"]["feats"], data["val"]["mask_cells"],
                        data["val"]["labels"], gals["val"], device)
    base_test = evaluate(base, data["test"]["feats"], data["test"]["mask_cells"],
                         data["test"]["labels"], gals["test"], device)
    print("baseline val", base_val, flush=True)
    print("baseline test", base_test, flush=True)
    results["baseline"] = {"val": base_val, "test": base_test,
                           "head": args.baseline_head}

    for k in [x.strip() for x in args.heads.split(",") if x.strip()]:
        n = int(k)
        print(f"=== heads={n} ===", flush=True)
        head, state, vm, tm, ep = train_one(n, data, gals, device, args)
        key = f"heads{n}"
        torch.save({"model": state, "pool": "attn", "num_heads": n,
                    "moe_experts": args.moe_experts,
                    "moe_topk": args.moe_topk,
                    "moe_hidden": args.moe_hidden,
                    "val": vm, "test": tm, "best_epoch": ep,
                    "args": vars(args)}, out_dir / f"{key}_best.pt")
        results["configs"][key] = {
            "num_heads": n, "best_epoch": ep, "val": vm, "test": tm,
        }
        print(f"best {key} epoch={ep} val={vm}", flush=True)
        print(f"best {key} test={tm}", flush=True)
    (out_dir / "eval.json").write_text(json.dumps(results, ensure_ascii=False,
                                                 indent=2))
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
