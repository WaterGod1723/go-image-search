"""Jointly fine-tune the attention head and the last encoder stages.

The attention head alone can only re-weight frozen features; this experiment
tests whether adapting the shared encoder improves top-1 discrimination.  The
clean-gallery branch and the query branch share the encoder and are trained
with symmetric InfoNCE.  Early stages stay frozen to limit overfitting.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from screen_attn import SpatialAttentionHead
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_gallery(enc, images, device, batch=128):
    enc.eval()
    zs = []
    for s in range(0, images.shape[0], batch):
        z = enc(images[s:s + batch].to(device))
        zs.append(F.normalize(z, dim=-1).float().cpu())
    return torch.cat(zs, 0)


@torch.no_grad()
def encode_queries(enc, head, shots, device, batch=128):
    enc.eval()
    head.eval()
    zs = []
    for s in range(0, shots.shape[0], batch):
        x = shots[s:s + batch].float().div(255.0).to(device)
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        z, _ = head(f)
        zs.append(z.float().cpu())
    return torch.cat(zs, 0)


@torch.no_grad()
def evaluate(enc, head, shots, labels, gallery_images, device, topk=5):
    qz = encode_queries(enc, head, shots, device)
    gz = encode_gallery(enc, gallery_images, device)
    sims = qz @ gz.T
    top = sims.topk(topk, dim=1).indices
    hit = top == labels[:, None]
    t1 = hit[:, 0]
    t5 = hit.any(dim=1)
    rank = hit.float().argmax(dim=1) + 1
    mrr = (1.0 / rank.float() * t5.float()).mean()
    return {"top1": float(t1.float().mean()),
            "top5": float(t5.float().mean()),
            "mrr": float(mrr),
            "n": int(labels.shape[0])}


def set_unfreeze(enc, mode):
    for p in enc.parameters():
        p.requires_grad_(False)
    if mode == "last2":
        prefixes = ("stage3.", "stage4.", "projector.")
    elif mode == "all":
        prefixes = ("",)
    else:
        raise ValueError(mode)
    n = 0
    for name, p in enc.named_parameters():
        if any(name.startswith(x) for x in prefixes):
            p.requires_grad_(True)
            n += p.numel()
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data_rl_pos")
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--attn-ckpt", default="runs/screen_attn_pos/attn_m0.1_best.pt")
    p.add_argument("--out-dir", default="runs/screen_attn_finetune_pos")
    p.add_argument("--unfreeze", choices=["last2", "all"], default="last2")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--enc-lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=0.1)
    p.add_argument("--mask-weight", type=float, default=0.1)
    p.add_argument("--freeze-bn", action="store_true",
                   help="keep encoder BatchNorm running stats fixed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-train", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    n_enc = set_unfreeze(enc, args.unfreeze)
    print(f"device={device} unfreeze={args.unfreeze} enc_trainable={n_enc:,} "
          f"mask_weight={args.mask_weight}", flush=True)

    tr = torch.load(ROOT / args.data_dir / "train.pt", map_location="cpu",
                    weights_only=False)
    va = torch.load(ROOT / args.data_dir / "val.pt", map_location="cpu",
                    weights_only=False)
    te = torch.load(ROOT / args.data_dir / "test.pt", map_location="cpu",
                    weights_only=False)
    n_variants = int(tr["meta"]["variants"])
    n_icons = len(tr["labels"]) // n_variants
    if args.limit_train:
        n_icons = min(n_icons, args.limit_train)
        limit = n_icons * n_variants
        tr["shots"] = tr["shots"][:limit]
        tr["masks"] = tr["masks"][:limit]
        tr["labels"] = tr["labels"][:limit]
    gal_tr = load_gallery_images("train")
    gal_va = load_gallery_images("val")
    gal_te = load_gallery_images("test")
    train_shots = tr["shots"]
    train_masks = tr["masks"]
    print(f"train icons={n_icons} shots={len(train_shots)} "
          f"val={len(va['labels'])} test={len(te['labels'])}", flush=True)

    head_params = [p for p in head.parameters() if p.requires_grad]
    enc_params = [p for p in enc.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": args.lr}]
    if enc_params:
        groups.append({"params": enc_params, "lr": args.enc_lr})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    steps = (n_icons + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    best_epoch = -1
    best_state = None
    history = []
    for ep in range(1, args.epochs + 1):
        enc.train()
        if args.freeze_bn:
            enc.eval()
        head.train()
        order = torch.randperm(n_icons, generator=gen)
        total, ctotal, cnt = 0.0, 0.0, 0
        t0 = time.time()
        for s in range(0, n_icons, args.batch):
            icons = order[s:s + args.batch]
            v = torch.randint(0, n_variants, (len(icons),), generator=gen)
            idx = icons * n_variants + v
            x = train_shots[idx].float().div(255.0).to(device)
            f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
            zq, attn = head(f)
            zg = F.normalize(enc(gal_tr[icons].to(device)), dim=-1)
            logits = zq @ zg.T / args.temp
            target = torch.arange(len(icons), device=device)
            closs = 0.5 * (F.cross_entropy(logits, target) +
                           F.cross_entropy(logits.T, target))
            loss = closs
            if args.mask_weight > 0:
                m = train_masks[idx].float().div(255.0).to(device)
                mc = F.adaptive_avg_pool2d(m, (16, 16)).flatten(1)
                mt = mc / mc.sum(dim=1, keepdim=True).clamp_min(1e-6)
                aloss = -(mt * attn.clamp_min(1e-8).log()).sum(dim=1).mean()
                loss = loss + args.mask_weight * aloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head_params + enc_params, 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach().cpu()) * len(icons)
            ctotal += float(closs.detach().cpu()) * len(icons)
            cnt += len(icons)
        vm = evaluate(enc, head, va["shots"], va["labels"], gal_va, device)
        msg = (f"ep {ep}/{args.epochs} loss={total / max(cnt, 1):.4f} "
               f"ce={ctotal / max(cnt, 1):.4f} val top1={vm['top1']:.3f} "
               f"top5={vm['top5']:.3f} time={time.time() - t0:.1f}s")
        score = vm["top1"] + 0.2 * vm["top5"]
        if score > best:
            best = score
            best_epoch = ep
            best_state = {
                "encoder": {k: v.detach().cpu().clone()
                            for k, v in enc.state_dict().items()},
                "head": {k: v.detach().cpu().clone()
                         for k, v in head.state_dict().items()},
            }
            msg += " *"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": total / max(cnt, 1),
                        "ce": ctotal / max(cnt, 1), "val": vm})
        if device.type == "mps":
            torch.mps.empty_cache()

    enc.load_state_dict(best_state["encoder"])
    head.load_state_dict(best_state["head"])
    va_m = evaluate(enc, head, va["shots"], va["labels"], gal_va, device)
    te_m = evaluate(enc, head, te["shots"], te["labels"], gal_te, device)
    torch.save({"encoder": best_state["encoder"],
                "head": best_state["head"], "val": va_m,
                "args": vars(args), "best_epoch": best_epoch},
               out_dir / "best.pt")
    torch.save({"model": best_state["encoder"]}, out_dir / "encoder_best.pt")
    torch.save({"model": best_state["head"], "pool": "attn"},
               out_dir / "head_best.pt")
    out = {"args": vars(args), "best_epoch": best_epoch,
           "val": va_m, "test": te_m, "history": history}
    (out_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False,
                                                 indent=2))
    print(f"best epoch={best_epoch}", flush=True)
    print("val", va_m, flush=True)
    print("test", te_m, flush=True)
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
