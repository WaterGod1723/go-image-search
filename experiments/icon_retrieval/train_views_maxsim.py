"""Train learned local views with token/view attention matching (MaxSim-style).

The query side derives K views, the frozen icon encoder embeds them, and a
set transformer contextualizes them.  A candidate icon is represented by its
16 local tokens from the same encoder.  The match score is soft-attention over
candidate tokens, then soft-attention over the K query views.  Training uses
in-batch unique-icon negatives; validation/test use the full gallery.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import encode_images, load_encoder, topk_metrics
from train_views import build_gallery, load_split
from view_arch import ViewLocalModel, diversity_penalty

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def maxsim_scores(qtok, gtok, tau=0.10, tau_view=0.10, chunk=64, device=None):
    """qtok [Q,K,D], gtok [N,T,D] -> scores [Q,N]."""
    if device is None:
        device = gtok.device
    gtok = gtok.to(device)
    outs = []
    for s in range(0, qtok.shape[0], chunk):
        q = F.normalize(qtok[s:s + chunk].to(device), dim=-1)
        sim = torch.einsum("qkd,ntd->qknt", q, gtok)
        a = torch.softmax(sim / tau, dim=-1)
        m = (a * sim).sum(dim=-1)                      # [q,K,N]
        b = torch.softmax(m / tau_view, dim=1)
        score = (b * m).sum(dim=1)                     # [q,N]
        outs.append(score.cpu())
    return torch.cat(outs, 0)


@torch.no_grad()
def eval_model(model, d, gz, gtok, nm, device, tau=0.10, tau_view=0.10):
    model.eval()
    pooled, toks = [], []
    for s in range(0, d["shots"].shape[0], 256):
        x = d["shots"][s:s + 256].float().div(255).to(device)
        p, _, tok, _ = model.encode(x)
        pooled.append(p.cpu())
        toks.append(tok.cpu())
    pooled = torch.cat(pooled, 0)
    toks = torch.cat(toks, 0)
    orders = (pooled @ gz.T).argsort(dim=1, descending=True)
    res_pool = {"all": topk_metrics(orders, d["labels"])}
    for name, val in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = d["variants"] == val
        if m.any():
            res_pool[name] = topk_metrics(orders[m], d["labels"][m])
    score = maxsim_scores(toks, gtok, tau=tau, tau_view=tau_view,
                                device=device)
    orders_ms = score.argsort(dim=1, descending=True)
    res_ms = {"all": topk_metrics(orders_ms, d["labels"])}
    for name, val in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = d["variants"] == val
        if m.any():
            res_ms[name] = topk_metrics(orders_ms[m], d["labels"][m])
    return res_pool, res_ms, toks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=0.10)
    parser.add_argument("--tau-view", type=float, default=0.10)
    parser.add_argument("--div-weight", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--out-dir", default="runs/view_arch/learned_maxsim")
    parser.add_argument("--partition", action="store_true")
    parser.add_argument("--init", default="")
    parser.add_argument("--global-weight", type=float, default=0.0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    train_gz, train_gtok, _ = build_gallery("train", encoder, device)
    val_gz, val_gtok, val_n_mono = build_gallery("val", encoder, device)
    test_gz, test_gtok, test_n_mono = build_gallery("test", encoder, device)
    n_train_icons = int(train_gz.shape[0])
    n_variants = int(train["meta"]["variants"])
    model = ViewLocalModel(encoder, k=4, use_proposer=True,
                           use_attention=True, partition=args.partition).to(device)
    if args.init:
        ckpt = torch.load(ROOT / args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print(f"init {args.init}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
    steps = (n_train_icons + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    best = -1.0
    results = {"args": vars(args), "n_train_icons": n_train_icons}

    for epoch in range(1, args.epochs + 1):
        model.train()
        # One query per icon so the in-batch negatives are never false.
        order = torch.randperm(n_train_icons)
        total, n = 0.0, 0
        t0 = time.time()
        for s in range(0, n_train_icons, args.batch):
            labels = order[s:s + args.batch]
            variants = torch.randint(0, n_variants, (len(labels),))
            idx = labels * n_variants + variants
            x = train["shots"][idx].float().div(255).to(device)
            pooled, _, tok, boxes = model.encode(x)
            g = train_gtok[labels].to(device)               # [B,T,D]
            score = maxsim_pair(tok, g, args.temp, args.tau_view)
            target = torch.arange(len(labels), device=device)
            loss = F.cross_entropy(score / args.temp, target)
            if args.global_weight > 0:
                glogits = pooled @ train_gz.to(device).T / args.temp
                loss = loss + args.global_weight * F.cross_entropy(glogits, labels.to(device))
            loss = loss + args.div_weight * diversity_penalty(boxes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if device.type == "mps":
                torch.mps.empty_cache()
            total += float(loss.detach().cpu())
            n += 1
        msg = f"epoch {epoch:2d}/{args.epochs} loss {total/max(1,n):.4f} {time.time()-t0:.1f}s"
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            rp, rm, _ = eval_model(model, val, val_gz, val_gtok, val_n_mono,
                                   device, tau=args.temp, tau_view=args.tau_view)
            msg += " | pool " + fmt(rp) + " | maxsim " + fmt(rm)
            score = rm["all"]["top1"] + 0.2 * rm["all"]["top5"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "metrics": {"pool": rp, "maxsim": rm},
                            "args": vars(args)}, out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    results["best_epoch"] = ckpt["epoch"]
    results["val"] = ckpt["metrics"]
    for name, d, gz, gt in (("test", test, test_gz, test_gtok),):
        rp, rm, toks = eval_model(model, d, gz, gt, None, device, tau=args.temp,
                                  tau_view=args.tau_view)
        results[name] = {"pool": rp, "maxsim": rm}
        print(name, "pool", fmt(rp), "maxsim", fmt(rm), flush=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", out_dir / "results.json", flush=True)


def maxsim_pair(qtok, gtok, tau=0.10, tau_view=0.10):
    """In-batch version.  qtok [B,K,D], gtok [B,T,D] -> [B,B]."""
    q = F.normalize(qtok, dim=-1)
    g = gtok
    sim = torch.einsum("bkd,ntd->bknt", q, g)          # [B,K,B,T]
    a = torch.softmax(sim / tau, dim=-1)
    m = (a * sim).sum(dim=-1)                          # [B,K,B]
    b = torch.softmax(m / tau_view, dim=1)
    score = (b * m).sum(dim=1)                         # [B,B]
    return score


def fmt(res):
    return " ".join(
        f"{k} {res[k]['top1']:.3f}/{res[k]['top5']:.3f}"
        for k in ("all", "clean", "occluded", "local") if k in res)


if __name__ == "__main__":
    main()
