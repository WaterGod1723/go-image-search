"""Train a token-set completion head on frozen part-aware features.

Input: 64 local query tokens (ROI crop).  Output: 64 predicted full-icon
tokens.  Training target: the frozen encoder's tokens for the matching clean
train icon.  Loss: token cosine + global InfoNCE on mean-pooled completed
tokens.  The encoder is frozen; only the completion head is trained.

Validation selects the checkpoint.  Test is only run for the selected epoch.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from part_matching_common import (
    FEATURE_DIR, ROOT, fmt_metrics, metrics_from_orders,
)
from token_completer import TokenCompleter

ROOT = Path(__file__).resolve().parent


def full_orders(global_order, top, sorted_idx):
    qn = top.shape[0]
    first = top.gather(1, sorted_idx)
    used = torch.zeros_like(global_order, dtype=torch.bool)
    used.scatter_(1, top, True)
    tail = global_order[~used].view(qn, -1)
    return torch.cat([first, tail], 1)


@torch.no_grad()
def encode_completion(model, qtok, gz, gtok, device, batch=256):
    preds = []
    for s in range(0, qtok.shape[0], batch):
        preds.append(model(qtok[s:s + batch].to(device)).cpu())
    p = torch.cat(preds, 0)
    pz = F.normalize(p.mean(1), dim=-1)
    go = (pz @ gz.T).argsort(dim=1, descending=True)
    top = go[:, :50]
    cand = gtok[top]
    ts = torch.einsum("qtd,qkgd->qktg", p, cand).amax(-1).mean(-1)
    ho = full_orders(go, top, ts.argsort(dim=1, descending=True))
    return p, go, ho


@torch.no_grad()
def evaluate(model, d, device):
    p, go, ho = encode_completion(model, d["qtok"], d["gz"], d["gtok"], device)
    res = {
        "global": metrics_from_orders(go, d["labels"], d["variants"]),
        "hybrid": metrics_from_orders(ho, d["labels"], d["variants"]),
    }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--token-weight", type=float, default=1.0)
    parser.add_argument("--global-weight", type=float, default=0.5)
    parser.add_argument("--local-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="runs/part_aware/completion")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train = torch.load(FEATURE_DIR / "train.pt", map_location="cpu",
                       weights_only=False)
    train_q = torch.load(FEATURE_DIR / "train_q.pt", map_location="cpu",
                         weights_only=False)
    val = torch.load(FEATURE_DIR / "val.pt", map_location="cpu",
                     weights_only=False)
    n_icons = train["gtok"].shape[0]
    model = TokenCompleter().to(device)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = (n_icons + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    probs = torch.tensor([(1.0 - args.local_prob) / 2.0,
                          (1.0 - args.local_prob) / 2.0,
                          args.local_prob])
    g_z = train["gz"].to(device)
    results = {"args": vars(args), "params": sum(p.numel() for p in model.parameters())}
    base = torch.load(FEATURE_DIR / "val.pt", map_location="cpu",
                      weights_only=False)
    base_go = (base["qz"] @ base["gz"].T).argsort(dim=1, descending=True)
    print("val base", fmt_metrics(metrics_from_orders(
        base_go, base["labels"], base["variants"])), flush=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, tt, tg, n, t0 = 0.0, 0.0, 0.0, 0, time.time()
        order = torch.randperm(n_icons)
        for s in range(0, n_icons, args.batch):
            labels = order[s:s + args.batch]
            variants = torch.multinomial(probs, len(labels),
                                         replacement=True)
            idx = labels * 3 + variants
            q = train_q["qtok"][idx].to(device)
            target = train["gtok"][labels].to(device)
            pred = model(q)
            lt = (1.0 - (pred * target).sum(dim=-1)).mean()
            pz = F.normalize(pred.mean(1), dim=-1)
            lg = F.cross_entropy(pz @ g_z.T / 0.1, labels.to(device))
            loss = args.token_weight * lt + args.global_weight * lg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach().cpu())
            tt += float(lt.detach().cpu())
            tg += float(lg.detach().cpu())
            n += 1
            if device.type == "mps":
                torch.mps.empty_cache()
        msg = (f"epoch {epoch:2d}/{args.epochs} loss {total/max(1,n):.4f} "
               f"(tok {tt/max(1,n):.4f} glob {tg/max(1,n):.4f}) "
               f"{time.time()-t0:.1f}s")
        model.eval()
        rv = evaluate(model, val, device)
        msg += " | global " + fmt_metrics(rv["global"])
        msg += " | hybrid " + fmt_metrics(rv["hybrid"])
        score = rv["hybrid"]["all"]["top1"] + 0.2 * rv["hybrid"]["all"]["top5"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val": rv, "args": vars(args)}, out_dir / "best.pt")
            msg += " *saved*"
        print(msg, flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    ckpt = torch.load(out_dir / "best.pt", map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    test = torch.load(FEATURE_DIR / "test.pt", map_location="cpu",
                      weights_only=False)
    results["best_epoch"] = ckpt["epoch"]
    results["val"] = ckpt["val"]
    results["test"] = evaluate(model, test, device)
    print("test global", fmt_metrics(results["test"]["global"]), flush=True)
    print("test hybrid", fmt_metrics(results["test"]["hybrid"]), flush=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", out_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
