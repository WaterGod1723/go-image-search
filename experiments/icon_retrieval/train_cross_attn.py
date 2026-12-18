"""Train/evaluate a query-gallery cross-attention reranker.

The part-aware encoder is frozen.  For each training query we take the global
top-50 candidates from the *same* frozen encoder (hard negatives), guarantee the
positive is present, and train a cross-attention matcher to put the positive
first.  Validation/test rerank the global top-50 only.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import topk_metrics
from cross_attn_match import CrossAttnMatcher
from part_aware import PartAwareIconNet
from train_part_aware import fmt, hybrid_orders
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_part(model, images, device, chunk=128):
    zs, ts = [], []
    for s in range(0, images.shape[0], chunk):
        z, t = model.encode(images[s:s + chunk].to(device))
        zs.append(z.cpu())
        ts.append(t.cpu())
    return torch.cat(zs), torch.cat(ts)


def select_candidates(qz, labels, gal_z, gal_t, topk=50):
    """Global top-k candidates; force-include the positive label.

    Returns candidate indices [B,K], target positions [B], and the fraction of
    queries whose positive was already in the global top-k.
    """
    sim = qz.cpu() @ gal_z.T
    top = sim.topk(topk, dim=1).indices
    cand = top.clone()
    targets = []
    in_top = 0
    for i, lab in enumerate(labels.tolist()):
        pos = (top[i] == lab).nonzero(as_tuple=False)
        if len(pos):
            targets.append(int(pos[0].item()))
            in_top += 1
        else:
            cand[i, -1] = lab
            targets.append(topk - 1)
    return cand, torch.tensor(targets, dtype=torch.long), in_top / max(1, len(labels))


def metrics(orders, roi):
    out = {"all": topk_metrics(orders, roi["labels"], ks=(1, 5, 10, 50))}
    for name, v in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = roi["variants"] == v
        if m.any():
            out[name] = topk_metrics(orders[m], roi["labels"][m],
                                     ks=(1, 5, 10, 50))
    return out


@torch.no_grad()
def prepare_eval(part, roi, gallery, device):
    qz, qtok = encode_part(part, roi["shots"].float().div(255), device)
    gz, gtok = encode_part(part, gallery, device)
    full_orders = (qz @ gz.T).argsort(dim=1, descending=True)
    top50 = full_orders[:, :50]
    hyb = hybrid_orders(qz, qtok, gz, gtok, topk=50)
    return {"qz": qz, "qtok": qtok, "gz": gz, "gtok": gtok,
            "orders": full_orders, "top50": top50, "hyb": hyb}


@torch.no_grad()
def rerank(matcher, data, batch=16):
    orders = data["orders"].clone()
    q = data["qtok"]
    top = data["top50"]
    gtok = data["gtok"]
    for s in range(0, q.shape[0], batch):
        qs = q[s:s + batch].to(next(matcher.parameters()).device)
        cand = gtok[top[s:s + batch]].to(qs.device)
        score = matcher(qs, cand)
        local_order = score.argsort(dim=1, descending=True)
        rerank_top = top[s:s + batch].gather(1, local_order.cpu())
        orders[s:s + batch, :50] = rerank_top
    return orders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--local-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--part-ckpt",
                        default="runs/part_aware/unfrozen/best.pt")
    parser.add_argument("--roi-dir", default="runs/part_aware/roi")
    parser.add_argument("--out-dir", default="runs/part_aware/cross_attn")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    part = PartAwareIconNet(token_dim=128).to(device)
    st = torch.load(ROOT / args.part_ckpt, map_location=device,
                    weights_only=False)
    part.load_state_dict(st["model"])
    part.eval()
    for p in part.parameters():
        p.requires_grad_(False)

    roi_train = torch.load(ROOT / args.roi_dir / "train.pt",
                           map_location="cpu", weights_only=False)
    roi_val = torch.load(ROOT / args.roi_dir / "val.pt",
                         map_location="cpu", weights_only=False)
    roi_test = torch.load(ROOT / args.roi_dir / "test.pt",
                          map_location="cpu", weights_only=False)
    gal_train = load_gallery_images("train")
    gal_val = load_gallery_images("val")
    gal_test = load_gallery_images("test")
    gal_z, gal_t = encode_part(part, gal_train, device)
    n_icons = gal_z.shape[0]
    print(f"train gallery tokens {tuple(gal_t.shape)}", flush=True)

    val_data = prepare_eval(part, roi_val, gal_val, device)
    test_data = prepare_eval(part, roi_test, gal_test, device)
    print("val global", fmt(metrics(val_data["orders"], roi_val)), flush=True)
    print("val hybrid", fmt(metrics(val_data["hyb"], roi_val)), flush=True)

    matcher = CrossAttnMatcher(dim=128, hidden=128).to(device)
    opt = torch.optim.AdamW(matcher.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = (n_icons + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    probs = torch.tensor([(1.0 - args.local_prob) / 2.0,
                          (1.0 - args.local_prob) / 2.0,
                          args.local_prob])
    best = -1.0
    results = {"args": vars(args), "val_candidate_top50": metrics(val_data["top50"], roi_val),
               "test_candidate_top50": metrics(test_data["top50"], roi_test)}

    for epoch in range(1, args.epochs + 1):
        matcher.train()
        order = torch.randperm(n_icons)
        total, n, in_top_sum = 0.0, 0, 0.0
        t0 = time.time()
        for s in range(0, n_icons, args.batch):
            labels = order[s:s + args.batch]
            variants = torch.multinomial(probs, len(labels), replacement=True)
            idx = labels * 3 + variants
            q = roi_train["shots"][idx].float().div(255).to(device)
            with torch.no_grad():
                qz, qtok = part.encode(q)
            cand, target, in_top = select_candidates(qz, labels, gal_z, gal_t,
                                                     topk=args.topk)
            cand_g = gal_t[cand].to(device)
            score = matcher(qtok, cand_g)
            loss = F.cross_entropy(score, target.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if device.type == "mps":
                torch.mps.empty_cache()
            total += float(loss.detach().cpu())
            in_top_sum += in_top
            n += 1
        msg = (f"epoch {epoch:2d}/{args.epochs} loss {total/max(1,n):.4f} "
               f"in_top50 {in_top_sum/max(1,n):.3f} {time.time()-t0:.1f}s")
        rerank_val = rerank(matcher, val_data)
        rv = metrics(rerank_val, roi_val)
        msg += " | val " + fmt(rv)
        score = rv["all"]["top1"] + 0.2 * rv["all"]["top5"]
        if score > best:
            best = score
            torch.save({"model": matcher.state_dict(), "epoch": epoch,
                        "val": rv, "args": vars(args)},
                       out_dir / "best.pt")
            msg += " *saved*"
        print(msg, flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

    ckpt = torch.load(out_dir / "best.pt", map_location=device,
                      weights_only=False)
    matcher.load_state_dict(ckpt["model"])
    matcher.eval()
    results["best_epoch"] = ckpt["epoch"]
    results["val"] = {
        "global": metrics(val_data["orders"], roi_val),
        "hybrid": metrics(val_data["hyb"], roi_val),
        "cross_attn": ckpt["val"],
    }
    results["test"] = {
        "global": metrics(test_data["orders"], roi_test),
        "hybrid": metrics(test_data["hyb"], roi_test),
        "cross_attn": metrics(rerank(matcher, test_data), roi_test),
    }
    print("test global", fmt(results["test"]["global"]), flush=True)
    print("test hybrid", fmt(results["test"]["hybrid"]), flush=True)
    print("test cross_attn", fmt(results["test"]["cross_attn"]), flush=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", out_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
