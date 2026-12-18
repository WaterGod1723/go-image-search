"""Train the no-mask multi-output front network on synthetic screenshots.

Supervision is derived only from the public synthetic train/val splits
(data_screens_v2).  The user's custom test folders are never used here.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from front_net import (
    QueryFrontNet, box_iou, compute_front_targets, count_params,
    erase_icon, save_front_ckpt,
)

ROOT = Path(__file__).resolve().parent


def roc_auc(pos_scores, neg_scores):
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n_pos = len(pos_scores)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * len(neg_scores)))


@torch.no_grad()
def evaluate(model, data, targets, masks, device, n_neg=300, seed=0):
    model.eval()
    shots = data["shots"]
    n = shots.shape[0]
    chunk = 256
    centers, sizes, domains, invs, bgs, pres = [], [], [], [], [], []
    for start in range(0, n, chunk):
        idx = slice(start, min(n, start + chunk))
        x = shots[idx].float().div(255).to(device)
        out = model(x)
        centers.append(out["center"].cpu())
        sizes.append(out["size"].cpu())
        domains.append(torch.sigmoid(out["domain_logit"]).cpu())
        invs.append(torch.sigmoid(out["invert_logit"]).cpu())
        bgs.append(out["bg"].cpu())
        pres.append(torch.sigmoid(out["presence_logit"]).cpu())
    center = torch.cat(centers)
    size = torch.cat(sizes)
    pred_box = torch.cat([center, size], dim=1)
    gt = targets["boxes"]
    iou = box_iou(pred_box, gt).mean().item()
    c_err = (torch.linalg.norm(center - gt[:, :2], dim=1) * 64).mean().item()
    s_err = ((size - gt[:, 2:]).abs() * 64).mean().item()
    domain_acc = ((torch.cat(domains) > 0.5).float() == targets["domain"]).float().mean().item()
    inv_acc = ((torch.cat(invs) > 0.5).float() == targets["invert"]).float().mean().item()
    bg_mae = (torch.cat(bgs) - targets["bg"]).abs().mean().item()

    # deterministic synthetic no-icon negatives from first n_neg val examples
    k = min(n_neg, n)
    rng = np.random.RandomState(seed)
    x_pos = shots[:k].float().div(255).to(device)
    m = masks[:k].float().div(255).to(device)
    bg = targets["bg"][:k].to(device)
    x_neg = erase_icon(x_pos, m, bg)
    with torch.no_grad():
        pos_p = torch.sigmoid(model(x_pos)["presence_logit"]).cpu().numpy()
        neg_p = torch.sigmoid(model(x_neg)["presence_logit"]).cpu().numpy()
    auc = roc_auc(pos_p, neg_p)
    pres_acc = float(((pos_p > 0.5).sum() + (neg_p <= 0.5).sum()) / (2 * k))
    metrics = {
        "box_iou": iou, "center_err_px": c_err, "size_err_px": s_err,
        "domain_acc": domain_acc, "invert_acc": inv_acc, "bg_mae": bg_mae,
        "presence_auc": auc, "presence_acc": pres_acc,
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v2")
    parser.add_argument("--out-dir", default="runs/front_net")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--neg-prob", type=float, default=0.25)
    parser.add_argument("--center-weight", type=float, default=20.0)
    parser.add_argument("--size-weight", type=float, default=20.0)
    parser.add_argument("--domain-weight", type=float, default=0.5)
    parser.add_argument("--invert-weight", type=float, default=0.5)
    parser.add_argument("--bg-weight", type=float, default=1.0)
    parser.add_argument("--presence-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = torch.load(ROOT / args.data / "train.pt", map_location="cpu")
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    print("computing targets...", flush=True)
    t0 = time.time()
    tr_t = compute_front_targets(tr)
    va_t = compute_front_targets(va)
    torch.save(va_t, out_dir / "targets_val.pt")
    print(f"targets done in {time.time()-t0:.1f}s", flush=True)

    model = QueryFrontNet().to(device)
    print(f"device={device} params={count_params(model):,} "
          f"train={tr['shots'].shape[0]} val={va['shots'].shape[0]}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, tr["shots"].shape[0] // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps_per_epoch, eta_min=1e-5
    )
    gen = torch.Generator().manual_seed(args.seed)
    best_score = -1.0
    history = []
    n = tr["shots"].shape[0]

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        t_ep = time.time()
        losses = []
        for step in range(steps_per_epoch):
            idx = perm[step * args.batch:(step + 1) * args.batch]
            xb = tr["shots"][idx].float().div(255).to(device)
            mb = tr["masks"][idx].float().div(255).to(device)
            bgb = tr_t["bg"][idx].to(device)
            boxes = tr_t["boxes"][idx].to(device)
            domain = tr_t["domain"][idx].to(device)
            inv = tr_t["invert"][idx].to(device)
            neg = torch.rand(len(idx), generator=gen).to(device) < args.neg_prob
            if neg.any():
                xb_neg = erase_icon(xb, mb, bgb)
                xb = torch.where(neg[:, None, None, None], xb_neg, xb)
            out = model(xb)
            pos = ~neg
            loss = F.binary_cross_entropy_with_logits(
                out["presence_logit"], pos.float(), reduction="mean")
            if pos.any():
                pb = out["center"][pos]
                ps = out["size"][pos]
                gt = boxes[pos]
                loss = loss + args.center_weight * F.l1_loss(pb, gt[:, :2])
                loss = loss + args.size_weight * F.l1_loss(ps, gt[:, 2:])
                loss = loss + args.domain_weight * F.binary_cross_entropy_with_logits(
                    out["domain_logit"][pos], domain[pos])
                loss = loss + args.invert_weight * F.binary_cross_entropy_with_logits(
                    out["invert_logit"][pos], inv[pos])
            loss = loss + args.bg_weight * F.smooth_l1_loss(out["bg"], bgb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = sum(losses) / len(losses)
        elapsed = time.time() - t_ep

        metrics = evaluate(model, va, va_t, va["masks"], device)
        score = (metrics["box_iou"] + 0.25 * metrics["invert_acc"]
                 + 0.15 * metrics["domain_acc"]
                 + 0.15 * max(0.0, 1.0 - metrics["bg_mae"])
                 + 0.2 * metrics["presence_acc"])
        msg = (f"epoch {epoch:2d}/{args.epochs} loss {mean_loss:.4f} {elapsed:.1f}s | "
               f"iou {metrics['box_iou']:.3f} cErr {metrics['center_err_px']:.2f}px "
               f"sErr {metrics['size_err_px']:.2f}px dom {metrics['domain_acc']:.3f} "
               f"inv {metrics['invert_acc']:.3f} bgMAE {metrics['bg_mae']:.3f} "
               f"presAUC {metrics['presence_auc']:.3f} score {score:.3f}")
        if score > best_score:
            best_score = score
            save_front_ckpt(out_dir / "best.pt", model, epoch, metrics, vars(args))
            msg += " *saved*"
        print(msg, flush=True)
        history.append({"epoch": epoch, "loss": mean_loss, "seconds": elapsed,
                        "metrics": metrics, "score": score})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    save_front_ckpt(out_dir / "last.pt", model, args.epochs, metrics, vars(args))
    print(f"done best_score={best_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
