"""Train the region/ROI front network (M2) on layout-diverse synthetic data."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from front_net import box_iou, compute_front_targets, erase_icon
from region_front import RegionFrontNet, count_params
from train_front import roc_auc

ROOT = Path(__file__).resolve().parent


def sample_neg_boxes(gt, rng):
    """Random boxes with low IoU against the GT icon box."""
    b = gt.shape[0]
    device = gt.device

    def draw():
        cx = torch.rand(b, generator=rng).to(device) * 0.7 + 0.15
        cy = torch.rand(b, generator=rng).to(device) * 0.7 + 0.15
        bw = torch.rand(b, generator=rng).to(device) * 0.35 + 0.10
        bh = torch.rand(b, generator=rng).to(device) * 0.35 + 0.10
        return torch.stack([cx, cy, bw, bh], dim=1)

    neg = draw()
    for _ in range(4):
        bad = box_iou(neg, gt) > 0.15
        if not bad.any():
            break
        fresh = draw()
        neg = torch.where(bad[:, None], fresh, neg)
    return neg


@torch.no_grad()
def evaluate(model, data, targets, device, n_neg=300):
    model.eval()
    shots = data["shots"]
    n = shots.shape[0]
    boxes, domains, invs, bgs, pres = [], [], [], [], []
    for start in range(0, n, 256):
        idx = slice(start, min(n, start + 256))
        xb = shots[idx].float().div(255).to(device)
        out = model.predict_best(xb)
        boxes.append(out["box"].cpu())
        domains.append(torch.sigmoid(out["domain_logit"]).cpu())
        invs.append(torch.sigmoid(out["invert_logit"]).cpu())
        bgs.append(out["bg"].cpu())
        pres.append(torch.sigmoid(out["presence_logit"]).cpu())
    pred_box = torch.cat(boxes)
    gt = targets["boxes"]
    iou = box_iou(pred_box, gt).mean().item()
    c_err = (torch.linalg.norm(pred_box[:, :2] - gt[:, :2], dim=1) * 64).mean().item()
    s_err = ((pred_box[:, 2:] - gt[:, 2:]).abs() * 64).mean().item()
    domain_acc = ((torch.cat(domains) > 0.5).float() == targets["domain"]).float().mean().item()
    inv_acc = ((torch.cat(invs) > 0.5).float() == targets["invert"]).float().mean().item()
    bg_mae = (torch.cat(bgs) - targets["bg"]).abs().mean().item()

    k = min(n_neg, n)
    x_pos = shots[:k].float().div(255).to(device)
    m = data["masks"][:k].float().div(255).to(device)
    bg = targets["bg"][:k].to(device)
    x_neg = erase_icon(x_pos, m, bg)
    pos_p = torch.cat(pres)[:k].numpy()
    neg_p = torch.sigmoid(model.predict_best(x_neg)["presence_logit"]).cpu().numpy()
    auc = roc_auc(pos_p, neg_p)
    pres_acc = float(((pos_p > 0.5).sum() + (neg_p <= 0.5).sum()) / (2 * k))
    return {
        "box_iou": iou, "center_err_px": c_err, "size_err_px": s_err,
        "domain_acc": domain_acc, "invert_acc": inv_acc, "bg_mae": bg_mae,
        "presence_auc": auc, "presence_acc": pres_acc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--out-dir", default="runs/region_front")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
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
    tr_t = compute_front_targets(tr)
    va_t = compute_front_targets(va)
    torch.save(va_t, out_dir / "targets_val.pt")
    model = RegionFrontNet().to(device)
    print(f"device={device} params={count_params(model):,} "
          f"train={tr['shots'].shape[0]} val={va['shots'].shape[0]}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, tr["shots"].shape[0] // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    n = tr["shots"].shape[0]
    best_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        losses = []
        t0 = time.time()
        for step in range(steps):
            idx = perm[step * args.batch:(step + 1) * args.batch]
            b = len(idx)
            xb = tr["shots"][idx].float().div(255).to(device)
            mb = tr["masks"][idx].float().div(255).to(device)
            gtb = tr_t["boxes"][idx].to(device)
            bgb = tr_t["bg"][idx].to(device)
            dom = tr_t["domain"][idx].to(device)
            inv = tr_t["invert"][idx].to(device)
            neg = (torch.rand(b, generator=gen) < 0.20).to(device)
            xin = torch.where(neg[:, None, None, None], erase_icon(xb, mb, bgb), xb)

            feats = model.backbone(xin)
            center_logits, size_map = model.dense_outputs(feats)

            # Dense centre heat-map target: Gaussian at the icon centre.
            gy, gx = torch.meshgrid(
                (torch.arange(32, device=device, dtype=center_logits.dtype) + 0.5) / 32,
                (torch.arange(32, device=device, dtype=center_logits.dtype) + 0.5) / 32,
                indexing="ij",
            )
            tx = gtb[:, 0][:, None, None]
            ty = gtb[:, 1][:, None, None]
            heat = torch.exp(-((gx[None] - tx) ** 2 + (gy[None] - ty) ** 2) /
                             (2 * 1.2 ** 2))
            heat = heat * (~neg)[:, None, None].float()
            bce = F.binary_cross_entropy_with_logits(
                center_logits[:, 0], heat, reduction="none")
            loss_center_heat = (bce * (1.0 + 9.0 * heat)).mean() * 5.0

            # Dense size map: the icon size is a property of the object, so
            # supervise it over the full map (not only at the GT centre cell).
            # This keeps the size valid at whichever peak is selected.
            pos = ~neg
            if pos.any():
                pred_size = size_map.permute(0, 2, 3, 1)
                target_size = gtb[:, 2:][:, None, None, :].expand_as(pred_size)
                loss_size = F.l1_loss(pred_size[pos], target_size[pos]) * 20.0
                # Auxiliary soft-argmax centre loss stabilises peak learning.
                prob = torch.softmax(center_logits[pos, 0].flatten(1), dim=1)
                prob = prob.view(-1, 32, 32)
                xs = (torch.arange(32, device=device, dtype=prob.dtype) + 0.5) / 32
                ys = xs
                cx_pred = (prob.sum(1) * xs[None, :]).sum(1)
                cy_pred = (prob.sum(2) * ys[None, :]).sum(1)
                loss_center_soft = 20.0 * (
                    F.l1_loss(cx_pred, gtb[pos, 0]) +
                    F.l1_loss(cy_pred, gtb[pos, 1]))
            else:
                loss_size = xb.sum() * 0.0
                loss_center_soft = xb.sum() * 0.0

            # ROI boxes: jittered GT positive + random negative.
            jitter = (torch.rand(b, 4, generator=gen).to(device) - 0.5) * 2.0
            jitter[:, 0:2] *= 0.025
            jitter[:, 2:4] *= 0.05
            pos_box = gtb + torch.stack([jitter[:, 0], jitter[:, 1],
                                         gtb[:, 2] * jitter[:, 2],
                                         gtb[:, 3] * jitter[:, 3]], dim=1)
            pos_box = torch.cat([pos_box[:, :2].clamp(0.05, 0.95),
                                 pos_box[:, 2:].clamp(0.05, 0.9)], dim=1)
            neg_box = sample_neg_boxes(gtb, gen)
            boxes_in = torch.stack([pos_box, neg_box], dim=1)
            roi = model.roi_head(feats, boxes_in)
            plog = roi["presence_logit"]
            labels = torch.zeros(b, 2, device=device)
            labels[:, 0] = (~neg).float()
            loss_pres = F.binary_cross_entropy_with_logits(plog, labels)

            if pos.any():
                loss_box = F.l1_loss(roi["box_delta"][pos, 0],
                                     gtb[pos] - pos_box[pos]) * 20.0
                loss_dom = F.binary_cross_entropy_with_logits(
                    roi["domain_logit"][pos, 0], dom[pos])
                loss_inv = F.binary_cross_entropy_with_logits(
                    roi["invert_logit"][pos, 0], inv[pos])
                loss_bg = F.smooth_l1_loss(roi["bg"][pos, 0], bgb[pos])
            else:
                loss_box = loss_dom = loss_inv = loss_bg = xb.sum() * 0.0

            loss = (loss_center_heat + loss_center_soft + loss_size + loss_pres +
                    20.0 * loss_box + 0.5 * loss_dom + 0.5 * loss_inv + 1.0 * loss_bg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, va, va_t, device)
        score = (metrics["box_iou"] + 0.25 * metrics["invert_acc"] +
                 0.15 * metrics["domain_acc"] +
                 0.15 * max(0.0, 1.0 - metrics["bg_mae"]) +
                 0.2 * metrics["presence_acc"])
        msg = (f"epoch {epoch:2d}/{args.epochs} loss {np.mean(losses):.4f} "
               f"{time.time()-t0:.1f}s | iou {metrics['box_iou']:.3f} "
               f"cErr {metrics['center_err_px']:.2f}px "
               f"sErr {metrics['size_err_px']:.2f}px "
               f"dom {metrics['domain_acc']:.3f} inv {metrics['invert_acc']:.3f} "
               f"bgMAE {metrics['bg_mae']:.3f} presAUC {metrics['presence_auc']:.3f} "
               f"score {score:.3f}")
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "metrics": metrics, "args": vars(args)},
                       out_dir / "best.pt")
            msg += " *saved*"
        print(msg, flush=True)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)),
                        "metrics": metrics, "score": score})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done best_score={best_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
