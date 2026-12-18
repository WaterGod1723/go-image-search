"""Train the learned screenshot-to-icon mask network on synthetic screenshots."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from saliency import SaliencyNet, count_params

ROOT = Path(__file__).resolve().parent


def dice_loss(logits, target):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3)) + 1.0
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0
    return (1 - num / den).mean()


def batch_loss(model, shots, masks, texts=None, text_weight=1.5):
    logits = model(shots)
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    dice = dice_loss(logits, masks)
    loss = bce + dice
    if texts is not None and text_weight > 0:
        p = torch.sigmoid(logits)
        # penalize predicted foreground probability on label-text pixels
        text_fp = (p * texts).sum() / texts.sum().clamp_min(1.0)
        loss = loss + text_weight * text_fp
    return loss, bce.detach(), dice.detach(), logits.detach()


def evaluate_mask(model, data, device, max_n=400):
    model.eval()
    shots = data["shots"][:max_n].float().div(255).to(device)
    masks = data["masks"][:max_n].float().div(255).to(device)
    probs, bce_sum = [], 0.0
    texts = data.get("texts", torch.zeros_like(data["masks"]))[:max_n].float().div(255)
    with torch.no_grad():
        for s in range(0, shots.shape[0], 128):
            logits = model(shots[s:s + 128])
            bce_sum += float(F.binary_cross_entropy_with_logits(logits, masks[s:s + 128], reduction="mean").cpu())
            probs.append(torch.sigmoid(logits).cpu())
    p = torch.cat(probs)
    m = masks.cpu()
    pred = (p > 0.5).float()
    inter = (pred * (m > 0.5).float()).sum(dim=(1, 2, 3))
    union = ((pred + (m > 0.5).float()) > 0).float().sum(dim=(1, 2, 3)).clamp_min(1)
    iou = (inter / union).mean().item()
    dice = ((2 * inter + 1) / (pred.sum(dim=(1, 2, 3)) + (m > 0.5).float().sum(dim=(1, 2, 3)) + 1)).mean().item()
    text_fp = float(((p * texts).sum() / texts.sum().clamp_min(1.0)).cpu()) if texts.sum() > 0 else 0.0
    return {"iou": iou, "dice": dice, "text_fp": text_fp,
            "bce": bce_sum / ((shots.shape[0] + 127) // 128)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="runs/saliency")
    parser.add_argument("--eval-every", type=int, default=2)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data_tr = torch.load(ROOT / args.data / "train.pt", map_location="cpu")
    data_va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n = data_tr["shots"].shape[0]
    model = SaliencyNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, args.epochs * (n // args.batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best_iou = -1e9
    t0 = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        losses = []
        t_ep = time.time()
        for s in range(0, n - args.batch + 1, args.batch):
            idx = perm[s:s + args.batch]
            shots = data_tr["shots"][idx].float().div(255).to(device)
            masks = data_tr["masks"][idx].float().div(255).to(device)
            texts = data_tr["texts"][idx].float().div(255).to(device) if "texts" in data_tr else None
            # light photometric jitter for robustness to compression / palettes
            if torch.rand(1, generator=gen).item() < 0.5:
                br = 0.85 + 0.30 * torch.rand(shots.shape[0], 1, 1, 1, generator=gen).to(device)
                shots = (shots * br).clamp(0, 1)
            loss, bce, dice, _ = batch_loss(model, shots, masks, texts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        msg = f"epoch {epoch:2d}/{args.epochs} loss {sum(losses)/len(losses):.4f} {time.time()-t_ep:.1f}s"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = evaluate_mask(model, data_va, device)
            msg += f" | val iou {ev['iou']:.3f} dice {ev['dice']:.3f} text_fp {ev['text_fp']:.3f}"
            score = ev["iou"] - 0.35 * ev["text_fp"]
            if score > best_iou:
                best_iou = score
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": ev, "args": vars(args)},
                           out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses)})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    torch.save({"model": model.state_dict(), "epoch": args.epochs, "args": vars(args)}, out_dir / "last.pt")
    print(f"done in {time.time()-t0:.1f}s best_score={best_iou:.3f}", flush=True)


if __name__ == "__main__":
    main()
