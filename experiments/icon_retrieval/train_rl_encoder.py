"""Stage-1 crop-to-icon encoder for the active-cropping experiment.

The encoder is initialized from the existing clean-icon checkpoint and
fine-tuned so that an off-center crop (with text/background context) matches
the corresponding clean gallery icon.  The policy is trained afterwards with
this encoder frozen, so RL only learns where to look.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from arch_common import load_encoder
from rl_active import (
    ENCODE_MARGIN, box_iou, boxes_from_masks, cell_boxes, crop_boxes,
    encode_gallery, evaluate_single_box, load_rl_split,
)
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


def random_crop_boxes(gt, rng, margin=ENCODE_MARGIN):
    """Crop boxes centered near the icon with varied scale and offset."""
    b = gt.shape[0]
    out = torch.zeros_like(gt)
    for i in range(b):
        x0, y0, x1, y1 = gt[i].tolist()
        gw, gh = x1 - x0, y1 - y0
        # Sometimes exactly the tight icon box, usually 1.2-4x its size.
        ratio = rng.uniform(1.0, 4.0) if rng.random() < 0.85 else rng.uniform(1.0, 1.4)
        size = max(gw, gh) * ratio
        cx = x0 + gw / 2 + rng.uniform(-0.35, 0.35) * max(gw, gh)
        cy = y0 + gh / 2 + rng.uniform(-0.35, 0.35) * max(gw, gh)
        bx0, bx1 = max(0.0, cx - size / 2), min(1.0, cx + size / 2)
        by0, by1 = max(0.0, cy - size / 2), min(1.0, cy + size / 2)
        if bx1 - bx0 < 0.02:
            bx0, bx1 = 0.0, min(1.0, size)
        if by1 - by0 < 0.02:
            by0, by1 = 0.0, min(1.0, size)
        out[i] = torch.tensor([bx0, by0, bx1, by1])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="runs/color_mix_ft_balanced/best.pt")
    p.add_argument("--data-dir", default="data_rl")
    p.add_argument("--out-dir", default="runs/rl_active/encoder")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--temp", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_rl_split(ROOT / args.data_dir / "train.pt")
    val = load_rl_split(ROOT / args.data_dir / "val.pt")
    gal_train = load_gallery_images("train")
    gal_val = load_gallery_images("val")
    model = load_encoder(ROOT / args.init, device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(train["labels"])
    rng = random.Random(args.seed)
    best_top1 = -1.0
    best_state = None
    best_epoch = -1
    for ep in range(args.epochs):
        t0 = time.time()
        perm = torch.randperm(n)
        tot, cnt = 0.0, 0
        for s in range(0, n, args.batch):
            idx = perm[s:s + args.batch]
            shots = train["shots_f"][idx]
            gt = train["gt_boxes"][idx]
            labels = train["labels"][idx]
            boxes = random_crop_boxes(gt, rng)
            crops = crop_boxes(shots, boxes, size=64, margin=ENCODE_MARGIN)
            zq = model(crops.to(device))
            zg = model(gal_train[labels].to(device))
            zq = F.normalize(zq, dim=-1)
            zg = F.normalize(zg, dim=-1)
            logits = zq @ zg.T / args.temp
            target = torch.arange(zq.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(logits, target) +
                          F.cross_entropy(logits.T, target))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * zq.shape[0]
            cnt += zq.shape[0]
        model.eval()
        gal_val_z = encode_gallery(model, gal_val, device)
        m = evaluate_single_box(model, val["shots_f"], val["gt_boxes"],
                                val["labels"], gal_val_z, device)
        print(f"epoch {ep + 1}/{args.epochs} loss={tot / max(cnt, 1):.4f} "
              f"val-oracle top1={m['top1']:.3f} top5={m['top5']:.3f} "
              f"time={time.time() - t0:.1f}s", flush=True)
        if m["top1"] > best_top1:
            best_top1 = m["top1"]
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model": best_state, "epoch": best_epoch, "val_oracle": m,
                        "args": vars(args)}, out_dir / "best.pt")
        model.train()
    print(f"saved {out_dir / 'best.pt'} epoch={best_epoch} val-oracle={best_top1:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
