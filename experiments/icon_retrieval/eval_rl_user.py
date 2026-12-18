"""Evaluate the active-cropping policy on the 15 held-out user screenshots."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from arch_common import load_encoder
from evaluate_user import gallery_files, target_files, target_gt_name, preprocess_file
from rl_active import (
    ActiveCropPolicy, ENCODE_MARGIN, STOP_ACTION, cell_boxes, feature_from,
)

ROOT = Path(__file__).resolve().parent


def expand_box(box, margin):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return [max(0.0, x0 - margin * w), max(0.0, y0 - margin * h),
            min(1.0, x1 + margin * w), min(1.0, y1 + margin * h)]


def crop_tensor(im, box, margin=ENCODE_MARGIN):
    w, h = im.size
    x0, y0, x1, y1 = expand_box(box, margin)
    # PIL box is (left, top, right, bottom), right/bottom exclusive.
    crop = im.crop((int(round(x0 * w)), int(round(y0 * h)),
                    max(int(round(x0 * w)) + 1, int(round(x1 * w))),
                    max(int(round(y0 * h)) + 1, int(round(y1 * h)))))
    crop = crop.resize((64, 64), Image.BICUBIC)
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


@torch.no_grad()
def encode_pil(enc, im, box, device, margin=ENCODE_MARGIN):
    x = crop_tensor(im, box, margin)[None].to(device)
    z, _ = enc.encode(x)
    return z.detach().float().cpu()[0]


@torch.no_grad()
def run_policy(enc, policy, im, gallery_z, device):
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    last_action = torch.zeros(1, dtype=torch.long)
    hist_best = torch.full((1, 1), -1.0)
    hidden = None
    steps = 0
    for t in range(4):
        z = encode_pil(enc, im, boxes[0].tolist(), device)[None]
        sims = z @ gallery_z.T
        feat, hist_best, topv, topi = feature_from(
            z, boxes, sims, hist_best, t, last_action)
        logit, _, hidden = policy.step(feat.to(device), hidden)
        if t == 3:
            action = STOP_ACTION
        else:
            action = int(logit.argmax(dim=1).item())
        steps += 1
        if action == STOP_ACTION:
            return topi[0, :5].tolist(), steps
        boxes = cell_boxes(boxes)
        boxes = boxes[:, action]
        last_action = torch.tensor([action], dtype=torch.long)
    return topi[0, :5].tolist(), steps


@torch.no_grad()
def run_full(enc, im, gallery_z, device):
    z = encode_pil(enc, im, [0.0, 0.0, 1.0, 1.0], device, margin=0.0)[None]
    return (z @ gallery_z.T).topk(5, dim=1).indices[0].tolist()


@torch.no_grad()
def run_top_center(enc, im, gallery_z, device):
    z = encode_pil(enc, im, [0.25, 0.0, 0.75, 0.5], device)[None]
    return (z @ gallery_z.T).topk(5, dim=1).indices[0].tolist()


@torch.no_grad()
def run_grid1(enc, im, gallery_z, device):
    boxes = cell_boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0]]))[0]
    sims = []
    for box in boxes:
        z = encode_pil(enc, im, box.tolist(), device)[None]
        sims.append(z @ gallery_z.T)
    sim = torch.stack(sims).max(0).values[0]
    return sim.topk(5).indices.tolist()


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "top1": sum(r["rank"] == 1 for r in rows) / max(n, 1),
        "top5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows) / max(n, 1),
        "mrr": sum((1.0 / r["rank"]) if r["rank"] else 0.0 for r in rows) / max(n, 1),
        "avg_steps": sum(r.get("steps", 0) for r in rows) / max(n, 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/rl_active/policy/best.pt")
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--out", default="runs/rl_active/user15.json")
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    st = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    policy = ActiveCropPolicy().to(device)
    policy.load_state_dict(st["model"])
    policy.eval()

    gfiles = gallery_files()
    imgs, names = [], []
    for f in gfiles:
        try:
            imgs.append(preprocess_file(f))
            names.append(f.name)
        except Exception:
            pass
    gal = torch.stack(imgs)
    gallery_z = enc.encode(gal.to(device))[0].detach().float().cpu()
    name_to_i = {n: i for i, n in enumerate(names)}
    queries = target_files()
    rows = []
    for q in queries:
        im = Image.open(q).convert("RGB")
        gt_name = target_gt_name(q)
        gi = name_to_i.get(gt_name)
        if gi is None:
            continue
        orders = {
            "full": run_full(enc, im, gallery_z, device),
            "top_center": run_top_center(enc, im, gallery_z, device),
            "grid1": run_grid1(enc, im, gallery_z, device),
        }
        orders["policy"], steps = run_policy(enc, policy, im, gallery_z, device)
        row = {"query": q.name, "gt": gt_name, "policy_steps": steps}
        for k, order in orders.items():
            row[k] = order.index(gi) + 1 if gi in order else None
            row[k + "_top5"] = [names[i] for i in order]
        rows.append(row)
    out = {"ckpt": args.ckpt, "rows": rows}
    for k in ("full", "top_center", "grid1", "policy"):
        out[k] = summarize([{"rank": r[k], "steps": r["policy_steps"] if k == "policy" else 0}
                            for r in rows])
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    for k in ("full", "top_center", "grid1", "policy"):
        print(k, out[k])
    for r in rows:
        print(r["query"], "policy", r["policy"], "steps", r["policy_steps"])


if __name__ == "__main__":
    main()
