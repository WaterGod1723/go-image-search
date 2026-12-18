"""Held-out evaluation on the user's custom icon folders.

This script only evaluates; nothing from these folders is used for training.
It mirrors the web app's gallery preprocessing and compares:
  * baseline: current rule-free (existing) query preprocessing
  * saliency: learned mask -> clean crop -> existing encoder
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from saliency import SaliencyNet, predict_mask, screenshot_to_tensor, mask_to_clean_crop
from model import SmallIconCNN
from web_app import preprocess_pil, preprocess_file

ROOT = Path(__file__).resolve().parent
USER_ROOT = Path("/Users/admin/code/go/go-image-search")
GALLERY = USER_ROOT / "test_pngs"
QUERIES = USER_ROOT / "test_pngs_target"


def load_icon_model(ckpt, device):
    state = torch.load(ckpt, map_location=device)
    sd = state["model"]
    token_dim = int(sd["token_proj.weight"].shape[0]) if "token_proj.weight" in sd else None
    moe_experts = int(sd["moe.router.2.weight"].shape[0]) if "moe.router.2.weight" in sd else 0
    moe_rank = int(sd["moe.experts.0.0.weight"].shape[0]) if "moe.experts.0.0.weight" in sd else 32
    model = SmallIconCNN(token_dim=token_dim, moe_experts=moe_experts, moe_rank=moe_rank).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, token_dim


def load_saliency(ckpt, device):
    state = torch.load(ckpt, map_location=device)
    model = SaliencyNet().to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def encode(model, tensors, device):
    x = torch.stack(tensors).to(device)
    z, tok = model.encode(x)
    return z.cpu(), tok.cpu() if tok is not None else None


@torch.no_grad()
def search_all(query_tensors, model, device, gallery_tensors, topk=50):
    gz, gt = encode(model, gallery_tensors, device)
    qz, qt = encode(model, query_tensors, device)
    n = gz.shape[0]
    k = min(max(50, topk), n)
    all_orders = []
    for i in range(qz.shape[0]):
        gs = qz[i] @ gz.T
        top = gs.topk(k).indices
        if gt is not None and qt is not None:
            cand = gt[top]
            sim = torch.einsum("qd,cnd->cqn", qt[i], cand).max(dim=-1).values.mean(dim=-1)
            order = top[sim.argsort(descending=True)]
        else:
            order = top[gs[top].argsort(descending=True)]
        all_orders.append(order.tolist())
    return all_orders


def gallery_files():
    return sorted(
        [p for p in GALLERY.rglob("*.png") if not p.name.startswith(".")],
        key=lambda p: str(p).lower(),
    )


def target_files():
    return sorted(QUERIES.glob("*.png"))


def target_gt_name(path):
    return re.search(r"FROM_(.+?)\.png$", path.name).group(1) + ".png"


def run_baseline(model, device, gallery_tensors, gfiles):
    queries, qpaths = [], []
    for p in target_files():
        im = Image.open(p)
        im.load()
        queries.append(preprocess_pil(im))
        qpaths.append(p)
    orders = search_all(queries, model, device, gallery_tensors)
    return summarize(orders, qpaths, gfiles)


def run_saliency(sal, model, device, gallery_tensors, gfiles, threshold=0.5):
    queries, qpaths = [], []
    for p in target_files():
        im = Image.open(p)
        im.load()
        t = screenshot_to_tensor(im)
        mask = predict_mask(sal, t, device)
        queries.append(mask_to_clean_crop(im, mask))
        qpaths.append(p)
    orders = search_all(queries, model, device, gallery_tensors)
    return summarize(orders, qpaths, gfiles)


def summarize(orders, qpaths, gfiles):
    names = [p.name for p in gfiles]
    rows = []
    for p, order in zip(qpaths, orders):
        gt = target_gt_name(p)
        gi = names.index(gt) if gt in names else None
        hit = order.index(gi) + 1 if gi is not None and gi in order else None
        rows.append({
            "query": p.name, "gt": gt, "rank": hit,
            "top3": [names[i] for i in order[:3]],
        })
    ranks = [r["rank"] for r in rows]
    summary = {
        "top1": sum(r == 1 for r in ranks),
        "top5": sum(r is not None and r <= 5 for r in ranks),
        "top10": sum(r is not None and r <= 10 for r in ranks),
        "total": len(rows),
        "mrr": sum((1.0 / r) if r else 0.0 for r in ranks) / len(rows),
        "rows": rows,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--saliency-ckpt", default="runs/saliency_v2/best.pt")
    parser.add_argument("--mode", choices=["baseline", "saliency", "both"], default="both")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", default="runs/user_eval/results.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, _ = load_icon_model(ROOT / args.ckpt, device)
    gfiles = gallery_files()
    gtens = []
    for p in gfiles:
        try:
            gtens.append(preprocess_file(p))
        except Exception:
            pass
    print(f"gallery={len(gtens)} device={device}")
    out = {}
    if args.mode in ("baseline", "both"):
        res = run_baseline(model, device, gtens, gfiles)
        out["baseline"] = res
        print("baseline", {k: res[k] for k in ("top1", "top5", "top10", "mrr", "total")})
    if args.mode in ("saliency", "both"):
        sal = load_saliency(ROOT / args.saliency_ckpt, device)
        res = run_saliency(sal, model, device, gtens, gfiles, threshold=args.threshold)
        out["saliency"] = res
        print("saliency", {k: res[k] for k in ("top1", "top5", "top10", "mrr", "total")})
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    for tag, res in out.items():
        print("---", tag)
        for row in res["rows"]:
            print(f'{row["query"]:65s} rank={row["rank"]} top3={row["top3"]}')


if __name__ == "__main__":
    main()
