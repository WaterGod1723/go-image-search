"""Evaluate full-screenshot attention heads on the 15 held-out user images.

The attention head sees a 128px resize of the whole screenshot; no crop is
performed.  The existing full/top-center/9-grid crop baselines are recomputed
with the same frozen encoder so the comparison is on one gallery.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from arch_common import load_encoder
from eval_rl_user import run_full, run_grid1, run_top_center
from evaluate_user import (
    gallery_files, preprocess_file, target_files, target_gt_name,
)
from screen_attn import SpatialAttentionHead

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def attn_order(enc, head, im, gallery_z, device):
    im = im.convert("RGB").resize((128, 128), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device)
    f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
    z, _ = head(f)
    sims = z.detach().float().cpu() @ gallery_z.T
    return sims.topk(5, dim=1).indices[0].tolist()


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "top1": sum(r["rank"] == 1 for r in rows) / max(n, 1),
        "top5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows) / max(n, 1),
        "mrr": sum((1.0 / r["rank"]) if r["rank"] else 0.0 for r in rows) / max(n, 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--ckpts", default="pure=runs/screen_attn_pos/attn_m0.0_best.pt,"
                                       "mask=runs/screen_attn_pos/attn_m0.1_best.pt,"
                                       "mean=runs/screen_attn_pos/mean_m0.0_best.pt")
    p.add_argument("--out", default="runs/screen_attn_pos/user15.json")
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    enc.eval()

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

    heads = {}
    for text in args.ckpts.split(","):
        label, path = text.split("=", 1)
        st = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
        head.load_state_dict(st["model"])
        head.eval()
        heads[label] = head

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
        for label, head in heads.items():
            orders[label] = attn_order(enc, head, im, gallery_z, device)
        row = {"query": q.name, "gt": gt_name}
        for k, order in orders.items():
            row[k] = order.index(gi) + 1 if gi in order else None
            row[k + "_top5"] = [names[i] for i in order]
        rows.append(row)

    out = {"ckpts": args.ckpts, "rows": rows}
    for k in ("full", "top_center", "grid1") + tuple(heads):
        out[k] = summarize([{"rank": r[k]} for r in rows])
    outpath = Path(ROOT / args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    for k in ("full", "top_center", "grid1") + tuple(heads):
        print(k, out[k], flush=True)
    print("saved", outpath, flush=True)


if __name__ == "__main__":
    main()
