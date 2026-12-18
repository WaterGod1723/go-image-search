"""Evaluate attention recall + candidate reranking on 15 real screenshots."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from arch_common import load_encoder
from evaluate_user import (
    gallery_files, preprocess_file, target_files, target_gt_name,
)
from screen_attn import SpatialAttentionHead
from screen_rerank import ScreenReranker

ROOT = Path(__file__).resolve().parent


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "top1": sum(r["rank"] == 1 for r in rows) / max(n, 1),
        "top5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows) / max(n, 1),
        "mrr": sum((1.0 / r["rank"]) if r["rank"] else 0.0 for r in rows) / max(n, 1),
    }


@torch.no_grad()
def query_representation(enc, head, im, device, top_tokens=16):
    im = im.convert("RGB").resize((128, 128), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device)
    f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
    z, attn = head(f)
    tokens = F.normalize(f.flatten(2).transpose(1, 2), dim=-1)
    idx = attn.topk(top_tokens, dim=1).indices
    tok = tokens.gather(1, idx[:, :, None].expand(-1, -1, tokens.shape[-1]))
    return z.float().cpu(), tok.float().cpu()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--attn-ckpt", default="runs/screen_attn_pos/attn_m0.1_best.pt")
    p.add_argument("--rerank-ckpt", default="runs/screen_rerank_pos/best.pt")
    p.add_argument("--out", default="runs/screen_rerank_pos/user15.json")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--q-tokens", type=int, default=16)
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    enc.eval()
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    head.eval()
    st = torch.load(ROOT / args.rerank_ckpt, map_location="cpu", weights_only=False)
    model = ScreenReranker().to(device)
    model.load_state_dict(st["model"])
    model.eval()

    gfiles = gallery_files()
    imgs, names = [], []
    for f in gfiles:
        try:
            imgs.append(preprocess_file(f))
            names.append(f.name)
        except Exception:
            pass
    gal = torch.stack(imgs)
    gz, gt = enc.encode(gal.to(device))
    gz = gz.float().cpu()
    gt = gt.float().cpu()
    name_to_i = {n: i for i, n in enumerate(names)}

    rows = []
    for q in target_files():
        im = Image.open(q).convert("RGB")
        gt_name = target_gt_name(q)
        gi = name_to_i.get(gt_name)
        if gi is None:
            continue
        qz, qt = query_representation(enc, head, im, device, args.q_tokens)
        sims = qz @ gz.T
        top = sims.topk(args.topk, dim=1).indices
        score = model(qt.to(device), gt[top].to(device), qz.to(device), gz[top].to(device))
        order = score.argsort(dim=1, descending=True).cpu()
        reranked = top.gather(1, order)
        attn_order = sims.topk(5, dim=1).indices[0].tolist()
        rerank_order = reranked[0].tolist()
        row = {"query": q.name, "gt": gt_name}
        row["attn"] = attn_order.index(gi) + 1 if gi in attn_order else None
        row["rerank"] = rerank_order.index(gi) + 1 if gi in rerank_order[:5] else None
        row["attn_top5"] = [names[i] for i in attn_order]
        row["rerank_top5"] = [names[i] for i in rerank_order[:5]]
        rows.append(row)
    out = {"rows": rows}
    for k in ("attn", "rerank"):
        out[k] = summarize([{"rank": r[k]} for r in rows])
    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    for k in ("attn", "rerank"):
        print(k, out[k], flush=True)
    print("saved", outpath, flush=True)


if __name__ == "__main__":
    main()
