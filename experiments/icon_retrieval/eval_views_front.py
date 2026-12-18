"""Diagnostic: existing RegionFrontNet ROI crop + adapted encoder on data_views.

This is a baseline/query-pipeline check for the new architecture.  It does not
use the old learned view proposer or SetEncoder.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder, load_region_front, topk_metrics
from eval_full_query import orders_global_hybrid
from train_views import load_split
from train_views_adapt import load_gallery_images
from train_views_maxsim import fmt
from view_arch import ViewLocalModel

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def eval_split(encoder, front, split, device, chunk=128):
    d = load_split(split)
    gallery = load_gallery_images(split)
    gz, gtok = [], []
    for s in range(0, gallery.shape[0], 256):
        z, tok = encoder.encode(gallery[s:s + 256].to(device))
        gz.append(F.normalize(z, dim=-1).cpu())
        gtok.append(tok.cpu())
    gz, gtok = torch.cat(gz), torch.cat(gtok)
    zs, qs = [], []
    for s in range(0, d["shots"].shape[0], chunk):
        x = d["shots"][s:s + chunk].float().div(255).to(device)
        b = x.shape[0]
        small = F.interpolate(x, size=(64, 64), mode="bilinear",
                              align_corners=False)
        out = front.predict_best(small)
        box = out["box"]
        bg = out["bg"]
        inv = torch.sigmoid(out["invert_logit"])
        # build_query_batch is in query_pipeline; avoid import cycle noise.
        from query_pipeline import build_query_batch
        q = build_query_batch(x, box, bg, inv, use_bg=True)
        z, tok = encoder.encode(q)
        zs.append(F.normalize(z, dim=-1).cpu())
        qs.append(tok.cpu())
    qz, qtok = torch.cat(zs), torch.cat(qs)
    go, ho = orders_global_hybrid(qz, qtok, gz, gtok)
    res = {}
    for name, orders in (("global", go), ("hybrid", ho)):
        r = {"all": topk_metrics(orders, d["labels"])}
        for vn, vi in (("clean", 0), ("occluded", 1), ("local", 2)):
            m = d["variants"] == vi
            if m.any():
                r[vn] = topk_metrics(orders[m], d["labels"][m])
        res[name] = r
        print(split, name, fmt(r), flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/view_arch3/adapt_all/best.pt")
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--out", default="runs/view_arch3/front_validation.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = load_encoder(ROOT / "runs/color_mix_ft_balanced/best.pt", device)
    model = ViewLocalModel(encoder, k=4, use_proposer=True,
                           use_attention=True).to(device)
    st = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(st["model"], strict=False)
    model.eval()
    front = load_region_front(ROOT / args.front_ckpt, device)
    out = {}
    for split in ("val", "test"):
        out[split] = eval_split(model.encoder, front, split, device)
    Path(ROOT / args.out).write_text(json.dumps(out, indent=2))
    print("saved", ROOT / args.out)


if __name__ == "__main__":
    main()
