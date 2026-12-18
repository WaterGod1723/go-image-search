"""Cache base M3 embeddings and pre-compression HOG descriptors for 128px data."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import (
    encode_images, load_adapter, load_encoder, load_region_front,
    topk_metrics,
)
from eval_full_query import orders_global_hybrid
from evaluate import load_masks
from evaluate_color import load_color_icons
from query_adapter import make_cond
from query_pipeline import build_query_batch, gallery_images
from shape_features import hog_descriptor

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def process_split(data, split, n_mono, n_color, gallery_z, gallery_tok,
                  encoder, front, adapter, device, batch=128):
    shots = data["shots"]
    variants = int(data.get("meta", {}).get("variants", 2))
    zs, locals_, hogs = [], [], []
    for s in range(0, shots.shape[0], batch):
        x = shots[s:s + batch].float().div(255).to(device)
        x64 = F.interpolate(x, size=(64, 64), mode="area")
        out = front.predict_best(x64)
        inv = torch.sigmoid(out["invert_logit"])
        cond = make_cond(
            out["box"], out["bg"],
            torch.sigmoid(out["domain_logit"]),
            inv,
            torch.sigmoid(out["presence_logit"]),
        )
        q64 = build_query_batch(x64, out["box"], out["bg"], inv, use_bg=True)
        q64 = adapter(q64, cond)
        z, local = encoder.encode(q64)
        q128 = build_query_batch(
            x, out["box"], out["bg"], inv, use_bg=True,
            canvas=128, icon_size=88,
        )
        hog = hog_descriptor(q128)
        zs.append(z.cpu())
        locals_.append(local.cpu())
        hogs.append(hog.cpu())
    z = torch.cat(zs, 0)
    local = torch.cat(locals_, 0)
    hog = torch.cat(hogs, 0)
    labels = torch.cat([
        torch.arange(n_mono).repeat_interleave(variants),
        n_mono + torch.arange(n_color).repeat_interleave(variants),
    ])
    assert labels.shape[0] == z.shape[0], (labels.shape, z.shape)
    print(f"{split} processed {z.shape[0]} samples, hog dim {hog.shape[1]}", flush=True)
    return z, local, hog, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_hr")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--m3-ckpt", default="runs/m3_adapter_50/best.pt")
    parser.add_argument("--out-dir", default="runs/hog_branch")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    front = load_region_front(ROOT / args.front_ckpt, device)
    adapter = load_adapter(ROOT / args.m3_ckpt, device)
    tr_gallery = gallery_images(load_masks(mono["train"]),
                                *load_color_icons(color["train"]))
    va_gallery = gallery_images(load_masks(mono["val"]),
                                *load_color_icons(color["val"]))
    gtr_z, gtr_tok = encode_images(encoder, tr_gallery, device)
    gva_z, gva_tok = encode_images(encoder, va_gallery, device)

    tr = torch.load(ROOT / args.data / "train.pt", map_location="cpu")
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    tr_z, tr_local, tr_hog, tr_labels = process_split(
        tr, "train", len(mono["train"]), len(color["train"]),
        gtr_z, gtr_tok, encoder, front, adapter, device)
    va_z, va_local, va_hog, va_labels = process_split(
        va, "val", len(mono["val"]), len(color["val"]),
        gva_z, gva_tok, encoder, front, adapter, device)

    # Baseline M3 metrics on the high-resolution validation set.
    go, ho = orders_global_hybrid(va_z, va_local, gva_z, gva_tok)
    base_metrics = {
        "global": topk_metrics(go, va_labels),
        "hybrid": topk_metrics(ho, va_labels),
    }
    print("base M3 on HR val:", json.dumps(base_metrics, indent=2)[:800], flush=True)

    torch.save({
        "z_base": tr_z, "local": tr_local, "hog": tr_hog, "labels": tr_labels,
        "gallery_z": gtr_z, "gallery_tok": gtr_tok,
        "n_mono": len(mono["train"]), "n_color": len(color["train"]),
        "variants": int(tr["meta"]["variants"]),
    }, out_dir / "cache_train.pt")
    torch.save({
        "z_base": va_z, "local": va_local, "hog": va_hog, "labels": va_labels,
        "gallery_z": gva_z, "gallery_tok": gva_tok,
        "n_mono": len(mono["val"]), "n_color": len(color["val"]),
        "variants": int(va["meta"]["variants"]),
        "base_metrics": base_metrics,
    }, out_dir / "cache_val.pt")
    print("saved", out_dir / "cache_train.pt", out_dir / "cache_val.pt", flush=True)


if __name__ == "__main__":
    main()
