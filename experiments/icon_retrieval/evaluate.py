"""Retrieval evaluation for the icon embedding model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from augment import CANVAS, inverse_affine, make_views, warp_mask
from model import SmallIconCNN

ROOT = Path(__file__).resolve().parent
ICON_DIR = ROOT / "data" / "icons"
SPLIT_FILE = ROOT / "data" / "splits.json"


def load_masks(names, icon_dir=ICON_DIR):
    arrays = []
    for name in names:
        im = Image.open(icon_dir / f"{name}.png").convert("L")
        arrays.append(np.asarray(im, dtype=np.float32) / 255.0)
    return torch.from_numpy(np.stack(arrays))[:, None, :, :]


@torch.no_grad()
def embed_images(model, images, use_proj=True, batch_size=256):
    model.eval()
    outs = []
    for start in range(0, images.shape[0], batch_size):
        chunk = images[start:start + batch_size]
        h = model.features(chunk)
        if use_proj:
            z = F.normalize(model.projector(h), dim=1)
        else:
            z = F.normalize(h, dim=1)
        outs.append(z.cpu())
    return torch.cat(outs, dim=0)


def metrics_from_sim(sim, labels):
    n = sim.shape[0]
    topk = sim.topk(10, dim=1).indices
    labels_exp = labels[:, None]
    out = {}
    for k in (1, 5, 10):
        out[f"recall@{k}"] = float((topk[:, :k] == labels_exp).any(dim=1).float().mean())
    order = sim.argsort(dim=1, descending=True)
    pos = (order == labels_exp).float().argmax(dim=1)
    out["mrr"] = float((1.0 / (pos + 1).float()).mean())
    out["num_queries"] = int(n)
    return out


def evaluate_model(model, gallery_masks, device, seed=0, conds=("clean", "rot", "sim")):
    """Evaluate one query per view (two views per gallery icon) for each condition.

    gallery is always the clean, centered icon. Query conditions:
      clean: identity geometry, neutral colors
      rot:   random 360 rotation, neutral colors
      sim:   random rotation + scale + shift, random foreground/background colors
    """
    n = gallery_masks.shape[0]
    idx = torch.arange(n)
    gen = torch.Generator().manual_seed(seed)

    def views_for(cond):
        if cond == "clean":
            v = make_views(gallery_masks, idx, gen, device, neutral=True, deterministic=True)
        elif cond == "rot":
            v = make_views(gallery_masks, idx, gen, device, neutral=True, clean_prob=0.0,
                           scale_range=(1.0, 1.0), max_shift=0.0)
        elif cond == "sim":
            v = make_views(gallery_masks, idx, gen, device, neutral=False, clean_prob=0.0,
                           scale_range=(0.85, 1.10), max_shift=0.08)
        else:
            raise ValueError(cond)
        return v

    labels = torch.cat([torch.arange(n), torch.arange(n)])
    result = {}
    # gallery embeddings are computed from the neutral clean view
    gallery_imgs = make_views(gallery_masks, idx, gen, device, neutral=True, deterministic=True)[:n]
    for use_proj, tag in ((True, "proj"), (False, "feat")):
        g = embed_images(model, gallery_imgs, use_proj=use_proj)
        cond_results = {}
        for cond in conds:
            q_imgs = views_for(cond)
            q = embed_images(model, q_imgs, use_proj=use_proj)
            sim = q @ g.T
            cond_results[cond] = metrics_from_sim(sim, labels)
        result[tag] = cond_results
    return result


@torch.no_grad()
def pixel_tta_baseline(gallery_masks, queries_by_cond, device, n_rot=24):
    """Simple reference: grayscale pixels vs gallery rotated at fixed angles (max cosine)."""
    n = gallery_masks.shape[0]
    labels = torch.cat([torch.arange(n), torch.arange(n)])
    gmasks = gallery_masks.to(device)
    result = {}
    for cond, q_imgs in queries_by_cond.items():
        q = q_imgs.to(device).mean(dim=1)  # grayscale [2N,H,W]
        q = q.reshape(q.shape[0], -1)
        q = q - q.mean(dim=1, keepdim=True)
        q = F.normalize(q, dim=1)
        best = None
        for k in range(n_rot):
            ang = torch.tensor(2 * np.pi * k / n_rot, device=device)
            c, s = torch.cos(ang), torch.sin(ang)
            theta = inverse_affine(c.expand(n), s.expand(n), torch.ones(n, device=device),
                                   torch.zeros(n, device=device), torch.zeros(n, device=device))
            a = warp_mask(gmasks, theta)
            g = 1.0 - 0.897 * a[:, 0]  # neutral fg/bg composited as grayscale
            g = g.reshape(n, -1)
            g = g - g.mean(dim=1, keepdim=True)
            g = F.normalize(g, dim=1)
            sim = q @ g.T
            best = sim if best is None else torch.maximum(best, sim)
        result[cond] = metrics_from_sim(best.cpu(), labels)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="runs/small_cnn/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    splits = json.loads(SPLIT_FILE.read_text())
    names = splits[args.split]
    masks = load_masks(names)

    model = SmallIconCNN().to(device)
    ckpt = torch.load(ROOT / args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    result = {"split": args.split, "num_gallery": len(names),
              "checkpoint": args.ckpt, "epoch": ckpt.get("epoch"), "model": evaluate_model(model, masks, device)}

    if args.baseline:
        gen = torch.Generator().manual_seed(1)
        n = len(names)
        idx = torch.arange(n)
        queries = {}
        for cond in ("clean", "rot", "sim"):
            if cond == "clean":
                v = make_views(masks, idx, gen, device, neutral=True, deterministic=True)
            elif cond == "rot":
                v = make_views(masks, idx, gen, device, neutral=True, clean_prob=0.0,
                               scale_range=(1.0, 1.0), max_shift=0.0)
            else:
                v = make_views(masks, idx, gen, device, neutral=False, clean_prob=0.0,
                               scale_range=(0.85, 1.10), max_shift=0.08)
            queries[cond] = v
        result["pixel_tta"] = pixel_tta_baseline(masks, queries, device)

    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
