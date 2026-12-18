"""Evaluation for the colored (Twemoji) icon retrieval model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from augment import make_color_views, make_views
from evaluate import metrics_from_sim
from evaluate_mv import extract, late_similarities, mask_to_topk
from model import SmallIconCNN

ROOT = Path(__file__).resolve().parent
COLOR_ICON_DIR = ROOT / "data_color" / "icons"


def load_color_icons(names, icon_dir=COLOR_ICON_DIR):
    rgbs, alphas = [], []
    for name in names:
        with Image.open(icon_dir / f"{name}.png") as im:
            arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        rgbs.append(arr[..., :3])
        alphas.append(arr[..., 3])
    rgb = torch.from_numpy(np.stack(rgbs)).permute(0, 3, 1, 2)
    alpha = torch.from_numpy(np.stack(alphas))[:, None]
    return rgb, alpha


def build_color_queries(rgb, alpha, device):
    n = rgb.shape[0]
    idx = torch.arange(n)
    white = torch.ones(3, device=device)
    conds = {}
    conds["clean"] = make_color_views(
        rgb, alpha, idx, torch.Generator().manual_seed(100), device,
        deterministic=True, bg_color=white,
    )
    conds["rot"] = make_color_views(
        rgb, alpha, idx, torch.Generator().manual_seed(101), device,
        clean_prob=0.0, scale_range=(1.0, 1.0), max_shift=0.0, bg_color=white,
    )
    conds["sim_white"] = make_color_views(
        rgb, alpha, idx, torch.Generator().manual_seed(1), device,
        clean_prob=0.0, scale_range=(0.85, 1.10), max_shift=0.08, bg_color=white,
    )
    conds["sim"] = make_color_views(
        rgb, alpha, idx, torch.Generator().manual_seed(2), device,
        clean_prob=0.0, scale_range=(0.85, 1.10), max_shift=0.08, bg_color=None,
    )
    gallery = make_color_views(
        rgb, alpha, idx, torch.Generator().manual_seed(0), device,
        deterministic=True, bg_color=white,
    )[:n]
    return gallery, conds


@torch.no_grad()
def evaluate_color(model, rgb, alpha, device,
                   conds=("clean", "rot", "sim_white", "sim"), topk=50):
    n = rgb.shape[0]
    labels = torch.cat([torch.arange(n), torch.arange(n)])
    gallery_imgs, cond_imgs = build_color_queries(rgb, alpha, device)
    gz, gt = extract(model, gallery_imgs)
    result = {"global": {}, "late": {}, f"hybrid_top{topk}": {}}
    for cond in conds:
        if cond not in cond_imgs:
            continue
        qz, qt = extract(model, cond_imgs[cond])
        gsim = qz @ gz.T
        result["global"][cond] = metrics_from_sim(gsim.cpu(), labels)
        if gt is not None and qt is not None:
            lsim = late_similarities(qt, gt)
            result["late"][cond] = metrics_from_sim(lsim.cpu(), labels)
            result[f"hybrid_top{topk}"][cond] = metrics_from_sim(
                mask_to_topk(gsim, lsim, topk).cpu(), labels
            )
    return result


@torch.no_grad()
def evaluate_silhouette(model, alpha, device, conds=("clean", "rot", "sim"), topk=50):
    """Baseline input style: colored icon reduced to a single-color silhouette mask."""
    n = alpha.shape[0]
    idx = torch.arange(n)
    labels = torch.cat([torch.arange(n), torch.arange(n)])
    gallery_imgs = make_views(
        alpha, idx, torch.Generator().manual_seed(0), device,
        neutral=True, deterministic=True,
    )[:n]
    cond_imgs = {
        "clean": make_views(
            alpha, idx, torch.Generator().manual_seed(100), device,
            neutral=True, deterministic=True,
        ),
        "rot": make_views(
            alpha, idx, torch.Generator().manual_seed(101), device,
            neutral=True, clean_prob=0.0, scale_range=(1.0, 1.0), max_shift=0.0,
        ),
        "sim": make_views(
            alpha, idx, torch.Generator().manual_seed(1), device,
            neutral=False, clean_prob=0.0, scale_range=(0.85, 1.10), max_shift=0.08,
        ),
    }
    gz, gt = extract(model, gallery_imgs)
    result = {"global": {}, "late": {}, f"hybrid_top{topk}": {}}
    for cond in conds:
        qz, qt = extract(model, cond_imgs[cond])
        gsim = qz @ gz.T
        result["global"][cond] = metrics_from_sim(gsim.cpu(), labels)
        if gt is not None and qt is not None:
            lsim = late_similarities(qt, gt)
            result["late"][cond] = metrics_from_sim(lsim.cpu(), labels)
            result[f"hybrid_top{topk}"][cond] = metrics_from_sim(
                mask_to_topk(gsim, lsim, topk).cpu(), labels
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--silhouette", action="store_true",
                        help="evaluate silhouette input (old preprocessing) instead of color input")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    splits = json.loads((ROOT / "data_color" / "splits.json").read_text())
    names = splits[args.split]
    rgb, alpha = load_color_icons(names)

    ckpt = torch.load(ROOT / args.ckpt, map_location=device)
    state = ckpt["model"]
    token_dim = int(state["token_proj.weight"].shape[0]) if "token_proj.weight" in state else None
    moe_experts = int(state["moe.router.2.weight"].shape[0]) if "moe.router.2.weight" in state else 0
    moe_rank = int(state["moe.experts.0.0.weight"].shape[0]) if "moe.experts.0.0.weight" in state else 32
    model = SmallIconCNN(token_dim=token_dim, moe_experts=moe_experts, moe_rank=moe_rank).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"ckpt={args.ckpt} token_dim={token_dim} split={args.split} gallery={len(names)} "
          f"input={'silhouette' if args.silhouette else 'color'}")

    if args.silhouette:
        res = evaluate_silhouette(model, alpha, device, topk=args.topk)
    else:
        res = evaluate_color(model, rgb, alpha, device, topk=args.topk)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
