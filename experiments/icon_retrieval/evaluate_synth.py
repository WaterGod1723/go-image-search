"""End-to-end evaluation of learned screenshot extraction on synthetic val."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import load_masks
from evaluate_color import load_color_icons
from icon_utils import composite_tensor
from saliency import SaliencyNet, predict_mask, mask_to_clean_crop
from evaluate_user import load_icon_model, encode, search_all
from web_app import preprocess_file

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--saliency-ckpt", default="runs/saliency_v2/best.pt")
    parser.add_argument("--data", default="data_screens_v2")
    parser.add_argument("--max-n", type=int, default=400)
    parser.add_argument("--out", default="runs/saliency/eval_synth.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    mono_s = json.loads((ROOT / "data" / "splits.json").read_text())
    color_s = json.loads((ROOT / "data_color" / "splits.json").read_text())
    # Gallery order matches the synthetic val names: unique icons only.
    gal_names = list(mono_s["val"]) + list(color_s["val"])
    mono_masks = load_masks(mono_s["val"])
    col_rgb, col_a = load_color_icons(color_s["val"])
    gallery = []
    for i in range(mono_masks.shape[0]):
        m = mono_masks[i]
        rgb = m * torch.tensor([0.07, 0.09, 0.15])[:, None, None] + (1 - m) * 1.0
        gallery.append(rgb)
    for i in range(col_rgb.shape[0]):
        gallery.append(composite_tensor(col_rgb[i].permute(1, 2, 0).numpy(), col_a[i, 0].numpy(), bg=[1., 1., 1.]))
    name_to_idx = {n: i for i, n in enumerate(gal_names)}

    data = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    # select first max_n
    n = min(args.max_n, data["shots"].shape[0])
    shots = data["shots"][:n]
    names = data["names"][:n]

    model, _ = load_icon_model(ROOT / args.ckpt, device)
    sal = SaliencyNet().to(device)
    st = torch.load(ROOT / args.saliency_ckpt, map_location=device)
    sal.load_state_dict(st["model"]); sal.eval()

    with torch.no_grad():
        gz, gt = encode(model, gallery, device)
    topk = 50
    correct1 = correct5 = 0
    rows = []
    for i in range(n):
        shot = shots[i].float().div(255)
        im = Image.fromarray((shot.permute(1, 2, 0).numpy() * 255).astype("uint8"))
        mask = predict_mask(sal, shot, device)
        try:
            t = mask_to_clean_crop(im, mask)
        except Exception:
            # empty prediction: evaluate the full screenshot as fallback
            t = shot
        qz, qt = encode(model, [t], device)
        gs = (qz @ gz.T)[0]
        top = gs.topk(min(topk, len(gallery))).indices
        cand = gt[top]
        sim = torch.einsum("qd,cnd->cqn", qt[0], cand).max(dim=-1).values.mean(dim=-1)
        order = top[sim.argsort(descending=True)]
        gi = name_to_idx.get(names[i])
        rank = (order.tolist().index(gi) + 1) if gi is not None and gi in order.tolist() else None
        correct1 += int(rank == 1); correct5 += int(rank is not None and rank <= 5)
        if i < 20 or rank != 1:
            rows.append({"name": names[i], "domain": int(data["domains"][i]), "rank": rank})
    print(f"synthetic val n={n} top1={correct1/n:.3f} top5={correct5/n:.3f}")
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / args.out).write_text(json.dumps({"n": n, "top1": correct1 / n, "top5": correct5 / n, "rows": rows[:80]}, indent=2))


if __name__ == "__main__":
    main()
