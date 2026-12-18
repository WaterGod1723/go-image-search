"""Visualize top-10 candidate errors on synthetic test screenshots."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from arch_common import load_encoder
from screen_attn import SpatialAttentionHead
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-ckpt",
                   default="runs/screen_attn_finetune_pos_all_bn8/encoder_best.pt")
    p.add_argument("--attn-ckpt",
                   default="runs/screen_attn_finetune_pos_all_bn8/head_best.pt")
    p.add_argument("--out", default="runs/top10_analysis/errors.png")
    p.add_argument("--indices", default="14,18,2,21,29,44,71")
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    head.eval()
    d = torch.load(ROOT / "data_rl_pos/test.pt", map_location="cpu",
                   weights_only=False)
    idx = [int(x) for x in args.indices.split(",")]
    shots = d["shots"][idx].float().div(255.0)
    labels = d["labels"][idx].long()
    x = shots.to(device)
    with torch.no_grad():
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        qz, attn = head(f)
    attn = attn.reshape(-1, 16, 16)
    gal = load_gallery_images("test")
    gz = F.normalize(enc(gal.to(device)), dim=-1).cpu()
    top = (qz.cpu() @ gz.T).topk(10, dim=1).indices
    m = json.loads((ROOT / "data/splits.json").read_text())
    c = json.loads((ROOT / "data_color/splits.json").read_text())
    names = m["test"] + c["test"]

    fig, axes = plt.subplots(len(idx), 4, figsize=(8.4, 2.2 * len(idx)))
    for row, j in enumerate(idx):
        img = shots[row].permute(1, 2, 0).numpy()
        heat = F.interpolate(attn[row][None, None], size=(128, 128),
                             mode="bilinear", align_corners=False)[0, 0].cpu()
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        overlay = 0.55 * img + 0.45 * plt.cm.inferno(heat)[..., :3]
        true = int(labels[row])
        wrong = int(top[row, 0])
        rank = int((top[row] == labels[row]).nonzero()[0].item() + 1)
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"query #{j}", fontsize=8)
        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title("attention overlay", fontsize=8)
        axes[row, 2].imshow(gal[true].permute(1, 2, 0).numpy())
        axes[row, 2].set_title(f"true: {names[true]}", fontsize=7)
        axes[row, 3].imshow(gal[wrong].permute(1, 2, 0).numpy())
        axes[row, 3].set_title(f"top1: {names[wrong]} (true rank {rank})", fontsize=7)
        for col in range(4):
            axes[row, col].axis("off")
    fig.tight_layout(pad=0.5)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
