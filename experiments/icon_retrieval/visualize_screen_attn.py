"""Visualize the learned attention heatmap on held-out test screenshots."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from arch_common import load_encoder
from screen_attn import SpatialAttentionHead

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data_rl_pos")
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--ckpt", default="runs/screen_attn_pos/attn_m0.0_best.pt")
    p.add_argument("--out", default="runs/screen_attn_pos/heatmaps.png")
    p.add_argument("--indices", default="0,7,19,35")
    p.add_argument("--n", type=int, default=4)
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    st = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    head.eval()

    d = torch.load(ROOT / args.data_dir / "test.pt", map_location="cpu",
                   weights_only=False)
    if args.indices:
        idx = [int(x) for x in args.indices.split(",") if x.strip()]
    else:
        idx = list(range(args.n))
    shots = d["shots"][idx].float().div(255.0)
    labels = d["labels"][idx].tolist()
    x = shots.to(device)
    with torch.no_grad():
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        _, attn = head(f)
    attn = attn.reshape(-1, 16, 16).cpu()
    shots = shots.cpu()

    fig, axes = plt.subplots(len(idx), 3, figsize=(6.2, 2.15 * len(idx)))
    for row, i in enumerate(idx):
        img = shots[row].permute(1, 2, 0).numpy()
        heat = F.interpolate(attn[row][None, None], size=(128, 128),
                             mode="bilinear", align_corners=False)[0, 0]
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        overlay = 0.55 * img + 0.45 * plt.cm.inferno(heat)[..., :3]
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"test #{i} (label {labels[row]})", fontsize=8)
        axes[row, 1].imshow(heat, cmap="inferno", vmin=0, vmax=1)
        axes[row, 1].set_title("attention 16x16", fontsize=8)
        axes[row, 2].imshow(np.clip(overlay, 0, 1))
        axes[row, 2].set_title("overlay", fontsize=8)
        for col in range(3):
            axes[row, col].axis("off")
    fig.tight_layout(pad=0.4)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
