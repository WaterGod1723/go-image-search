"""Ad-hoc robustness probe: evaluate the clean-trained model on distractor queries.

Not part of training. Shows how much accuracy drops when the query has an extra
overlay/occlusion, motivating local matching or distractor augmentation later.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from augment import FG_PALETTE, make_views
from evaluate import embed_images, load_masks, metrics_from_sim
from model import SmallIconCNN

ROOT = Path(__file__).resolve().parent


def add_extra_icon(images, train_masks, gen, device, size=22):
    out = images.clone()
    n = images.shape[0]
    idx = torch.randint(0, train_masks.shape[0], (n,), generator=gen)
    small = F.interpolate(train_masks[idx].to(device), size=(size, size), mode="bilinear", align_corners=False)
    # put the distractor near one of the four corners, like a badge/watermark
    corners = torch.randint(0, 4, (n,), generator=gen)
    jx = torch.randint(0, 7, (n,), generator=gen)
    jy = torch.randint(0, 7, (n,), generator=gen)
    xs = torch.where(corners % 2 == 0, jx, 64 - size - jx)
    ys = torch.where(corners < 2, jy, 64 - size - jy)
    color = FG_PALETTE.to(device)[torch.randint(0, len(FG_PALETTE), (n,), generator=gen)]
    for i in range(n):
        x, y = int(xs[i]), int(ys[i])
        a = small[i, 0]
        out[i, :, y:y + size, x:x + size] = a * color[i, :, None, None] + (1 - a) * out[i, :, y:y + size, x:x + size]
    return out


def add_occluder(images, gen, device, size=24):
    out = images.clone()
    n = images.shape[0]
    # random 24x24 opaque square somewhere over the central region
    cx = torch.randint(14, 50, (n,), generator=gen)
    cy = torch.randint(14, 50, (n,), generator=gen)
    color = torch.tensor([[0.55, 0.55, 0.55], [0.8, 0.2, 0.2], [0.2, 0.4, 0.8]], device=device)
    cidx = torch.randint(0, 3, (n,), generator=gen)
    for i in range(n):
        x0 = max(0, int(cx[i]) - size // 2)
        y0 = max(0, int(cy[i]) - size // 2)
        x1 = min(64, x0 + size)
        y1 = min(64, y0 + size)
        out[i, :, y0:y1, x0:x1] = color[cidx[i], :, None, None]
    return out


@torch.no_grad()
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    gallery_masks = load_masks(splits["test"])
    train_masks = load_masks(splits["train"])
    names = splits["test"]
    n = len(names)
    idx = torch.arange(n)

    model = SmallIconCNN().to(device)
    model.load_state_dict(torch.load(ROOT / "runs" / "small_cnn" / "best.pt", map_location=device)["model"])
    model.eval()

    gen = torch.Generator().manual_seed(0)
    gallery_imgs = make_views(gallery_masks, idx, gen, device, neutral=True, deterministic=True)[:n]
    g = embed_images(model, gallery_imgs, use_proj=True)

    gen = torch.Generator().manual_seed(1)
    sim_q = make_views(gallery_masks, idx, gen, device, neutral=False, clean_prob=0.0,
                       scale_range=(0.85, 1.10), max_shift=0.08)
    labels = torch.cat([torch.arange(n), torch.arange(n)])

    results = {}
    for cond, imgs in (
        ("sim_clean", sim_q),
        ("sim_extra_icon_badge", add_extra_icon(sim_q, train_masks, torch.Generator().manual_seed(2), device)),
        ("sim_occlusion_24px", add_occluder(sim_q, torch.Generator().manual_seed(3), device)),
    ):
        q = embed_images(model, imgs, use_proj=True)
        results[cond] = metrics_from_sim(q @ g.T, labels)
        print(cond, results[cond])

    out = ROOT / "runs" / "small_cnn" / "probe_distractors.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
