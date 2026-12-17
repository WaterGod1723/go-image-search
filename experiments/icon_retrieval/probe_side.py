"""Probe: extra icon placed so it does NOT overlap the main icon pixels."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from augment import CANVAS, FG_PALETTE, make_views
from evaluate import load_masks, metrics_from_sim
from evaluate_mv import extract, late_similarities, mask_to_topk
from model import SmallIconCNN

ROOT = Path(__file__).resolve().parent


def add_side_icon(images, train_masks, gen, device, exclude_indices=None):
    """Place a random 14-22px icon without overlapping any main-icon pixels.

    exclude_indices (optional, length = number of images): a mask index that
    must not be used for image i (e.g. don't use the query icon itself when the
    distractor pool is the test set).
    """
    out = images.clone()
    n = images.shape[0]
    bg = images[:, :, 0, 0][:, :, None, None]  # corner is always background
    icon_mask = (images - bg).abs().sum(dim=1) > 0.05
    palette = FG_PALETTE.to(device)
    for i in range(n):
        size = int(torch.randint(14, 23, (1,), generator=gen).item())
        midx = int(torch.randint(0, train_masks.shape[0], (1,), generator=gen).item())
        if exclude_indices is not None:
            excluded = int(exclude_indices[i])
            for _ in range(10):
                if midx != excluded:
                    break
                midx = int(torch.randint(0, train_masks.shape[0], (1,), generator=gen).item())
        small = F.interpolate(train_masks[midx][None].to(device), size=(size, size),
                              mode="bilinear", align_corners=False)[0, 0]
        placed = False
        x0 = y0 = 0
        for _ in range(80):
            x0 = int(torch.randint(0, CANVAS - size + 1, (1,), generator=gen).item())
            y0 = int(torch.randint(0, CANVAS - size + 1, (1,), generator=gen).item())
            region = icon_mask[i, y0:y0 + size, x0:x0 + size]
            overlap = (region & (small > 0.05)).sum().item()
            if overlap == 0:
                placed = True
                break
        if not placed:
            # fall back to a corner; still record (rare)
            x0 = y0 = 1
        color = palette[int(torch.randint(0, len(FG_PALETTE), (1,), generator=gen).item())]
        crop = out[i, :, y0:y0 + size, x0:x0 + size]
        out[i, :, y0:y0 + size, x0:x0 + size] = small * color[:, None, None] + (1 - small) * crop
    return out


@torch.no_grad()
def run_model(ckpt_path, gallery_masks, conds, labels, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    token_dim = 128 if any(k.startswith("token_proj.") for k in state) else None
    model = SmallIconCNN(token_dim=token_dim).to(device)
    model.load_state_dict(state)
    model.eval()
    n = gallery_masks.shape[0]
    idx = torch.arange(n)
    gallery = make_views(gallery_masks, idx, torch.Generator().manual_seed(0), device,
                         neutral=True, deterministic=True)[:n]
    gz, gt = extract(model, gallery)
    res = {"token_dim": token_dim}
    for cond, imgs in conds.items():
        qz, qt = extract(model, imgs)
        gsim = qz @ gz.T
        res[cond] = {"global": metrics_from_sim(gsim.cpu(), labels)}
        if gt is not None and qt is not None:
            lsim = late_similarities(qt, gt)
            res[cond]["late"] = metrics_from_sim(lsim.cpu(), labels)
            res[cond]["hybrid_top50"] = metrics_from_sim(mask_to_topk(gsim, lsim, 50).cpu(), labels)
    return res


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    test_masks = load_masks(splits["test"])
    train_masks = load_masks(splits["train"])
    n = len(splits["test"])
    idx = torch.arange(n)
    labels = torch.cat([torch.arange(n), torch.arange(n)])

    sim_q = make_views(test_masks, idx, torch.Generator().manual_seed(1), device,
                       neutral=False, clean_prob=0.0, scale_range=(0.85, 1.10), max_shift=0.08)
    side_q = add_side_icon(sim_q, train_masks, torch.Generator().manual_seed(11), device)
    # unseen distractors: drawn from test icons (never used in training), never the query icon itself
    exclude = torch.arange(n).repeat(2)
    side_q_unseen = add_side_icon(sim_q, test_masks, torch.Generator().manual_seed(12), device,
                                  exclude_indices=exclude)
    conds = {"sim": sim_q, "sim_side_icon": side_q, "sim_side_icon_unseen": side_q_unseen}

    all_res = {}
    for name, ckpt in [
        ("global_clean", "runs/small_cnn/best.pt"),
        ("global_aug", "runs/global_aug/best.pt"),
        ("late_corr", "runs/late_corr/best.pt"),
        ("global_aug_broad", "runs/global_aug_broad/best.pt"),
        ("late_corr_broad", "runs/late_corr_broad/best.pt"),
    ]:
        all_res[name] = run_model(ROOT / ckpt, test_masks, conds, labels, device)
        print(name, json.dumps(all_res[name], indent=2), flush=True)

    (ROOT / "runs" / "side_distractor_eval.json").write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
