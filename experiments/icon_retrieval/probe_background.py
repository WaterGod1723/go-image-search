"""Probe: sensitivity to background colors, including out-of-distribution ones."""

import json
from pathlib import Path

import torch

from augment import BG_PALETTE, FG_PALETTE, _luminance, make_views, sample_contrast_fg
from evaluate import load_masks, metrics_from_sim
from evaluate_mv import extract, late_similarities, mask_to_topk
from model import SmallIconCNN

ROOT = Path(__file__).resolve().parent

# dark theme backgrounds + light foregrounds (opposite polarity to training)
DARK_BG = torch.tensor([
    [0.07, 0.09, 0.15], [0.12, 0.16, 0.23], [0.18, 0.18, 0.20],
    [0.05, 0.20, 0.16], [0.20, 0.10, 0.15], [0.10, 0.15, 0.25],
])
LIGHT_FG = torch.tensor([
    [1.00, 1.00, 1.00], [0.90, 0.93, 1.00], [0.95, 0.95, 0.95],
    [1.00, 0.95, 0.80], [0.85, 0.95, 1.00], [0.93, 0.90, 1.00],
])


@torch.no_grad()
def run_model(ckpt_path, gallery_imgs, conds, labels, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    token_dim = 128 if any(k.startswith("token_proj.") for k in state) else None
    model = SmallIconCNN(token_dim=token_dim).to(device)
    model.load_state_dict(state)
    model.eval()
    gz, gt = extract(model, gallery_imgs)
    res = {}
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
    n = len(splits["test"])
    idx = torch.arange(n)
    labels = torch.cat([torch.arange(n), torch.arange(n)])

    gallery = make_views(test_masks, idx, torch.Generator().manual_seed(0), device,
                         neutral=True, deterministic=True)[:n]
    geom_kw = dict(neutral=False, clean_prob=0.0, scale_range=(0.85, 1.10), max_shift=0.08)

    rand_gen = torch.Generator().manual_seed(123)
    random_bg = torch.rand(64, 3, generator=rand_gen)
    pastel_bg = 0.80 + 0.20 * torch.rand(32, 3, generator=torch.Generator().manual_seed(124))
    light_gray = torch.linspace(0.80, 1.0, 16)[:, None].expand(-1, 3)
    # arbitrary RGB background with matching high-contrast foreground (paired
    # per sample: light fg on dark bg, dark fg on light bg)
    matched_fg = sample_contrast_fg(random_bg, torch.Generator().manual_seed(125), device)
    gray_bg = torch.linspace(0.02, 0.98, 32)[:, None].expand(-1, 3)
    gray_fg = sample_contrast_fg(gray_bg, torch.Generator().manual_seed(126), device)
    gray_fg = _luminance(gray_fg)[:, None].expand(-1, 3)
    conds = {
        "sim_standard": make_views(test_masks, idx, torch.Generator().manual_seed(1), device, **geom_kw),
        "bg_pastel_unseen": make_views(test_masks, idx, torch.Generator().manual_seed(200), device,
                                      bg_palette=pastel_bg, fg_palette=FG_PALETTE, **geom_kw),
        "bg_light_gray": make_views(test_masks, idx, torch.Generator().manual_seed(204), device,
                                    bg_palette=light_gray, fg_palette=FG_PALETTE, **geom_kw),
        "bg_random_dark_fg": make_views(test_masks, idx, torch.Generator().manual_seed(201), device,
                                        bg_palette=random_bg, fg_palette=FG_PALETTE, **geom_kw),
        "bg_random_light_fg": make_views(test_masks, idx, torch.Generator().manual_seed(202), device,
                                         bg_palette=random_bg, fg_palette=LIGHT_FG, **geom_kw),
        "bg_dark_theme": make_views(test_masks, idx, torch.Generator().manual_seed(203), device,
                                    bg_palette=DARK_BG, fg_palette=LIGHT_FG, **geom_kw),
        "bg_black_white_fg": make_views(test_masks, idx, torch.Generator().manual_seed(205), device,
                                        bg_palette=torch.zeros(1, 3), fg_palette=torch.ones(1, 3), **geom_kw),
        "bg_random_matched": make_views(test_masks, idx, torch.Generator().manual_seed(206), device,
                                        bg_palette=random_bg, fg_palette=matched_fg,
                                        paired_palette=True, **geom_kw),
        "bg_gray_matched": make_views(test_masks, idx, torch.Generator().manual_seed(207), device,
                                      bg_palette=gray_bg, fg_palette=gray_fg,
                                      paired_palette=True, **geom_kw),
        "bg_broad_random": make_views(test_masks, idx, torch.Generator().manual_seed(208), device,
                                      color_mode="broad", **geom_kw),
    }

    all_res = {}
    for name, ckpt in [
        ("global_clean", "runs/small_cnn/best.pt"),
        ("global_aug", "runs/global_aug/best.pt"),
        ("late_corr", "runs/late_corr/best.pt"),
        ("global_aug_broad", "runs/global_aug_broad/best.pt"),
        ("late_corr_broad", "runs/late_corr_broad/best.pt"),
    ]:
        all_res[name] = run_model(ROOT / ckpt, gallery, conds, labels, device)
        print(name, flush=True)
        for cond, r in all_res[name].items():
            for k in ("global", "late", "hybrid_top50"):
                if k in r:
                    print(f"  {cond:20s} {k:12s} R@1={r[k]['recall@1']:.3f} R@5={r[k]['recall@5']:.3f}")

    (ROOT / "runs" / "background_eval.json").write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
