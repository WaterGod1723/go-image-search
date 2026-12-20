"""Round 4 H2: occlusion-aware token helpers (visibility gating & trimmed MaxSim).

Shared by:
  - model.py     (optional visibility head lives inside SmallIconCNN)
  - train_mv.py  (--token-res 8 / --occ-mode {none,trim,gate})
  - evaluate_mv.py, eval_style_pressure.py, eval_cross_renderer.py
  - eval_occlusion_scan.py (occlusion size scan + token-occlusion AUC)

Design constants are frozen (see team/designs/round4_h2_occlusion.md):
  - CELL_THRESH = 0.25: an 8x8 pixel cell (of the 64x64 canvas) is labelled
    occluded when at least 25% of its pixels are covered by the distractor
    footprint.  The same rule defines visibility BCE labels, correspondence
    ignore mask and AUC ground truth.
  - TRIM_FRAC = 0.75: trimmed MaxSim keeps the best-matching 75% query tokens
    per (query, gallery) pair (k = round(0.75 * M) = 48 of 64).
  - Late interaction gate during training: v_j = 1 - sigmoid(vis_logit_j),
    detached (stop-grad), weighted MaxSim = sum_j v_j * best_j / sum_j v_j.
"""

import torch
import torch.nn.functional as F

CANVAS = 64
CELL_THRESH = 0.25
TRIM_FRAC = 0.75
GATE_DENOM_EPS = 1e-6


def pixel_mask_cell_coverage(mask_px, side=8):
    """Mean distractor footprint per cell of a side x side grid.

    mask_px: [N, 1, H, W] (or [N, H, W]) continuous/binary footprint in [0,1];
             H and W must be divisible by `side` (64px / 8 = 8px cells).
    Returns cov [N, side*side] in [0,1].
    """
    if mask_px.dim() == 3:
        mask_px = mask_px[:, None]
    n, c, h, w = mask_px.shape
    assert c == 1, f"expected single-channel mask, got shape {tuple(mask_px.shape)}"
    assert h % side == 0 and w % side == 0, f"mask {h}x{w} not divisible by side={side}"
    k = h // side
    cov = F.avg_pool2d(mask_px.float(), kernel_size=k, stride=k)
    return cov.flatten(1)


def pixel_mask_to_cells(mask_px, side=8, thresh=CELL_THRESH, return_coverage=False):
    """Pixel distractor footprint -> boolean cell occlusion mask [N, side*side].

    A cell is occluded when its footprint coverage >= thresh.  True means
    occluded / untrusted.  With return_coverage=True returns (occ, cov).
    """
    cov = pixel_mask_cell_coverage(mask_px, side=side)
    occ = cov >= float(thresh)
    if return_coverage:
        return occ, cov
    return occ


def balanced_bce_with_logits(logits, targets):
    """Class-balanced BCE for rare occlusion cells.

    Equally weights the mean BCE of positive and negative cells (0.5 each),
    so the rare positive cells are not drowned by the mostly-clean grid.
    Falls back to plain mean BCE if a batch has only one class.
    """
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    pos = targets > 0.5
    n_pos = pos.sum()
    n_neg = targets.numel() - n_pos
    if int(n_pos) == 0 or int(n_neg) == 0:
        return bce.mean()
    return 0.5 * bce[pos].mean() + 0.5 * bce[~pos].mean()


def trim_count(num_tokens, trim_frac=TRIM_FRAC):
    return max(1, int(round(float(trim_frac) * int(num_tokens))))
