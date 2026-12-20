"""Round 10 D1 CCAV: Candidate-Conditioned Aligned Verifier.

New, self-contained module (does NOT modify model.py / train_mv.py /
evaluate_mv.py defaults; those are imported read-only by the training/eval
scripts).

Components
----------
1. ``EPhi``: shared-weight FPN-lite encoder for 64x64 RGB queries and clean
   candidate renders (new parameters; independent of the frozen Phase-1
   retriever O).  Outputs per-cell L2-normalized
     - coarse ``C``: [B, Dc, 8, 8]   (Dc=64, 8px cells)
     - fine   ``F``: [B, Df, 16, 16] (Df=16, 4px cells)
   All normalization layers are GroupNorm (no BatchNorm): features of a clean
   candidate are identical in train/eval mode and safe to cache offline.
2. Differentiable similarity alignment, ``soft_procrustes_pairs`` /
   ``irls_procrustes`` / ``weighted_procrustes``:
     similarity transform T = (cos, sin, scale, tx, ty) mapping candidate grid
     coordinates x_g (normalized canvas coords [-1, 1]) to query frame:
         x_q = scale * R(theta) x_g + t,   R = [[cos, -sin], [sin, cos]]
     (same parameterization as ``augment.sample_geometry``; the gallery is the
     identity render, so for the true candidate T_gt == query geom).
     Weights: bidirectional softmax over coarse cosine similarity (tau=0.1)
     combined by a geometric mean, then 3 IRLS-like solves (1 initial + 2
     spatially gated refinements, beta=8.0).  Every step is differentiable.
3. ``warp_candidates``: F.affine_grid + F.grid_sample (via
   ``augment.inverse_affine``) warps the candidate fine map into the query
   frame and returns an analytic in-canvas validity mask.
4. ``VerifyHead``: small 2-layer 3x3 conv trunk (hidden 32, GroupNorm/SiLU)
   plus
     - occlusion head: 1x1 conv -> per-cell occlusion logit v_i (16x16).
       Convention follows the project's H2 ``vis_head``: v_i is trained with
       ``balanced_bce_with_logits(v_logits, occ_label)`` where occ_label=1
       means "occluded" (coverage >= 0.25 of a 4px cell), so
       sigma(v_i) = P(occluded) and visible weight u_i = 1 - sigma(v_i).
     - pooled feature: visibility-weighted + valid-mean pooled trunk (2*32)
       concatenated with 12 scalar statistics (cos means, worst-25% cosine,
       occlusion mass, unexplained mass, spatial dispersion / compactness,
       occlusion-residual overlap, warp coverage) -> MLP(76 -> 32 -> 1) ->
       scalar verification logit.  Last MLP layer is zero-initialized, so the
       initial score of every candidate is exactly 0 (uniform listwise CE).
5. ``PairVerifier``: bundles EPhi + alignment + warp + VerifyHead and exposes
   the batch interface ``pair_scores(Cq, Fq, Cg, Fg)`` (equivalent of
   score_pairs(q_item, cand_items) for B queries x K candidates).  Also
   ``save_verifier_ckpt`` / ``load_verifier_ckpt``.

Design constants / default hyperparameters are frozen in ``DEFAULT_CFG`` and
documented in ``team/designs/round10_d1_ccav.md``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import inverse_affine

COARSE_SIDE = 8
FINE_SIDE = 16
IMAGE_SIZE = 64
N_STATS = 12

DEFAULT_CFG = {
    "widths": [24, 48, 64, 64],
    "dc": 64,
    "df": 16,
    "groups": 8,
    "head_hidden": 32,
    "procrustes_tau": 0.1,
    "procrustes_iters": 3,
    "procrustes_beta": 8.0,
    "scale_min": 0.25,
    "scale_max": 4.0,
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cell_grid_coords(side, device=None, dtype=torch.float32):
    """Cell-center coordinates in normalized [-1, 1] canvas coords.

    Returns [side*side, 2] with (x, y) in row-major order (y outer, x inner),
    i.e. index = iy * side + ix, matching ``fmap.flatten(2)`` and
    ``token_correspondence_loss``'s grid convention (align_corners=False).
    """
    coords = torch.linspace(
        -1.0 + 1.0 / side, 1.0 - 1.0 / side, side, device=device, dtype=dtype
    )
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


def _conv_gn_silu(cin, cout, stride=1, groups=8, kernel_size=3, padding=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size, stride=stride, padding=padding, bias=False),
        nn.GroupNorm(groups, cout),
        nn.SiLU(inplace=True),
    )


# ---------------------------------------------------------------------------
# E_phi: shared-weight FPN-lite encoder (no BatchNorm)
# ---------------------------------------------------------------------------

class EPhi(nn.Module):
    """64x64 RGB -> coarse [B, dc, 8, 8] + fine [B, df, 16, 16], L2 per cell."""

    def __init__(self, widths=(24, 48, 64, 64), dc=64, df=16, groups=8):
        super().__init__()
        c1, c2, c3, c4 = [int(w) for w in widths]
        self.widths = (c1, c2, c3, c4)
        self.dc = int(dc)
        self.df = int(df)
        self.groups = int(groups)

        self.stem = _conv_gn_silu(3, c1, stride=2, groups=groups)          # 32x32
        self.stage1 = _conv_gn_silu(c1, c1, stride=1, groups=groups)       # 32x32
        self.stage2 = nn.Sequential(
            _conv_gn_silu(c1, c2, stride=2, groups=groups),
            _conv_gn_silu(c2, c2, stride=1, groups=groups),
        )                                                                  # 16x16
        self.stage3 = nn.Sequential(
            _conv_gn_silu(c2, c3, stride=2, groups=groups),
            _conv_gn_silu(c3, c3, stride=1, groups=groups),
        )                                                                  # 8x8
        self.stage4 = nn.Sequential(
            _conv_gn_silu(c3, c4, stride=2, groups=groups),
            _conv_gn_silu(c4, c4, stride=1, groups=groups),
        )                                                                  # 4x4

        # coarse FPN-lite: stage3 (8x8) + upsampled stage4 -> 8x8 x dc
        self.lat_c3 = nn.Conv2d(c3, self.dc, 1)
        self.lat_c4 = nn.Conv2d(c4, self.dc, 1)
        self.fuse_c = nn.Sequential(
            nn.Conv2d(self.dc, self.dc, 3, padding=1, bias=False),
            nn.GroupNorm(groups, self.dc),
            nn.SiLU(inplace=True),
        )
        # fine FPN-lite: stage2 (16x16) + upsampled stage3 -> 16x16 x df
        self.lat_f2 = nn.Conv2d(c2, self.df, 1)
        self.lat_f3 = nn.Conv2d(c3, self.df, 1)
        self.fuse_f = nn.Sequential(
            nn.Conv2d(self.df, self.df, 3, padding=1, bias=False),
            nn.GroupNorm(groups, self.df),
            nn.SiLU(inplace=True),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: [B, 3, 64, 64] in [0, 1]
        h = self.stem(x)
        h = self.stage1(h)
        f2 = self.stage2(h)                       # [B, c2, 16, 16]
        f3 = self.stage3(f2)                      # [B, c3, 8, 8]
        f4 = self.stage4(f3)                      # [B, c4, 4, 4]

        c = self.lat_c3(f3) + F.interpolate(
            self.lat_c4(f4), size=f3.shape[-2:], mode="nearest"
        )
        c = self.fuse_c(c)
        c = F.normalize(c, dim=1)                 # per-cell L2 norm

        f = self.lat_f2(f2) + F.interpolate(
            self.lat_f3(f3), size=f2.shape[-2:], mode="nearest"
        )
        f = self.fuse_f(f)
        f = F.normalize(f, dim=1)                 # per-cell L2 norm
        return c, f


# ---------------------------------------------------------------------------
# Differentiable alignment: weighted / IRLS / soft-procrustes
# ---------------------------------------------------------------------------

def weighted_procrustes(X, Y, W, eps=1e-8, scale_min=0.25, scale_max=4.0):
    """Closed-form weighted similarity Procrustes (differentiable).

    X: [M, 2] source (candidate) coordinates.
    Y: [M, 2] target (query) coordinates.
    W: [..., M, M] nonnegative weights; rows index target j (Y), columns index
       source i (X).

    Minimizes  sum_{j,i} W[...,j,i] * || Y_j - (s R(theta) X_i + t) ||^2
    with R = [[cos,-sin],[sin,cos]] and returns
    ``(cos, sin, scale, tx, ty)``, each of shape W.shape[:-2].
    Scale is clamped to [scale_min, scale_max] for numerical stability.
    """
    X = X.to(dtype=W.dtype, device=W.device)
    Y = Y.to(dtype=W.dtype, device=W.device)
    w_src = W.sum(dim=-2)                                  # [..., M] sum over target j
    w_tgt = W.sum(dim=-1)                                  # [..., M] sum over source i
    Z = w_src.sum(dim=-1).clamp_min(eps)                   # [...,]

    mu_x = (w_src.unsqueeze(-1) * X).sum(dim=-2) / Z.unsqueeze(-1)   # [..., 2]
    mu_y = (w_tgt.unsqueeze(-1) * Y).sum(dim=-2) / Z.unsqueeze(-1)   # [..., 2]
    xc = X - mu_x.unsqueeze(-2)                            # [..., M, 2]
    yc = Y - mu_y.unsqueeze(-2)                            # [..., M, 2]

    # C[...,a,b] = sum_{j,i} W[j,i] yc[j,a] xc[i,b]
    Wxc = (W.unsqueeze(-1) * xc.unsqueeze(-3)).sum(dim=-2)           # [..., M_j, 2]
    C = (yc.unsqueeze(-1) * Wxc.unsqueeze(-2)).sum(dim=-3)           # [..., 2, 2]

    tr = C[..., 0, 0] + C[..., 1, 1]
    ts = C[..., 1, 0] - C[..., 0, 1]
    norm = torch.sqrt(tr * tr + ts * ts + eps)
    cos = tr / norm
    sin = ts / norm

    SS = (w_src * (xc * xc).sum(dim=-1)).sum(dim=-1)       # [...,]
    scale = (norm / (SS + eps)).clamp(min=scale_min, max=scale_max)

    rx = cos * mu_x[..., 0] - sin * mu_x[..., 1]
    ry = sin * mu_x[..., 0] + cos * mu_x[..., 1]
    tx = mu_y[..., 0] - scale * rx
    ty = mu_y[..., 1] - scale * ry
    return cos, sin, scale, tx, ty


def irls_procrustes(X, Y, W, n_iters=3, beta=8.0, eps=1e-6,
                    scale_min=0.25, scale_max=4.0):
    """Iteratively reweighted Procrustes with spatial gating.

    X: [M, 2] source coords; Y: [M, 2] target coords; W: [..., Mj, Mi]
    initial correspondence weights (rows target j, cols source i).
    Each refinement multiplies W by ``exp(-beta * ||Y_j - T(X_i)||^2)`` and
    renormalizes per pair (Procrustes is homogeneous in W, so keeping the sum
    equal to 1 keeps scales well conditioned).  Used by ``soft_procrustes_pairs``
    and by the unit test for outlier robustness.
    """
    n_iters = max(1, int(n_iters))
    T = weighted_procrustes(X, Y, W, eps=eps,
                            scale_min=scale_min, scale_max=scale_max)
    x_i = X[:, 0].view(1, 1, 1, -1)
    y_i = X[:, 1].view(1, 1, 1, -1)
    x_j = Y[:, 0].view(1, 1, -1, 1)
    y_j = Y[:, 1].view(1, 1, -1, 1)
    for _ in range(n_iters - 1):
        c, s, sc, tx, ty = T
        # [..., 1, 1] so they broadcast against [1, 1, 1, M]
        c_ = c.unsqueeze(-1).unsqueeze(-1)
        s_ = s.unsqueeze(-1).unsqueeze(-1)
        sc_ = sc.unsqueeze(-1).unsqueeze(-1)
        tx_ = tx.unsqueeze(-1).unsqueeze(-1)
        ty_ = ty.unsqueeze(-1).unsqueeze(-1)
        tx_i = sc_ * (c_ * x_i - s_ * y_i) + tx_       # [..., 1, Mi]
        ty_i = sc_ * (s_ * x_i + c_ * y_i) + ty_
        d2 = (x_j - tx_i) ** 2 + (y_j - ty_i) ** 2     # [..., Mj, Mi]
        d2_min = d2.amin(dim=(-1, -2), keepdim=True).detach()
        gate = torch.exp(-beta * (d2 - d2_min))
        W = W * gate
        W = W / (W.sum(dim=(-1, -2), keepdim=True) + eps)
        T = weighted_procrustes(X, Y, W, eps=eps,
                                scale_min=scale_min, scale_max=scale_max)
    return T


def soft_procrustes_pairs(Cq, Cg, coords, tau=0.1, n_iters=3, beta=8.0,
                          scale_min=0.25, scale_max=4.0, eps=1e-6):
    """Soft-correspondence + IRLS Procrustes for B queries x K candidates.

    Cq: [B, Dc, M] per-cell L2-normalized coarse features (M=64).
    Cg: [B, K, Dc, M].
    coords: [M, 2] cell centers of both frames.
    Returns (cos, sin, scale, tx, ty) each [B, K], mapping candidate -> query.
    """
    S = torch.einsum("bdj,bkdi->bkji", Cq, Cg) / float(tau)     # [B,K,Mq,Mc]
    P_row = torch.softmax(S, dim=-1)
    P_col = torch.softmax(S, dim=-2)
    W = torch.sqrt(P_row * P_col + 1e-12)
    W = W / (W.sum(dim=(-1, -2), keepdim=True) + eps)
    return irls_procrustes(coords, coords, W, n_iters=n_iters, beta=beta,
                            eps=eps, scale_min=scale_min, scale_max=scale_max)


def warp_candidates(Fq, Fg, geom):
    """Warp candidate fine feature maps into the query frame.

    Fq: [B, Df, H, W] (query frame); Fg: [B, K, Df, H, W] (candidate frame).
    geom: tuple (cos, sin, scale, tx, ty) each [B, K] mapping candidate->query.
    Sampling grid uses ``augment.inverse_affine`` (same as augment's view
    rendering), so Fg_warp[b,k] at query cell j is Fg[b,k] sampled at
    T^{-1}(x_q^j).
    Returns (Fg_warp [B, K, Df, H, W], valid [B, K, H, W] in {0,1}, analytic
    in-canvas mask of the candidate frame).
    """
    c, s, sc, tx, ty = geom
    B, K = c.shape
    side = Fg.shape[-1]
    theta = inverse_affine(c.reshape(-1), s.reshape(-1), sc.reshape(-1),
                           tx.reshape(-1), ty.reshape(-1))
    Fg_flat = Fg.reshape(B * K, Fg.shape[2], Fg.shape[3], Fg.shape[4])
    grid = F.affine_grid(theta, size=(B * K, Fg.shape[2], side, side),
                         align_corners=False)
    warped = F.grid_sample(Fg_flat, grid, mode="bilinear",
                           padding_mode="zeros", align_corners=False)
    valid = ((grid[..., 0].abs() <= 1.0) & (grid[..., 1].abs() <= 1.0))
    valid = valid.to(dtype=warped.dtype).unsqueeze(1)      # [BK, 1, H, W]
    return (warped.reshape(B, K, Fg.shape[2], side, side),
            valid.reshape(B, K, side, side))


# ---------------------------------------------------------------------------
# verification head (occlusion latent + pooled score)
# ---------------------------------------------------------------------------

def _pool_stats(e, u_vis, occ, valid, coords):
    """12 interpretable/differentiable statistics per pair.

    e: [P, M] per-cell cosine between F_q and warped F_g (0 outside canvas).
    u_vis: [P, M] visibility weight 1 - sigmoid(occ logit).
    occ: [P, M] occlusion probability sigmoid(occ logit).
    valid: [P, M] analytic warp validity in {0, 1}.
    coords: [M, 2] cell centers (x, y) in normalized query coords.
    Returns torch.cat of 12 scalars [P, 12].
    """
    eps = 1e-6
    M = e.shape[1]
    valid = valid.to(dtype=e.dtype)
    x = coords[:, 0].to(dtype=e.dtype, device=e.device).view(1, -1)
    y = coords[:, 1].to(dtype=e.dtype, device=e.device).view(1, -1)

    sum_valid = valid.sum(dim=-1, keepdim=True) + eps
    uv = u_vis * valid
    sum_uv = uv.sum(dim=-1, keepdim=True) + eps
    e_valid = e * valid

    # 1/2/3: cosine means + worst quarter
    e_mean_valid = (e_valid.sum(dim=-1) / sum_valid.squeeze(-1))
    e_mean_vis = ((e_valid * u_vis).sum(dim=-1) / sum_uv.squeeze(-1))
    k_worst = max(1, M // 4)
    e_worst = torch.topk(e, k=k_worst, dim=-1, largest=False).values.mean(dim=-1)

    # 4-9: occlusion / visibility mass and unexplained mass
    occ_mass = occ.mean(dim=-1)
    occ_mass_valid = (occ * valid).sum(dim=-1) / sum_valid.squeeze(-1)
    vis_mass = u_vis.mean(dim=-1)
    valid_frac = valid.mean(dim=-1)
    unexpl_vis = (uv * (1.0 - e)).sum(dim=-1) / float(M)
    unexpl_valid = (valid * (1.0 - e)).sum(dim=-1) / float(M)

    # 10: occlusion spatial dispersion (compactness; lower = more compact)
    oz = occ.sum(dim=-1, keepdim=True) + eps
    ocx = (occ * x).sum(dim=-1, keepdim=True) / oz
    ocy = (occ * y).sum(dim=-1, keepdim=True) / oz
    occ_disp = (occ * ((x - ocx) ** 2 + (y - ocy) ** 2)).sum(dim=-1) / oz.squeeze(-1)

    # 11/12: residual (unexplained) dispersion and overlap with occlusion mass
    a = valid * torch.clamp(1.0 - e, min=0.0)
    az = a.sum(dim=-1, keepdim=True) + eps
    acx = (a * x).sum(dim=-1, keepdim=True) / az
    acy = (a * y).sum(dim=-1, keepdim=True) / az
    resid_disp = (a * ((x - acx) ** 2 + (y - acy) ** 2)).sum(dim=-1) / az.squeeze(-1)
    occ_resid_overlap = (occ * a).sum(dim=-1) / az.squeeze(-1)

    stats = torch.stack([
        e_mean_valid, e_mean_vis, e_worst,
        occ_mass, occ_mass_valid, vis_mass, valid_frac,
        unexpl_vis, unexpl_valid,
        occ_disp, resid_disp, occ_resid_overlap,
    ], dim=-1)
    return stats


class VerifyHead(nn.Module):
    """Per-pair fine-grid conv trunk + occlusion logit + pooled scalar logit."""

    def __init__(self, df=16, hidden=32, groups=8, n_conv_layers=2):
        super().__init__()
        self.df = int(df)
        self.hidden = int(hidden)
        self.groups = int(groups)
        self.n_conv_layers = int(n_conv_layers)
        in_ch = 3 * self.df + 2            # [F_q, F_g^T, |diff|, cos, valid]
        layers = []
        ch = in_ch
        for _ in range(self.n_conv_layers):
            layers.append(nn.Conv2d(ch, self.hidden, 3, padding=1, bias=False))
            layers.append(nn.GroupNorm(self.groups, self.hidden))
            layers.append(nn.SiLU(inplace=True))
            ch = self.hidden
        self.trunk = nn.Sequential(*layers)
        self.occ_conv = nn.Conv2d(self.hidden, 1, 1)
        self.pool_dim = 2 * self.hidden + N_STATS
        self.mlp = nn.Sequential(
            nn.Linear(self.pool_dim, self.hidden),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                nn.init.zeros_(m.bias)
        # start with zero scores (uniform listwise distribution, harmless)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, fq, fgw, valid, coords):
        """fq, fgw: [P, Df, H, W]; valid: [P, H, W]; coords: [M, 2].
        Returns (scores [P], occ_logits [P, M], stats [P, 12], vis_pool [P, 2H+12]).
        """
        P = fq.shape[0]
        diff = (fq - fgw).abs()
        e = (fq * fgw).sum(dim=1)                              # [P, H, W]
        x = torch.cat([
            fq, fgw, diff,
            e.unsqueeze(1),
            valid.unsqueeze(1),
        ], dim=1)                                              # [P, 3Df+2, H, W]
        z = self.trunk(x)                                      # [P, H, H, W]
        occ_logits_map = self.occ_conv(z)                      # [P, 1, H, W]
        occ_logits = occ_logits_map.flatten(1)                 # [P, M]
        occ = torch.sigmoid(occ_logits)
        u_vis = 1.0 - occ

        e_flat = e.flatten(1)                                  # [P, M]
        valid_flat = valid.reshape(P, -1)
        stats = _pool_stats(e_flat, u_vis, occ, valid_flat, coords)  # [P, 12]

        z_flat = z.flatten(2)                                  # [P, H, M]
        sum_valid = valid_flat.sum(dim=-1, keepdim=True) + 1e-6
        uv = u_vis * valid_flat
        sum_uv = uv.sum(dim=-1, keepdim=True) + 1e-6
        z_valid = (z_flat * valid_flat.unsqueeze(1)).sum(dim=-1) / sum_valid
        z_vis = (z_flat * uv.unsqueeze(1)).sum(dim=-1) / sum_uv
        pooled = torch.cat([z_valid, z_vis, stats], dim=-1)    # [P, 2H+12]
        scores = self.mlp(pooled).squeeze(-1)                  # [P]
        return scores, occ_logits, stats, pooled


# ---------------------------------------------------------------------------
# PairVerifier bundle
# ---------------------------------------------------------------------------

class PairVerifier(nn.Module):
    """EPhi encoder + differentiable alignment + VerifyHead."""

    def __init__(self, widths=DEFAULT_CFG["widths"], dc=DEFAULT_CFG["dc"],
                 df=DEFAULT_CFG["df"], groups=DEFAULT_CFG["groups"],
                 head_hidden=DEFAULT_CFG["head_hidden"],
                 procrustes_tau=DEFAULT_CFG["procrustes_tau"],
                 procrustes_iters=DEFAULT_CFG["procrustes_iters"],
                 procrustes_beta=DEFAULT_CFG["procrustes_beta"],
                 scale_min=DEFAULT_CFG["scale_min"],
                 scale_max=DEFAULT_CFG["scale_max"]):
        super().__init__()
        self.cfg = {
            "widths": [int(w) for w in widths],
            "dc": int(dc),
            "df": int(df),
            "groups": int(groups),
            "head_hidden": int(head_hidden),
            "procrustes_tau": float(procrustes_tau),
            "procrustes_iters": int(procrustes_iters),
            "procrustes_beta": float(procrustes_beta),
            "scale_min": float(scale_min),
            "scale_max": float(scale_max),
        }
        self.encoder = EPhi(widths=widths, dc=dc, df=df, groups=groups)
        self.head = VerifyHead(df=df, hidden=head_hidden, groups=groups)
        self.coarse_side = COARSE_SIDE
        self.fine_side = FINE_SIDE

    def encode(self, images):
        """images: [B, 3, 64, 64] -> (C [B, Dc, 8, 8], F [B, Df, 16, 16])."""
        return self.encoder(images)

    def pair_scores(self, Cq, Fq, Cg, Fg, return_aux=False):
        """Batched pair verification interface.

        Cq: [B, Dc, 8, 8]; Fq: [B, Df, 16, 16]   query coarse/fine features.
        Cg: [B, K, Dc, 8, 8]; Fg: [B, K, Df, 16, 16]  candidate features.
        Returns scores [B, K] or, with return_aux=True, a dict with keys
        scores [B,K], geom (cos,sin,scale,tx,ty each [B,K]),
        occ_logits [B,K,256], valid [B,K,16,16], stats [B,K,12].
        """
        cfg = self.cfg
        B_ = Cq.shape[0]
        K_ = Cg.shape[1]
        device = Cq.device

        coords_c = cell_grid_coords(self.coarse_side, device=device)
        Cq_flat = Cq.flatten(2)                                # [B, Dc, 64]
        Cg_flat = Cg.reshape(B_, K_, Cg.shape[2], -1)          # [B, K, Dc, 64]
        T = soft_procrustes_pairs(
            Cq_flat, Cg_flat, coords_c,
            tau=cfg["procrustes_tau"], n_iters=cfg["procrustes_iters"],
            beta=cfg["procrustes_beta"],
            scale_min=cfg["scale_min"], scale_max=cfg["scale_max"],
        )
        Fg_warp, valid = warp_candidates(Fq, Fg, T)            # [B,K,Df,16,16], [B,K,16,16]

        P = B_ * K_
        fq_exp = Fq[:, None].expand(B_, K_, Fq.shape[1], Fq.shape[2], Fq.shape[3])
        fq_exp = fq_exp.reshape(P, Fq.shape[1], Fq.shape[2], Fq.shape[3])
        fgw_flat = Fg_warp.reshape(P, Fg.shape[2], Fg.shape[3], Fg.shape[4])
        valid_flat = valid.reshape(P, valid.shape[2], valid.shape[3])
        coords_f = cell_grid_coords(self.fine_side, device=device)

        score_flat, occ_flat, stats, _ = self.head(fq_exp, fgw_flat, valid_flat, coords_f)
        scores = score_flat.reshape(B_, K_)
        if not return_aux:
            return scores
        return {
            "scores": scores,
            "geom": T,
            "occ_logits": occ_flat.reshape(B_, K_, -1),
            "valid": valid,
            "stats": stats.reshape(B_, K_, -1),
        }

    # alias for clarity / task wording
    def score_pairs(self, q_feats, cand_feats):
        """q_feats=(Cq,Fq); cand_feats=(Cg,Fg) -> scores [B,K]."""
        return self.pair_scores(q_feats[0], q_feats[1], cand_feats[0], cand_feats[1])


def save_verifier_ckpt(path, model, extra=None):
    blob = {"model": model.state_dict(), "cfg": dict(model.cfg)}
    if extra:
        blob.update(extra)
    torch.save(blob, path)
    return path


def load_verifier_ckpt(path, device=None):
    """Load a PairVerifier checkpoint written by save/train scripts."""
    ckpt = torch.load(path, map_location=device if device is not None else "cpu")
    cfg = ckpt.get("cfg") or dict(DEFAULT_CFG)
    kwargs = {k: cfg[k] for k in DEFAULT_CFG if k in cfg}
    model = PairVerifier(**kwargs)
    model.load_state_dict(ckpt["model"])
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, ckpt
