"""Round 13 S1 Phase 1: SearchVerifier (frozen ShapeHead + single-warp template
alignment + EPhi + 54-channel occlusion-aware VerifyHead).

Pre-registered design: team/designs/round13_s1_phase1.md (all defaults frozen).

Pipeline for B queries x K candidate icons:
  1. Frozen ShapeHead (Round 11 P0a ``runs/round11_s1_p0_asv/shape_head/last.pt``,
     epoch 30; parameters are never updated, no gradients) maps every query
     RGB [B,3,64,64] to 32x32 soft probability maps:
         a_vis32 = sigmoid(alpha_logit)   foreground & visible
         o32     = sigmoid(occ_logit)     occluded / distractor
         w32     = 1 - o32
     and their 16x16 avg-pooled versions a16/w16/occ_q16.
  2. Deterministic template alignment (``torch.no_grad()``, stop-gradient):
     for every (query, candidate) pair run the Round 12 frozen single-affine
     warp search ``16+refine``:
         side16 discrete 648 hypotheses (single warp incl tx/ty) ->
         32x32 8-step ``refine_transform`` (lr theta 0.02 rad, log_s 0.01,
         t 0.01; scale in [0.25, 4.0]).
     Query maps = ShapeHead predictions; candidate templates = alpha bank
     from data/icons masks (alpha64 -> alpha32 -> alpha16 avg-pooled).
     Returns T_hat = (cos, sin, scale, tx, ty) mapping candidate -> query,
     exactly like ``search_alignment`` / ``pair_verifier``.
  3. ``EPhi`` (Round 10 structure, fresh init, GroupNorm, no BatchNorm) encodes
     query images and clean candidate renders -> C [.,dc,8,8], F [.,df,16,16].
     Candidate clean features are cached offline (C_table / F_table, refreshed
     every epoch in training, alpha=1.0, same as D1).
  4. ``warp_candidates`` warps candidate fine maps F_g into the query frame
     using T_hat -> F_g^T / valid (16x16).
  5. ``SearchVerifyHead``: D1 VerifyHead with 4 extra input channels:
         [F_q(16), F_g^T(16), |F_q - F_g^T|(16), e(1), valid(1),
          a_q16(1), cand_alpha_warp16(1), |a_q16 - cand_alpha_warp16|(1),
          occ_q16(1)]  -> 54 channels, 16x16.
     where a_q16 = avg_pool2d(a_vis32, 2),
           cand_alpha_warp16 = warp_alpha(alpha16[cand], T_hat) (16x16 single
           affine warp, same parameterization as warped_alpha),
           occ_q16 = avg_pool2d(o32, 2).
     The occlusion head convention is unchanged from D1/H2:
         sigma(v_i) = P(occluded), balanced BCE label = 16x16 cells with
         coverage >= 0.25 of the true occluder block (sim_extra label = 0).

This module is new; it does NOT modify pair_verifier.py / shape_head.py /
search_alignment.py / train/eval scripts of earlier rounds.
"""

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pair_verifier import EPhi, N_STATS, _pool_stats, cell_grid_coords, warp_candidates
from search_alignment import (
    REFINE_CFG,
    discrete_search_bank,
    make_hypotheses,
    refine_transform,
    warp_alpha,
)
from shape_head import ShapeHead

ROOT = Path(__file__).resolve().parent

# pre-registered search configs: name -> (discrete_side, refine_flag)
SEARCH_CONFIGS = {
    "16": (16, False),
    "16+refine": (16, True),
    "32_discrete": (32, False),
    "32": (32, True),
}

EXTRA_IN_CH = 4  # a_q16, cand_alpha_warp16, |diff|, occ_q16

DEFAULT_CFG = {
    "widths": [24, 48, 64, 64],
    "dc": 64,
    "df": 16,
    "groups": 8,
    "head_hidden": 32,
    "extra_in_ch": EXTRA_IN_CH,
    "search_config": "16+refine",
    "search_n_theta": 24,
    "warp_mode": "single",
}

COARSE_SIDE = 8
FINE_SIDE = 16


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_params(model, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def param_breakdown(model):
    """Exact parameter counts of the SearchVerifier components."""
    enc = sum(p.numel() for p in model.encoder.parameters())
    head = sum(p.numel() for p in model.head.parameters())
    shape_total = sum(p.numel() for p in model.shape_head.parameters())
    shape_trainable = sum(p.numel() for p in model.shape_head.parameters()
                          if p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "encoder": int(enc),
        "head": int(head),
        "trainable": int(trainable),
        "shape_head_total": int(shape_total),
        "shape_head_trainable": int(shape_trainable),
        "shape_head_frozen": bool(shape_trainable == 0),
        "total_all_params": int(total),
    }


class SearchVerifyHead(nn.Module):
    """Per-pair fine-grid conv trunk + occlusion logit + pooled scalar logit.

    Same structure/initialization as ``pair_verifier.VerifyHead`` with
    ``in_ch = 3*df + 2 + extra_ch = 54`` (df=16, extra_ch=4): 4 extra 16x16
    alpha/occlusion channels appended after [Fq, Fgw, |diff|, e, valid].
    """

    def __init__(self, df=16, hidden=32, groups=8, n_conv_layers=2,
                 extra_ch=EXTRA_IN_CH):
        super().__init__()
        self.df = int(df)
        self.hidden = int(hidden)
        self.groups = int(groups)
        self.n_conv_layers = int(n_conv_layers)
        self.extra_ch = int(extra_ch)
        self.in_ch = 3 * self.df + 2 + self.extra_ch
        layers = []
        ch = self.in_ch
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
        import math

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

    def forward(self, fq, fgw, valid, extra, coords):
        """fq, fgw: [P, Df, H, W]; valid: [P, H, W]; extra: [P, extra_ch, H, W];
        coords: [M, 2].  Returns (scores [P], occ_logits [P, M], stats [P, 12],
        pooled [P, 2H+12]).
        """
        P = fq.shape[0]
        diff = (fq - fgw).abs()
        e = (fq * fgw).sum(dim=1)                              # [P, H, W]
        x = torch.cat([
            fq, fgw, diff,
            e.unsqueeze(1),
            valid.unsqueeze(1),
            extra,
        ], dim=1)                                              # [P, 3Df+2+extra, H, W]
        z = self.trunk(x)                                      # [P, hidden, H, W]
        occ_logits_map = self.occ_conv(z)                      # [P, 1, H, W]
        occ_logits = occ_logits_map.flatten(1)                 # [P, M]
        occ = torch.sigmoid(occ_logits)
        u_vis = 1.0 - occ

        e_flat = e.flatten(1)                                  # [P, M]
        valid_flat = valid.reshape(P, -1)
        stats = _pool_stats(e_flat, u_vis, occ, valid_flat, coords)  # [P, 12]

        z_flat = z.flatten(2)                                  # [P, hidden, M]
        sum_valid = valid_flat.sum(dim=-1, keepdim=True) + 1e-6
        uv = u_vis * valid_flat
        sum_uv = uv.sum(dim=-1, keepdim=True) + 1e-6
        z_valid = (z_flat * valid_flat.unsqueeze(1)).sum(dim=-1) / sum_valid
        z_vis = (z_flat * uv.unsqueeze(1)).sum(dim=-1) / sum_uv
        pooled = torch.cat([z_valid, z_vis, stats], dim=-1)    # [P, 2H+12]
        scores = self.mlp(pooled).squeeze(-1)                  # [P]
        return scores, occ_logits, stats, pooled


class SearchVerifier(nn.Module):
    """Frozen ShapeHead + deterministic single-warp alignment + EPhi + SearchVerifyHead."""

    def __init__(self, widths=DEFAULT_CFG["widths"], dc=DEFAULT_CFG["dc"],
                 df=DEFAULT_CFG["df"], groups=DEFAULT_CFG["groups"],
                 head_hidden=DEFAULT_CFG["head_hidden"],
                 extra_in_ch=DEFAULT_CFG["extra_in_ch"],
                 search_config=DEFAULT_CFG["search_config"],
                 search_n_theta=DEFAULT_CFG["search_n_theta"]):
        super().__init__()
        if search_config not in SEARCH_CONFIGS:
            raise ValueError("unknown search_config: %r (have %s)"
                             % (search_config, sorted(SEARCH_CONFIGS)))
        self.cfg = {
            "widths": [int(w) for w in widths],
            "dc": int(dc),
            "df": int(df),
            "groups": int(groups),
            "head_hidden": int(head_hidden),
            "extra_in_ch": int(extra_in_ch),
            "search_config": str(search_config),
            "search_n_theta": int(search_n_theta),
            "warp_mode": "single",
        }
        self.encoder = EPhi(widths=widths, dc=dc, df=df, groups=groups)
        self.head = SearchVerifyHead(df=df, hidden=head_hidden, groups=groups,
                                     extra_ch=extra_in_ch)
        self.shape_head = ShapeHead()
        self.shape_ckpt_path = None
        self.shape_ckpt_sha256 = None
        self.shape_ckpt_epoch = None
        self.shape_loaded = False
        self._freeze_shape_head()
        self.coarse_side = COARSE_SIDE
        self.fine_side = FINE_SIDE

    # ------------------------------------------------------------------ shape
    def _freeze_shape_head(self):
        for p in self.shape_head.parameters():
            p.requires_grad_(False)
        self.shape_head.eval()

    def train(self, mode=True):
        """Keep the frozen ShapeHead in eval() even when the module is trained."""
        super().train(mode)
        if hasattr(self, "shape_head"):
            self.shape_head.eval()
        return self

    def load_shape_head_from_ckpt(self, path, device=None, verify_sha=None):
        """Load the frozen Round 11 P0a ShapeHead checkpoint (no retraining)."""
        p = Path(str(path))
        if not p.is_absolute() and not p.exists():
            cand = ROOT / str(path)
            if cand.exists():
                p = cand
        if not p.exists():
            raise FileNotFoundError("shape checkpoint not found: %s" % str(path))
        ckpt = torch.load(str(p), map_location="cpu")
        cfg = ckpt.get("cfg") or {}
        hidden = cfg.get("hidden", [16, 24, 24])
        groups = int(cfg.get("groups", 8))
        if list(hidden) != list(self.shape_head.hidden) or groups != int(self.shape_head.groups):
            raise ValueError("shape ckpt architecture mismatch: %s vs %s"
                             % (cfg, self.shape_head.cfg))
        self.shape_head.load_state_dict(ckpt["model"])
        if device is not None:
            self.shape_head.to(device)
        self._freeze_shape_head()
        sha = sha256_file(p)
        if verify_sha is not None and str(verify_sha) != sha:
            raise RuntimeError("shape ckpt sha256 mismatch: expected %s got %s"
                               % (verify_sha, sha))
        self.shape_ckpt_path = str(path)
        self.shape_ckpt_sha256 = sha
        self.shape_ckpt_epoch = ckpt.get("epoch")
        self.shape_loaded = True
        return sha

    def trainable_parameters(self):
        """EPhi + SearchVerifyHead parameters only (ShapeHead is frozen)."""
        params = list(self.encoder.parameters()) + list(self.head.parameters())
        for p in self.shape_head.parameters():
            if p.requires_grad:
                raise RuntimeError("ShapeHead parameter is not frozen")
        return params

    # ------------------------------------------------------------------ utils
    def _device(self):
        return next(self.encoder.parameters()).device

    def encode(self, images):
        """images [B,3,64,64] -> (C [B,Dc,8,8], F [B,Df,16,16])."""
        return self.encoder(images)

    @torch.no_grad()
    def query_maps(self, query_imgs, batch_size=128):
        """Frozen ShapeHead soft maps for query images (no grad, detached)."""
        if not self.shape_loaded:
            raise RuntimeError("ShapeHead checkpoint not loaded "
                               "(call load_shape_head_from_ckpt or load_search_ckpt)")
        self.shape_head.eval()
        n = int(query_imgs.shape[0])
        al, ol = [], []
        for s in range(0, n, int(batch_size)):
            a, o = self.shape_head(query_imgs[s:s + int(batch_size)])
            al.append(a)
            ol.append(o)
        a32 = torch.sigmoid(torch.cat(al, 0))
        o32 = torch.sigmoid(torch.cat(ol, 0))
        w32 = 1.0 - o32
        return {
            "a32": a32,
            "o32": o32,
            "w32": w32,
            "a16": F.avg_pool2d(a32, 2),
            "w16": F.avg_pool2d(w32, 2),
            "occ_q16": F.avg_pool2d(o32, 2),
        }

    # -------------------------------------------------------------- alignment
    @torch.no_grad()
    def align_pairs(self, maps, cand_ids, alpha_bank, hyps=None,
                    search_config=None):
        """Deterministic single-warp template alignment for B queries x K cands.

        maps: dict from ``query_maps`` with tensors [B,1,S,S].
        cand_ids: [B,K] long icon ids into alpha_bank.
        alpha_bank: dict with alpha32/alpha16 [N,1,S,S].
        Returns T_hat = (cos, sin, scale, tx, ty), each [B,K] (detached).
        """
        if search_config is None:
            search_config = self.cfg["search_config"]
        if search_config not in SEARCH_CONFIGS:
            raise ValueError("unknown search_config: %r" % (search_config,))
        side, refine = SEARCH_CONFIGS[search_config]
        if hyps is None:
            hyps = make_hypotheses(n_theta=int(self.cfg["search_n_theta"]))
        B, K = int(cand_ids.shape[0]), int(cand_ids.shape[1])
        device = maps["a32"].device
        cand_flat = cand_ids.reshape(-1).to(device=device, dtype=torch.long)
        q_local = torch.arange(B, device=device).repeat_interleave(K)

        a_s = maps["a%d" % side][q_local].to(torch.float32)
        w_s = maps["w%d" % side][q_local].to(torch.float32)
        res = discrete_search_bank(
            alpha_bank, cand_flat, a_s, w_s, int(side), hyps=hyps,
            return_topk=1, return_scores=False, warp_mode="single",
        )
        T = res["T"]
        if refine:
            bank32 = alpha_bank["alpha32"]
            if bank32.device != device:
                bank32 = bank32.to(device)
            cand32 = bank32[cand_flat].to(torch.float32)
            a32_s = maps["a32"][q_local].to(torch.float32)
            w32_s = maps["w32"][q_local].to(torch.float32)
            T = refine_transform(cand32, a32_s, w32_s, T)
        T_hat = tuple(t.reshape(B, K).to(device=device, dtype=torch.float32)
                      for t in T)
        return T_hat

    # ------------------------------------------------------------ verification
    def pair_scores(self, Fq, Fg, T_hat, maps, cand_ids, alpha_bank,
                    return_aux=False):
        """Score B queries x K candidates given aligned T_hat.

        Fq: [B,Df,16,16] query fine features (EPhi; grads flow in training);
        Fg: [B,K,Df,16,16] candidate fine features (table / no grad);
        T_hat: tuple (cos,sin,scale,tx,ty) each [B,K] (detached);
        maps: dict from query_maps (query-level, no grad);
        cand_ids: [B,K] long; alpha_bank: dict with alpha16.
        Returns scores [B,K] or aux dict.
        """
        B, K = int(Fg.shape[0]), int(Fg.shape[1])
        P = B * K
        device = Fq.device
        Fg_warp, valid = warp_candidates(Fq, Fg, T_hat)        # [B,K,Df,16,16], [B,K,16,16]

        with torch.no_grad():
            cand_flat = cand_ids.reshape(-1).to(device=device, dtype=torch.long)
            T_flat = tuple(t.reshape(-1).to(device=device) for t in T_hat)
            a16_bank = alpha_bank["alpha16"]
            if a16_bank.device != device:
                a16_bank = a16_bank.to(device)
            cand_a16 = a16_bank[cand_flat].to(torch.float32)    # [P,1,16,16]
            cand_aw = warp_alpha(cand_a16, T_flat, side=FINE_SIDE)  # [P,1,16,16]
            q_local = torch.arange(B, device=device).repeat_interleave(K)
            a_q16 = maps["a16"].to(device)[q_local].to(torch.float32)
            occ_q16 = maps["occ_q16"].to(device)[q_local].to(torch.float32)
            diff_a = (a_q16 - cand_aw).abs()
            extra = torch.cat([a_q16, cand_aw, diff_a, occ_q16], dim=1)  # [P,4,16,16]

        fq_exp = Fq[:, None].expand(B, K, Fq.shape[1], Fq.shape[2], Fq.shape[3])
        fq_exp = fq_exp.reshape(P, Fq.shape[1], Fq.shape[2], Fq.shape[3])
        fgw_flat = Fg_warp.reshape(P, Fg.shape[2], Fg.shape[3], Fg.shape[4])
        valid_flat = valid.reshape(P, valid.shape[-2], valid.shape[-1])
        coords_f = cell_grid_coords(self.fine_side, device=device)
        score_flat, occ_flat, stats, pooled = self.head(
            fq_exp, fgw_flat, valid_flat, extra, coords_f
        )
        scores = score_flat.reshape(B, K)
        if not return_aux:
            return scores
        return {
            "scores": scores,
            "occ_logits": occ_flat.reshape(B, K, -1),
            "stats": stats.reshape(B, K, -1),
            "valid": valid,
            "T": T_hat,
            "extra": extra.reshape(B, K, EXTRA_IN_CH, FINE_SIDE, FINE_SIDE),
        }

    def score_pairs(self, query_imgs, cand_ids, Fg, alpha_bank, hyps=None,
                    search_config=None, return_aux=False):
        """Convenience full pipeline: query images -> encode + maps + align + verify."""
        _, Fq = self.encode(query_imgs)
        maps = self.query_maps(query_imgs)
        T_hat = self.align_pairs(maps, cand_ids, alpha_bank, hyps=hyps,
                                 search_config=search_config)
        return self.pair_scores(Fq, Fg, T_hat, maps, cand_ids, alpha_bank,
                                return_aux=return_aux)


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------

def save_search_ckpt(path, model, extra=None):
    blob = {
        "archive": "r13_search_verifier",
        "model": model.state_dict(),
        "cfg": dict(model.cfg),
        "shape_ckpt": model.shape_ckpt_path,
        "shape_ckpt_sha256": model.shape_ckpt_sha256,
        "shape_ckpt_epoch": model.shape_ckpt_epoch,
    }
    if extra:
        blob.update(extra)
    torch.save(blob, str(path))
    return path


def load_search_ckpt(path, device=None, check_shape_sha=True):
    """Load a SearchVerifier checkpoint saved by ``save_search_ckpt``.

    Returns (model, ckpt).  The frozen ShapeHead weights travel inside the
    checkpoint state dict; the recorded ShapeHead source path/sha are verified
    when the source file exists (set check_shape_sha=False to skip).
    """
    ckpt = torch.load(str(path), map_location=device if device is not None else "cpu")
    cfg = ckpt.get("cfg") or dict(DEFAULT_CFG)
    keys = ("widths", "dc", "df", "groups", "head_hidden", "extra_in_ch",
            "search_config", "search_n_theta")
    kwargs = {k: cfg[k] for k in keys if k in cfg}
    model = SearchVerifier(**kwargs)
    model.load_state_dict(ckpt["model"])
    model.shape_ckpt_path = ckpt.get("shape_ckpt")
    model.shape_ckpt_sha256 = ckpt.get("shape_ckpt_sha256")
    model.shape_ckpt_epoch = ckpt.get("shape_ckpt_epoch")
    model.shape_loaded = True
    model._freeze_shape_head()
    if device is not None:
        model = model.to(device)
        model._freeze_shape_head()
    model.eval()

    sha_match = None
    if check_shape_sha and model.shape_ckpt_path and model.shape_ckpt_sha256:
        p = Path(str(model.shape_ckpt_path))
        if not p.is_absolute() and not p.exists():
            cand = ROOT / str(model.shape_ckpt_path)
            if cand.exists():
                p = cand
        if p.exists():
            actual = sha256_file(p)
            sha_match = bool(actual == model.shape_ckpt_sha256)
            if not sha_match:
                raise RuntimeError(
                    "shape ckpt sha256 mismatch: ckpt recorded %s but %s is %s"
                    % (model.shape_ckpt_sha256, str(p), actual)
                )
    return model, ckpt
