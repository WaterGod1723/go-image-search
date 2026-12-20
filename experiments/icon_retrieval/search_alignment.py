"""Round 11 S1 ASV: alpha template bank + discrete similarity search + refinement.

Pure geometry / deterministic template matching helpers (no learned parameters).
Conventions (frozen, see team/designs/round11_s1_asv.md):

  * Canvas: 64x64 pixels, normalized coords [-1, 1]^2 (1 px = 1/32 normalized).
  * Transform T = (cos, sin, scale, tx, ty) maps candidate coords x_g to query
    frame: x_q = scale * R(theta) * x_g + t,  R = [[cos, -sin], [sin, cos]]
    (exactly ``augment.sample_geometry``).  Candidate templates are identity
    renders centred in the canvas, so warp of candidate -> query frame uses
    ``augment.inverse_affine`` + ``F.affine_grid(align_corners=False)`` +
    ``F.grid_sample(mode='bilinear', padding_mode='zeros', align_corners=False)``.
  * Hypothesis grid (H = 648): theta in 24 bins (15 deg, 0..345), scale in
    {0.88, 1.00, 1.12}, shift in {-2, 0, +2} px on the 64-canvas for tx and ty
    (normalized +-0.0625).  Order: scale outer, theta, then dy outer / dx inner.
  * Score: masked L1  D = sum(w * |c_warp - a_vis|) / (sum(w) + eps).
  * Refinement: 8 fixed gradient steps on phi=(theta, log_scale, tx, ty) at
    32x32 with per-group fixed learning rates; no optimizer state.

Round 12 (team/designs/round12_s1_single_warp.md): two warp paths for the
discrete search.
  * ``warp_mode="separable"`` (default, round 11 behaviour kept bit-identical):
    pre-warp the 72 (theta, scale, t=0) bases and apply the 9 shifts in the
    query frame via ``shift_template`` (two bilinear resamplings at 16x16).
  * ``warp_mode="single"``: one affine warp per hypothesis
    ``T=(cos,sin,scale,tx,ty)`` via ``inverse_affine`` + ``affine_grid`` +
    ``grid_sample`` (tx/ty inside the same affine; one bilinear resampling).
    Same H=648 hypotheses, same score, same refinement.
"""

import math

import torch
import torch.nn.functional as F

from augment import inverse_affine

CANVAS = 64
PX_NORM = 2.0 / CANVAS          # one 64-canvas pixel in normalized coords = 1/32
N_THETA = 24
SCALES = (0.88, 1.00, 1.12)
SHIFT_PX = (-2, 0, 2)           # 64-canvas pixels, tx (dx) and ty (dy)
N_BASE = N_THETA * len(SCALES)              # 72
N_SHIFTS = len(SHIFT_PX) * len(SHIFT_PX)    # 9
H_TOTAL = N_BASE * N_SHIFTS                 # 648
EPS = 1e-6

REFINE_CFG = {
    "steps": 8,
    "lr_theta": 0.02,
    "lr_log_s": 0.01,
    "lr_shift": 0.01,
    "scale_min": 0.25,
    "scale_max": 4.0,
}

_BASE_GRID_CACHE = {}
_HYP_GRID_CACHE = {}


# ---------------------------------------------------------------------------
# alpha template bank
# ---------------------------------------------------------------------------

def build_alpha_templates(masks, device=None, dtype=torch.float32):
    """masks [N,1,64,64] in [0,1] -> dict with alpha64/alpha32/alpha16."""
    if device is not None:
        masks = masks.to(device)
    a64 = masks.to(dtype=dtype)
    a32 = F.avg_pool2d(a64, 2)
    a16 = F.avg_pool2d(a32, 2)
    return {"alpha64": a64, "alpha32": a32, "alpha16": a16}


def save_alpha_templates(path, bank):
    torch.save({k: v.detach().cpu() for k, v in bank.items()}, str(path))
    return path


def load_alpha_templates(path, device=None, dtype=None):
    blob = torch.load(str(path), map_location=device if device is not None else "cpu")
    out = {}
    for k, v in blob.items():
        if dtype is not None:
            v = v.to(dtype=dtype)
        if device is not None:
            v = v.to(device)
        out[k] = v
    return out


def gather_alpha(bank, ids, side):
    """Gather candidate alpha templates [P,1,side,side] by icon ids."""
    key = "alpha%d" % int(side)
    if key not in bank:
        raise KeyError("alpha bank has no %s (have %s)" % (key, sorted(bank.keys())))
    ids = torch.as_tensor(ids, dtype=torch.long, device=bank[key].device)
    return bank[key][ids]


def alpha_bank_storage_bytes(n_icons):
    """fp16 storage estimate per icon: alpha32 = 2 KB, alpha16 = 0.5 KB."""
    return {
        "per_icon_alpha32_fp16_bytes": 1 * 32 * 32 * 2,
        "per_icon_alpha16_fp16_bytes": 1 * 16 * 16 * 2,
        "n_icons": int(n_icons),
    }


# ---------------------------------------------------------------------------
# hypothesis tables
# ---------------------------------------------------------------------------

def make_hypotheses(n_theta=N_THETA, scales=SCALES, shift_px=SHIFT_PX):
    """Return the pre-registered H=648 hypothesis table (CPU float32 tensors).

    Ordering: for s in scales: for theta in 0..n_theta-1: for dy in shift_px:
    for dx in shift_px.  Index h = base_idx * N_SHIFTS + shift_idx where
    base_idx = scale_idx * n_theta + theta_idx, shift_idx = dy_idx*3 + dx_idx.
    """
    thetas = [2.0 * math.pi * k / int(n_theta) for k in range(int(n_theta))]
    cos_l, sin_l, sc_l, tx_l, ty_l = [], [], [], [], []
    base_cos, base_sin, base_sc = [], [], []
    for s in scales:
        for th in thetas:
            c, sn = math.cos(th), math.sin(th)
            base_cos.append(c)
            base_sin.append(sn)
            base_sc.append(float(s))
            for dy in shift_px:
                for dx in shift_px:
                    cos_l.append(c)
                    sin_l.append(sn)
                    sc_l.append(float(s))
                    tx_l.append(float(dx) * PX_NORM)
                    ty_l.append(float(dy) * PX_NORM)
    return {
        "cos": torch.tensor(cos_l, dtype=torch.float32),
        "sin": torch.tensor(sin_l, dtype=torch.float32),
        "scale": torch.tensor(sc_l, dtype=torch.float32),
        "tx": torch.tensor(tx_l, dtype=torch.float32),
        "ty": torch.tensor(ty_l, dtype=torch.float32),
        "base_cos": torch.tensor(base_cos, dtype=torch.float32),
        "base_sin": torch.tensor(base_sin, dtype=torch.float32),
        "base_scale": torch.tensor(base_sc, dtype=torch.float32),
        "n_theta": int(n_theta),
        "scales": list(scales),
        "shift_px": list(shift_px),
        "n_base": int(len(base_cos)),
        "n_shifts": int(len(shift_px) * len(shift_px)),
        "H": int(len(cos_l)),
    }


def hypotheses_to_T(hyps, idx, device=None):
    """Map hypothesis indices [P] (or [...]) -> tuple (cos,sin,scale,tx,ty)."""
    idx = torch.as_tensor(idx, dtype=torch.long)
    out = []
    for k in ("cos", "sin", "scale", "tx", "ty"):
        t = hyps[k][idx]
        if device is not None:
            t = t.to(device)
        out.append(t)
    return tuple(out)


# ---------------------------------------------------------------------------
# common warp helpers
# ---------------------------------------------------------------------------

def get_base_grids(side, n_theta=N_THETA, scales=SCALES, device=None,
                   dtype=torch.float32):
    """Affine grids [N_BASE, side, side, 2] for the 72 (theta, scale, t=0) bases."""
    key = (int(side), int(n_theta), tuple(float(s) for s in scales))
    entry = _BASE_GRID_CACHE.get(key)
    if entry is None or (device is not None and entry["grid"].device != torch.device(device)) \
            or entry["grid"].dtype != dtype:
        thetas = [2.0 * math.pi * k / int(n_theta) for k in range(int(n_theta))]
        c_l, sn_l, sc_l = [], [], []
        for s in scales:
            for th in thetas:
                c_l.append(math.cos(th))
                sn_l.append(math.sin(th))
                sc_l.append(float(s))
        n = len(c_l)
        c = torch.tensor(c_l, dtype=dtype, device=device)
        sn = torch.tensor(sn_l, dtype=dtype, device=device)
        sc = torch.tensor(sc_l, dtype=dtype, device=device)
        z = torch.zeros_like(c)
        theta = inverse_affine(c, sn, sc, z, z)          # [72, 2, 3]
        grid = F.affine_grid(
            theta, size=(n, 1, int(side), int(side)), align_corners=False
        )                                                # [72, side, side, 2]
        entry = {
            "grid": grid,
            "base_cos": c.detach().cpu(),
            "base_sin": sn.detach().cpu(),
            "base_scale": sc.detach().cpu(),
        }
        _BASE_GRID_CACHE[key] = entry
    return entry


def get_hyp_grids(side, hyps=None, device=None, dtype=torch.float32):
    """Affine grids [H, side, side, 2] for all H hypotheses (single warp).

    Round 12 single-affine path: each hypothesis h carries its own
    (cos, sin, scale, tx, ty) (tx/ty included in the same affine matrix via
    ``inverse_affine``), so the candidate is resampled exactly once.
    Cached per (side, hypothesis table signature, device, dtype).
    """
    if hyps is None:
        hyps = make_hypotheses()
    side = int(side)
    if device is None:
        device = torch.device("cpu")
    device = torch.device(device)
    H = int(hyps["H"])
    key = (side, H, int(hyps["n_theta"]), tuple(float(s) for s in hyps["scales"]),
           tuple(int(p) for p in hyps["shift_px"]), str(device), str(dtype))
    entry = _HYP_GRID_CACHE.get(key)
    if entry is None:
        c = hyps["cos"].to(device=device, dtype=dtype)
        sn = hyps["sin"].to(device=device, dtype=dtype)
        sc = hyps["scale"].to(device=device, dtype=dtype)
        tx = hyps["tx"].to(device=device, dtype=dtype)
        ty = hyps["ty"].to(device=device, dtype=dtype)
        theta = inverse_affine(c, sn, sc, tx, ty)            # [H, 2, 3]
        grid = F.affine_grid(theta, size=(H, 1, side, side),
                             align_corners=False)            # [H, side, side, 2]
        entry = {"grid": grid}
        _HYP_GRID_CACHE[key] = entry
    return entry["grid"]


def warp_alpha(cand_alpha, T, side=None, return_grid=False):
    """Warp candidate alpha templates to the query frame.

    cand_alpha: [P, 1, S, S] (or [P, 1, 64, 64])
    T: tuple (cos, sin, scale, tx, ty), each [P] (or broadcastable to [P]).
    Returns warped [P, 1, S, S] (bilinear, zero padding, align_corners=False).
    """
    side = int(cand_alpha.shape[-1] if side is None else side)
    P = int(cand_alpha.shape[0])
    c, s, sc, tx, ty = T
    c = c.reshape(-1).to(device=cand_alpha.device, dtype=cand_alpha.dtype)
    s = s.reshape(-1).to(device=cand_alpha.device, dtype=cand_alpha.dtype)
    sc = sc.reshape(-1).to(device=cand_alpha.device, dtype=cand_alpha.dtype)
    tx = tx.reshape(-1).to(device=cand_alpha.device, dtype=cand_alpha.dtype)
    ty = ty.reshape(-1).to(device=cand_alpha.device, dtype=cand_alpha.dtype)
    theta = inverse_affine(c, s, sc, tx, ty)             # [P, 2, 3]
    grid = F.affine_grid(theta, size=(P, 1, side, side), align_corners=False)
    out = F.grid_sample(cand_alpha, grid, mode="bilinear",
                        padding_mode="zeros", align_corners=False)
    if return_grid:
        return out, grid
    return out


def warp_alpha_subset(cand_alpha, T, idx):
    """Warp cand_alpha[idx] with T[idx] (both per-pair tables)."""
    sub = cand_alpha[idx]
    T_sub = tuple(t[idx] for t in T)
    return warp_alpha(sub, T_sub)


def masked_l1_score(warped_cand, a_vis, w, eps=EPS):
    """D = sum(w * |warped_cand - a_vis|) / (sum(w) + eps).

    Spatial dims are the last two; all other dims broadcast (w should have at
    least the leading dims of the target, e.g. [P,1,S,S] against [P,H,S,S]).
    Returns tensor with the broadcast leading shape (no spatial dims).
    """
    diff = (warped_cand - a_vis).abs()
    if w.shape != diff.shape:
        wt = torch.broadcast_to(w, diff.shape)
    else:
        wt = w
    num = (wt * diff).sum(dim=(-2, -1))
    den = wt.sum(dim=(-2, -1)) + float(eps)
    return num / den


# ---------------------------------------------------------------------------
# base warped templates + shift operator
# ---------------------------------------------------------------------------

def warp_base_templates(alpha_bank, side, ids=None, device=None, dtype=torch.float32):
    """Warp alpha templates at the 72 (theta, scale, t=0) base hypotheses.

    Returns [N, 72, side, side] (float32 by default).
    ids: optional 1-D LongTensor selecting a subset of the bank (output rows
    follow the order of ids).
    """
    key = "alpha%d" % int(side)
    masks = alpha_bank[key]
    if ids is not None:
        ids = torch.as_tensor(ids, dtype=torch.long, device=masks.device)
        masks = masks[ids]
    if device is not None:
        masks = masks.to(device)
    masks = masks.to(dtype=dtype)
    n = int(masks.shape[0])
    entry = get_base_grids(side, device=masks.device, dtype=dtype)
    grids = entry["grid"]                                 # [72, S, S, 2]
    nb = int(grids.shape[0])
    outs = []
    for b in range(nb):
        g = grids[b:b + 1].expand(n, grids.shape[1], grids.shape[2], 2)
        w = F.grid_sample(masks, g, mode="bilinear", padding_mode="zeros",
                          align_corners=False)             # [N,1,S,S]
        outs.append(w[:, 0])                               # [N,S,S]
    return torch.stack(outs, dim=1)                        # [N,72,S,S]


def _shift_int_dim(t, k, dim):
    """out[..., i, ...] = t[..., i - k, ...] with zero padding (integer k)."""
    k = int(k)
    if k == 0:
        return t
    s = t.shape[dim]
    if abs(k) >= s:
        return torch.zeros_like(t)
    zshape = list(t.shape)
    zshape[dim] = abs(k)
    zeros = t.new_zeros(zshape)
    if k > 0:
        body = t.narrow(dim, 0, s - k)
        return torch.cat([zeros, body], dim=dim)
    body = t.narrow(dim, -k, s + k)
    return torch.cat([body, zeros], dim=dim)


def _shift_frac_dim(t, s, dim):
    """Bilinear shift out[i] = t[i - s] along dim with zero padding."""
    if abs(s) < 1e-12:
        return t
    k = int(math.floor(float(s) + 1e-9))
    r = float(s) - k
    if abs(r) < 1e-9:
        return _shift_int_dim(t, k, dim)
    if abs(r - 1.0) < 1e-9:
        return _shift_int_dim(t, k + 1, dim)
    return r * _shift_int_dim(t, k, dim) + (1.0 - r) * _shift_int_dim(t, k + 1, dim)


def shift_template(base, dx_px, dy_px, canvas=CANVAS):
    """Translate templates in the query frame by (dx_px, dy_px) 64-canvas px.

    base: [..., S, S] warped at t=0.  Implements out(y,x)=base(y-dy, x-dx)
    where dx = dx_px * S / canvas pixels of the side-S grid (zero padded),
    i.e. exactly w_{theta,s,t}(p) = base_{theta,s,0}(p - t) with
    t = (dx_px, dy_px) * 2/canvas normalized.
    """
    S = int(base.shape[-1])
    sx = float(dx_px) * S / float(canvas)
    sy = float(dy_px) * S / float(canvas)
    out = _shift_frac_dim(base, sy, -2)
    out = _shift_frac_dim(out, sx, -1)
    return out


# ---------------------------------------------------------------------------
# discrete search (exact global argmin over all 648 hypotheses)
# ---------------------------------------------------------------------------

def _search_core(base, a_vis, w, hyps, return_topk=1, return_scores=False,
                 eps=EPS):
    """Search one pair chunk.

    base: [Pc, 72, S, S] warped templates at (theta, scale, t=0).
    a_vis: [Pc, 1, S, S]; w: [Pc, 1, S, S].
    Returns dict with best T tuple, score, hyp_idx, optional topk/margin/scores.
    """
    Pc = int(base.shape[0])
    S = int(base.shape[-1])
    nb = int(base.shape[1])
    shifts_px = hyps["shift_px"]
    nsh = int(len(shifts_px) * len(shifts_px))
    denom = w.sum(dim=(-2, -1)) + float(eps)             # [Pc, 1]
    cols = []
    for dy in shifts_px:
        for dx in shifts_px:
            sb = shift_template(base, float(dx), float(dy))
            if sb is base or sb.data_ptr() == base.data_ptr():
                sb = base.clone()
            # in-place to cut temporaries (sb is always a fresh tensor here)
            sb.sub_(a_vis)
            sb.abs_()
            sb.mul_(w)
            sc = sb.sum(dim=(-2, -1)) / denom            # [Pc,72]
            cols.append(sc)
    # [Pc, 72, nsh] -> [Pc, 72*nsh] with h = base_idx * nsh + shift_idx
    all_scores = torch.stack(cols, dim=2).reshape(Pc, nb * nsh)
    H = int(all_scores.shape[1])
    k = max(1, min(int(return_topk), H))
    vals, idx = torch.topk(all_scores, k=k, dim=1, largest=False, sorted=True)
    best_idx = idx[:, 0]
    best_score = vals[:, 0]
    best_T = hypotheses_to_T(hyps, best_idx, device=base.device)
    out = {
        "T": best_T,
        "score": best_score,
        "hyp_idx": best_idx,
        "topk_scores": vals,
        "topk_idx": idx,
        "margin": (vals[:, 1] - vals[:, 0]) if k >= 2 else None,
    }
    if return_scores:
        out["all_scores"] = all_scores
    return out


def _auto_chunk_pairs(side, chunk_pairs=None):
    if chunk_pairs is not None:
        return max(1, int(chunk_pairs))
    if int(side) <= 16:
        return 128
    return 64


def _merge_chunks(results):
    keys_T = ("cos", "sin", "scale", "tx", "ty")
    out = {}
    # T tuple
    out["T"] = tuple(torch.cat([r["T"][i] for r in results], dim=0)
                     for i in range(5))
    out["score"] = torch.cat([r["score"] for r in results], dim=0)
    out["hyp_idx"] = torch.cat([r["hyp_idx"] for r in results], dim=0)
    out["topk_scores"] = torch.cat([r["topk_scores"] for r in results], dim=0)
    out["topk_idx"] = torch.cat([r["topk_idx"] for r in results], dim=0)
    if results[0].get("margin") is not None:
        out["margin"] = torch.cat([r["margin"] for r in results], dim=0)
    else:
        out["margin"] = None
    if "all_scores" in results[0]:
        out["all_scores"] = torch.cat([r["all_scores"] for r in results], dim=0)
    return out


def _gather_base_from_table(table, table_ids, ids):
    """Look up base templates for pair candidate ids.

    table: [N_t, 72, S, S]; table_ids: None (identity indexing) or sorted 1-D
    LongTensor of icon ids corresponding to rows of table.
    """
    if table_ids is None:
        return table[torch.as_tensor(ids, dtype=torch.long, device=table.device)]
    ids = torch.as_tensor(ids, dtype=torch.long)
    table_ids_cpu = torch.as_tensor(table_ids, dtype=torch.long).cpu()
    pos = torch.searchsorted(table_ids_cpu, ids.cpu().clamp(min=int(table_ids_cpu.min()),
                                                           max=int(table_ids_cpu.max())))
    pos = pos.clamp(max=table_ids_cpu.numel() - 1)
    if not bool((table_ids_cpu[pos] == ids.cpu()).all()):
        raise KeyError("some requested candidate ids are missing from base template table")
    return table[pos.to(table.device)]


def _auto_chunk_pairs_single(side, chunk_pairs=None):
    if chunk_pairs is not None:
        return max(1, int(chunk_pairs))
    # ~4M floats (16 MB) per [Pc, 1, S, S] pair-chunk buffer
    return max(1, int(4000000 // (int(side) * int(side))))


def _pack_single_output(best_score, best_idx, all_scores, hyps, k,
                        return_scores, device):
    """Assemble the search output dict from per-hypothesis best scores."""
    P = int(best_score.shape[0])
    if all_scores is not None and k > 1:
        vals, idx = torch.topk(all_scores, k=k, dim=1, largest=False, sorted=True)
        best_idx = idx[:, 0]
        best_score = vals[:, 0]
    else:
        vals = best_score.reshape(P, 1)
        idx = best_idx.reshape(P, 1)
    best_T = hypotheses_to_T(hyps, best_idx.detach().cpu(), device=device)
    out = {
        "T": best_T,
        "score": best_score,
        "hyp_idx": best_idx,
        "topk_scores": vals,
        "topk_idx": idx,
        "margin": (vals[:, 1] - vals[:, 0]) if k >= 2 else None,
    }
    if return_scores:
        out["all_scores"] = all_scores
    return out


def _search_single_bank(alpha_bank, cand_ids, a_vis, w, side, hyps,
                        chunk_pairs=None, return_topk=1, return_scores=False,
                        eps=EPS):
    """Round 12 single-affine discrete search over a shared template bank.

    Per hypothesis h (H=648) the unique candidate templates needed by this
    call are warped ONCE with the hypothesis' own affine matrix
    (``inverse_affine`` including tx/ty -> ``affine_grid`` -> ``grid_sample``,
    one bilinear resampling), then all pairs are scored against that warp.
    Exact global argmin over all H hypotheses; memory bounded by pair chunks.
    """
    device = a_vis.device
    S = int(side)
    P = int(a_vis.shape[0])
    grids = get_hyp_grids(S, hyps=hyps, device=device, dtype=torch.float32)
    H = int(grids.shape[0])
    key = "alpha%d" % S
    bank = alpha_bank[key]
    uniq, inv = torch.unique(cand_ids, return_inverse=True)
    uniq = uniq.to(bank.device)
    inv = inv.to(device=device, dtype=torch.long)
    u_alpha = bank[uniq].to(device=device, dtype=torch.float32)   # [U,1,S,S]
    U = int(u_alpha.shape[0])
    denom = w.sum(dim=(-2, -1)) + float(eps)                       # [P,1]
    chunk = _auto_chunk_pairs_single(S, chunk_pairs)
    k = max(1, min(int(return_topk), H))
    all_scores = None
    if return_scores or k > 1:
        all_scores = torch.empty(P, H, dtype=torch.float32, device=device)
    best_score = torch.full((P,), float("inf"), dtype=torch.float32, device=device)
    best_idx = torch.zeros(P, dtype=torch.long, device=device)
    for h in range(H):
        g = grids[h].expand(U, S, S, 2)
        w_u = F.grid_sample(u_alpha, g, mode="bilinear", padding_mode="zeros",
                            align_corners=False)                   # [U,1,S,S]
        for ps in range(0, P, chunk):
            pe = min(P, ps + chunk)
            d = w_u[inv[ps:pe]]                                    # [Pc,1,S,S] copy
            d.sub_(a_vis[ps:pe])
            d.abs_()
            d.mul_(w[ps:pe])
            sc = (d.sum(dim=(-2, -1)) / denom[ps:pe]).reshape(-1)
            if all_scores is not None:
                all_scores[ps:pe, h] = sc
            bs = best_score[ps:pe]
            upd = sc < bs
            best_score[ps:pe] = torch.where(upd, sc, bs)
            best_idx[ps:pe] = torch.where(upd, torch.full_like(best_idx[ps:pe], h),
                                          best_idx[ps:pe])
    return _pack_single_output(best_score, best_idx, all_scores, hyps, k,
                               return_scores, device)


def _search_single_pairs(cand_alpha, a_vis, w, hyps, chunk_pairs=None,
                         return_topk=1, return_scores=False, eps=EPS):
    """Round 12 single-affine discrete search for explicit per-pair templates.

    cand_alpha: [P, 1, S, S]; one ``grid_sample`` per (pair, hypothesis) with
    T_h = (cos_h, sin_h, scale_h, tx_h, ty_h) inside one affine matrix.
    """
    device = cand_alpha.device
    S = int(cand_alpha.shape[-1])
    P = int(cand_alpha.shape[0])
    grids = get_hyp_grids(S, hyps=hyps, device=device, dtype=torch.float32)
    H = int(grids.shape[0])
    chunk = _auto_chunk_pairs_single(S, chunk_pairs)
    k = max(1, min(int(return_topk), H))
    want_all = bool(return_scores or k > 1)
    all_scores = torch.empty(P, H, dtype=torch.float32, device=device) if want_all else None
    best_score = torch.full((P,), float("inf"), dtype=torch.float32, device=device)
    best_idx = torch.zeros(P, dtype=torch.long, device=device)
    for ps in range(0, P, chunk):
        pe = min(P, ps + chunk)
        cand_c = cand_alpha[ps:pe]
        a_c = a_vis[ps:pe]
        w_c = w[ps:pe]
        pc = pe - ps
        denom = w_c.sum(dim=(-2, -1)) + float(eps)
        bs = torch.full((pc,), float("inf"), dtype=torch.float32, device=device)
        bi = torch.zeros(pc, dtype=torch.long, device=device)
        for h in range(H):
            g = grids[h].expand(pc, S, S, 2)
            cw = F.grid_sample(cand_c, g, mode="bilinear", padding_mode="zeros",
                               align_corners=False)               # [Pc,1,S,S]
            cw.sub_(a_c)
            cw.abs_()
            cw.mul_(w_c)
            sc = (cw.sum(dim=(-2, -1)) / denom).reshape(-1)
            if all_scores is not None:
                all_scores[ps:pe, h] = sc
            upd = sc < bs
            bs = torch.where(upd, sc, bs)
            bi = torch.where(upd, torch.full_like(bi, h), bi)
        best_score[ps:pe] = bs
        best_idx[ps:pe] = bi
    return _pack_single_output(best_score, best_idx, all_scores, hyps, k,
                               return_scores, device)


def discrete_search_bank(alpha_bank, cand_ids, a_vis, w, side, hyps=None,
                         base_templates=None, base_ids=None, chunk_pairs=None,
                         return_topk=1, return_scores=False, eps=EPS,
                         warp_mode="separable"):
    """Discrete 648-hypothesis search for P (query, candidate) pairs using a
    shared candidate alpha template bank.

    cand_ids: [P] long icon ids into alpha_bank (and base table if given).
    a_vis, w: [P, 1, S, S] query-frame maps.
    base_templates: optional precomputed [N_t, 72, S, S] base warps (from
        warp_base_templates) to avoid re-warping candidates per pair.
        base_ids: None if table is indexed by global icon id; otherwise sorted
        unique icon ids corresponding to table rows.
    warp_mode: "separable" (default, round 11: base warp + query-frame shifts)
        or "single" (round 12: one affine warp per hypothesis incl tx/ty;
        base_templates is ignored).
    Returns dict:
        T: tuple [P] (cos,sin,scale,tx,ty) best hypothesis per pair
        score: [P] best masked L1
        hyp_idx: [P] index into hyps (0..647)
        margin: [P] second-best minus best hypothesis score (within pair)
        topk_scores/topk_idx: [P, k]
    """
    if warp_mode not in ("separable", "single"):
        raise ValueError("unknown warp_mode: %r" % (warp_mode,))
    if hyps is None:
        hyps = make_hypotheses()
    a_vis = torch.as_tensor(a_vis).to(torch.float32)
    w = torch.as_tensor(w).to(torch.float32)
    device = a_vis.device
    P = int(a_vis.shape[0])
    cand_ids = torch.as_tensor(cand_ids, dtype=torch.long, device=device)
    if P == 0:
        raise ValueError("empty pair batch")
    if warp_mode == "single":
        return _search_single_bank(alpha_bank, cand_ids, a_vis, w, side, hyps,
                                   chunk_pairs=chunk_pairs,
                                   return_topk=return_topk,
                                   return_scores=return_scores, eps=eps)
    chunk = _auto_chunk_pairs(side, chunk_pairs)
    results = []
    for s in range(0, P, chunk):
        e = min(P, s + chunk)
        ids_c = cand_ids[s:e]
        a_c = a_vis[s:e]
        w_c = w[s:e]
        if base_templates is not None:
            base = _gather_base_from_table(base_templates, base_ids, ids_c)
        else:
            uniq, inv = torch.unique(ids_c, return_inverse=True)
            base_u = warp_base_templates(alpha_bank, side, ids=uniq,
                                         device=device, dtype=a_c.dtype)
            base = base_u[inv]
        r = _search_core(base, a_c, w_c, hyps, return_topk=return_topk,
                         return_scores=return_scores, eps=eps)
        results.append(r)
    return _merge_chunks(results) if len(results) > 1 else results[0]


def discrete_search(cand_alpha, a_vis, w, hyps=None, chunk_pairs=None,
                    return_topk=1, return_scores=False, eps=EPS,
                    warp_mode="separable"):
    """Discrete search for explicit per-pair candidate templates.

    cand_alpha: [P, 1, S, S] (candidate templates per pair).
    a_vis, w: [P, 1, S, S] query-frame visible alpha and weight maps.
    warp_mode: "separable" (default, round 11) or "single" (round 12:
        one affine warp per hypothesis incl tx/ty, no separable shift).
    """
    if warp_mode not in ("separable", "single"):
        raise ValueError("unknown warp_mode: %r" % (warp_mode,))
    if hyps is None:
        hyps = make_hypotheses()
    cand_alpha = torch.as_tensor(cand_alpha).to(torch.float32)
    a_vis = torch.as_tensor(a_vis).to(torch.float32)
    w = torch.as_tensor(w).to(torch.float32)
    device = cand_alpha.device
    S = int(cand_alpha.shape[-1])
    P = int(cand_alpha.shape[0])
    if P == 0:
        raise ValueError("empty pair batch")
    if warp_mode == "single":
        return _search_single_pairs(cand_alpha, a_vis, w, hyps,
                                    chunk_pairs=chunk_pairs,
                                    return_topk=return_topk,
                                    return_scores=return_scores, eps=eps)
    entry = get_base_grids(S, device=device, dtype=a_vis.dtype)
    grids = entry["grid"]                                # [72,S,S,2]
    nb = int(grids.shape[0])
    chunk = _auto_chunk_pairs(S, chunk_pairs)
    results = []
    for s in range(0, P, chunk):
        e = min(P, s + chunk)
        cand_c = cand_alpha[s:e]
        pc = int(cand_c.shape[0])
        outs = []
        for b in range(nb):
            g = grids[b:b + 1].expand(pc, grids.shape[1], grids.shape[2], 2)
            wb = F.grid_sample(cand_c, g, mode="bilinear", padding_mode="zeros",
                               align_corners=False)
            outs.append(wb[:, 0])
        base = torch.stack(outs, dim=1)                  # [Pc,72,S,S]
        r = _search_core(base, a_vis[s:e], w[s:e], hyps,
                         return_topk=return_topk, return_scores=return_scores,
                         eps=eps)
        results.append(r)
    return _merge_chunks(results) if len(results) > 1 else results[0]


# ---------------------------------------------------------------------------
# continuous refinement (8 fixed gradient steps on phi=(theta, log_s, tx, ty))
# ---------------------------------------------------------------------------

def refine_transform(cand_alpha, a_vis, w, init_T, n_steps=None,
                     lr_theta=None, lr_log_s=None, lr_shift=None,
                     scale_min=None, scale_max=None, eps=EPS,
                     chunk_pairs=512, detach_inputs=True):
    """8-step local refinement of a similarity transform at 32x32.

    cand_alpha: [P,1,S,S]; a_vis: [P,1,S,S]; w: [P,1,S,S].
    init_T: tuple (cos,sin,scale,tx,ty) each [P].
    Manual projected gradient steps (no optimizer state).  scale is kept in
    [scale_min, scale_max] via clamping log_s; cos/sin stay unit via theta.
    Returns refined T tuple (each [P], detached).
    """
    cfg = REFINE_CFG
    n_steps = int(cfg["steps"] if n_steps is None else n_steps)
    lr_theta = float(cfg["lr_theta"] if lr_theta is None else lr_theta)
    lr_log_s = float(cfg["lr_log_s"] if lr_log_s is None else lr_log_s)
    lr_shift = float(cfg["lr_shift"] if lr_shift is None else lr_shift)
    s_min = float(cfg["scale_min"] if scale_min is None else scale_min)
    s_max = float(cfg["scale_max"] if scale_max is None else scale_max)
    log_min, log_max = math.log(s_min), math.log(s_max)

    P = int(cand_alpha.shape[0])
    S = int(cand_alpha.shape[-1])
    if P == 0:
        raise ValueError("empty pair batch")
    out = [torch.zeros(P, dtype=torch.float32, device=cand_alpha.device)
           for _ in range(5)]
    chunk = max(1, int(chunk_pairs))
    for s0 in range(0, P, chunk):
        e0 = min(P, s0 + chunk)
        cand = cand_alpha[s0:e0].detach().to(torch.float32)
        a = a_vis[s0:e0].detach().to(torch.float32)
        ww = w[s0:e0].detach().to(torch.float32)
        c0, sn0, sc0, tx0, ty0 = [t[s0:e0].detach().to(torch.float32)
                                  for t in init_T]
        theta = torch.atan2(sn0, c0)
        theta = torch.where(torch.isfinite(theta), theta, torch.zeros_like(theta))
        log_s = torch.log(sc0.clamp(min=s_min, max=s_max))
        tx = tx0.clone()
        ty = ty0.clone()
        denom_map = ww
        with torch.enable_grad():
            for _ in range(n_steps):
                theta = theta.detach().clone().requires_grad_(True)
                log_s = log_s.detach().clone().requires_grad_(True)
                tx = tx.detach().clone().requires_grad_(True)
                ty = ty.detach().clone().requires_grad_(True)
                cos = torch.cos(theta)
                sin = torch.sin(theta)
                scale = torch.exp(log_s)
                warped = warp_alpha(cand, (cos, sin, scale, tx, ty), side=S)
                L = masked_l1_score(warped, a, denom_map, eps=eps).sum()
                g_theta, g_logs, g_tx, g_ty = torch.autograd.grad(
                    L, (theta, log_s, tx, ty)
                )
                theta = (theta.detach() - lr_theta * g_theta.detach())
                log_s = (log_s.detach() - lr_log_s * g_logs.detach()).clamp(log_min, log_max)
                tx = (tx.detach() - lr_shift * g_tx.detach())
                ty = (ty.detach() - lr_shift * g_ty.detach())
        with torch.no_grad():
            cos = torch.cos(theta)
            sin = torch.sin(theta)
            scale = torch.exp(log_s).clamp(min=s_min, max=s_max)
            vals = (cos, sin, scale, tx, ty)
            for k in range(5):
                out[k][s0:e0] = vals[k].detach().to(out[k].dtype)
    return tuple(out)


def score_with_T(cand_alpha, a_vis, w, T, eps=EPS):
    """Masked L1 score [P] for given per-pair T and candidate templates."""
    warped = warp_alpha(cand_alpha, T, side=cand_alpha.shape[-1])
    s = masked_l1_score(warped, a_vis, w, eps=eps)
    return s.reshape(s.shape[0], -1).mean(dim=1)


# ---------------------------------------------------------------------------
# error helpers (compare estimated T against true geom)
# ---------------------------------------------------------------------------

def transform_errors(T_est, T_gt):
    """Per-pair errors vs true geom.

    Returns dict of 1-D tensors:
      theta_deg: wrapped absolute angle difference in degrees
      scale_abs: |s_est - s_gt|
      shift_px: Euclidean translation difference in 64-canvas pixels
                (tx,ty are normalized [-1,1]=64px => 1 unit = 32 px)
    """
    c, s, sc, tx, ty = T_est
    cg, sg, scg, txg, tyg = T_gt
    th_e = torch.atan2(s, c)
    th_g = torch.atan2(sg, cg)
    d = (th_e - th_g + math.pi) % (2.0 * math.pi) - math.pi
    theta_deg = d.abs() * (180.0 / math.pi)
    scale_abs = (sc - scg).abs()
    shift_px = torch.sqrt((tx - txg) ** 2 + (ty - tyg) ** 2) * 32.0
    return {
        "theta_deg": theta_deg,
        "scale_abs": scale_abs,
        "shift_px": shift_px,
    }
