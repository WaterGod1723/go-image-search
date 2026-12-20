"""Simple local web UI for icon retrieval with the trained model.

Run:
    python web_app.py --port 7860
Then open http://127.0.0.1:7860

Default backend is the current best mono model, Round 19 residual
SearchVerifier ``runs/r19_resv_s42/best.pt`` + candidate generator O
``runs/r2_ctrl_late_corr_broad/best.pt`` (frozen ShapeHead is embedded in the
checkpoint).  Final ordering follows the R19 evaluation protocol:
    O global top-50 -> hsim = O late masked to top-50 ->
    V_res = beta * hsim + g   (beta = 1/0.07, g = 54-ch SearchVerifyHead)
Older Round 13 SearchVerifier checkpoints (no residual_* fields) are still
supported with ``--backend search_verifier`` (or auto-detected), and the
previous SmallIconCNN path is kept as
``--backend legacy --ckpt runs/late_corr_broad/best.pt``.
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from icon_utils import composite_tensor, image_to_foreground, normalize_icon
from model import SmallIconCNN
from saliency import SaliencyNet, predict_mask, screenshot_to_tensor, mask_to_clean_crop

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DEFAULT_CKPT = "runs/r19_resv_s42/best.pt"        # Round 19 residual SearchVerifier (current best)
DEFAULT_O_CKPT = "runs/r2_ctrl_late_corr_broad/best.pt"  # O candidate generator
DEFAULT_SALIENCY = "runs/saliency_v2/best.pt"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".ico", ".tif", ".tiff"}
CANVAS = 64
ICON_SIZE = 44  # matches prepare_data.py FONT_SIZE glyph scale
FG = np.array([0.07, 0.09, 0.15], dtype=np.float32)
BG = np.array([1.0, 1.0, 1.0], dtype=np.float32)

# State shared by request threads.
STATE = {
    "model": None,          # legacy: SmallIconCNN; search_verifier: O (SmallIconCNN)
    "o_model": None,        # search_verifier: O candidate generator
    "verifier": None,       # search_verifier: SearchVerifier
    "backend": None,        # "residual_verifier", "search_verifier" or "legacy"
    "ckpt": None,           # main checkpoint (SearchVerifier or legacy SmallIconCNN)
    "o_ckpt": None,         # search_verifier: O checkpoint
    "device": None,
    "saliency": None,
    "saliency_ckpt": None,
    "token_dim": None,
    "epoch": None,
    "o_epoch": None,
    "verifier_epoch": None,
    "residual_mode": None,  # residual_verifier: ckpt residual_mode (e.g. O_hybrid_over_0.07_plus_g)
    "residual_beta": None,  # residual_verifier: ckpt residual_beta (1/0.07)
    "residual_base": None,
    "hyps": None,           # cached alignment hypotheses (search_n_theta)
    "index": None,  # dict(paths, rel_paths, global, tokens, source, recursive, built_at, elapsed, ...)
    "lock": threading.Lock(),
}


def _rel_to_root(path):
    """Path relative to ROOT when possible (Python 3.7 compatible)."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def detect_ckpt_backend(ckpt_path):
    """Return "residual_verifier" for a Round 19 residual SearchVerifier
    checkpoint (carries residual_mode/residual_beta), "search_verifier" for a
    Round 13 SearchVerifier checkpoint, else "legacy"."""
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
    except Exception:
        return "legacy"
    if isinstance(ckpt, dict):
        is_sv = False
        if ckpt.get("archive") == "r13_search_verifier":
            is_sv = True
        cfg = ckpt.get("cfg")
        if isinstance(cfg, dict) and "search_config" in cfg:
            is_sv = True
        if is_sv:
            if ckpt.get("residual_mode") is not None or ckpt.get("residual_beta") is not None:
                return "residual_verifier"
            return "search_verifier"
    return "legacy"


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    token_dim = None
    if "token_proj.weight" in state:
        token_dim = int(state["token_proj.weight"].shape[0])
    moe_experts = int(state["moe.router.2.weight"].shape[0]) if "moe.router.2.weight" in state else 0
    moe_rank = int(state["moe.experts.0.0.weight"].shape[0]) if "moe.experts.0.0.weight" in state else 32
    model = SmallIconCNN(token_dim=token_dim, moe_experts=moe_experts, moe_rank=moe_rank).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, token_dim, ckpt.get("epoch")


def image_to_mask(im):
    """Convert a PIL image to a [0,1] foreground mask.

    Uses alpha when the image has real transparency; otherwise estimates the
    background color from the border and uses color distance as the mask.
    """
    im = ImageOps.exif_transpose(im)
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    alpha = arr[..., 3]
    if alpha.max() > 0.01 and alpha.min() < 0.99:
        if alpha.max() < 0.05:
            raise ValueError("image has no visible foreground")
        return alpha

    rgb = arr[..., :3]
    h, w = rgb.shape[:2]
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
    )
    bg = np.median(border, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=-1))
    hi = float(np.quantile(dist, 0.999))
    if hi < 0.04:
        raise ValueError("no foreground detected (image looks blank or low contrast)")
    mask = np.clip((dist - 0.03 * hi) / (0.97 * hi), 0.0, 1.0)
    return mask.astype(np.float32)


def _mask_to_alpha64(mask):
    """Crop the icon, scale to the training glyph size, and center on 64x64.

    Returns the [64,64] float32 foreground alpha canvas (shared by
    ``mask_to_tensor`` and the SearchVerifier gallery alpha extraction).
    """
    ys, xs = np.where(mask > 0.08)
    if len(xs) == 0:
        raise ValueError("no foreground detected")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    h, w = crop.shape
    scale = ICON_SIZE / max(h, w)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    crop_im = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8), mode="L")
    crop_im = crop_im.resize((nw, nh), Image.BILINEAR)
    crop = np.asarray(crop_im, dtype=np.float32) / 255.0

    canvas = np.zeros((CANVAS, CANVAS), dtype=np.float32)
    ox = (CANVAS - nw) // 2
    oy = (CANVAS - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop
    return canvas


def _alpha_to_neutral_tensor(alpha):
    """alpha [64,64] numpy -> neutral dark-on-white [3,64,64] tensor.

    Uses the same constants/formula as ``augment.make_views(neutral=True)``
    (FG=[0.07,0.09,0.15], BG=[1,1,1]) used for the SearchVerifier training
    gallery.
    """
    rgb = alpha[..., None] * FG + (1.0 - alpha[..., None]) * BG
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32))


def mask_to_tensor(mask):
    """Crop the icon, scale to the training glyph size, center on 64x64, and
    composite as a dark icon on a white background (same as gallery preprocessing)."""
    return _alpha_to_neutral_tensor(_mask_to_alpha64(mask))


def _preprocess_with_alpha(im):
    """Return (query-form tensor [3,64,64], foreground alpha64 [64,64] float32).

    ``preprocess_pil`` returns only the tensor (bit-identical to before); the
    SearchVerifier gallery also needs the alpha mask that produced it.
    """
    if im.mode in ("L", "1"):
        alpha = _mask_to_alpha64(image_to_mask(im))
        return _alpha_to_neutral_tensor(alpha), alpha
    rgb, alpha = image_to_foreground(im)
    rgb64, alpha64 = normalize_icon(rgb, alpha)
    tensor = composite_tensor(rgb64, alpha64, bg=[1.0, 1.0, 1.0])
    return tensor, alpha64.astype(np.float32)


def preprocess_pil(im):
    """Normalize a query icon to the 64x64 model input.

    Single-channel mask files (e.g. data/icons) stay dark-on-white; colored
    images keep their original colors, cropped/centered on white.
    """
    tensor, _alpha = _preprocess_with_alpha(im)
    return tensor


def preprocess_file(path):
    with Image.open(path) as im:
        im.load()
        return preprocess_pil(im)


def preprocess_file_with_alpha(path):
    with Image.open(path) as im:
        im.load()
        return _preprocess_with_alpha(im)


def has_real_transparency(im):
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        arr = np.asarray(im.convert("RGBA"))
        if arr.size and arr[..., 3].min() < 250 and arr[..., 3].max() > 0:
            return True
    return False


def preprocess_query_pil(im):
    """Preprocess a query: clean transparent icons as before, and route opaque
    screenshots/photos through the learned saliency region extractor."""
    if im.mode in ("L", "1"):
        return preprocess_pil(im)
    if has_real_transparency(im):
        return preprocess_pil(im)
    sal = STATE.get("saliency")
    if sal is not None:
        try:
            t = screenshot_to_tensor(im)
            mask = predict_mask(sal, t, STATE["device"])
            return mask_to_clean_crop(im, mask)
        except Exception:
            pass
    return preprocess_pil(im)


def iter_image_files(directory, recursive):
    if recursive:
        files = [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: str(p).lower())


@torch.no_grad()
def build_index(directory, recursive, model, device):
    t0 = time.time()
    files = iter_image_files(directory, recursive)
    if not files:
        raise ValueError(f"目录下没有可用图片：{directory}")

    paths, rel_paths = [], []
    zs, ts = [], []
    skipped = []
    batch_imgs, batch_meta = [], []

    def flush():
        if not batch_imgs:
            return
        imgs = torch.stack(batch_imgs, dim=0).to(device)
        z, tok = model.encode(imgs)
        zs.append(z.detach())
        if tok is not None:
            ts.append(tok.detach())
        for p in batch_meta:
            paths.append(p)
            rel_paths.append(str(p.relative_to(directory)))
        batch_imgs.clear()
        batch_meta.clear()

    for p in files:
        try:
            tensor = preprocess_file(p)
        except Exception as e:
            skipped.append({"path": str(p), "error": str(e)})
            continue
        batch_imgs.append(tensor)
        batch_meta.append(p)
        if len(batch_imgs) >= 128:
            flush()
    flush()

    if not paths:
        raise ValueError("没有成功读取任何图片")

    gz = torch.cat(zs, dim=0)
    gt = torch.cat(ts, dim=0) if ts else None
    return {
        "paths": paths,
        "rel_paths": rel_paths,
        "global": gz,
        "tokens": gt,
        "source": str(directory),
        "recursive": recursive,
        "total_files": len(files),
        "skipped": skipped,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed": round(time.time() - t0, 2),
        "is_late": gt is not None,
    }


@torch.no_grad()
def search_index(query_tensor, index, topk, model, device):
    if index is None or len(index["paths"]) == 0:
        raise ValueError("索引为空，请先构建索引")
    topk = max(1, min(int(topk), 100))
    qz, qt = model.encode(query_tensor.unsqueeze(0).to(device))
    gz = index["global"].to(device)
    gsim = (qz @ gz.T)[0]  # [N]

    n = gz.shape[0]
    coarse_k = min(max(50, topk), n)
    top_idx = gsim.topk(coarse_k).indices
    global_scores = gsim[top_idx]

    if index["tokens"] is not None and qt is not None:
        gt = index["tokens"].to(device)
        cand = gt[top_idx]  # [C, 16, D]
        # MaxSim: each query token picks max over candidate tokens, then mean.
        sim = torch.einsum("qd,cnd->cqn", qt[0], cand)
        late_scores = sim.max(dim=-1).values.mean(dim=-1)
        final_scores = late_scores
        mode = "late"
    else:
        final_scores = global_scores
        mode = "global"

    order = final_scores.argsort(descending=True)[:topk]
    results = []
    for j in order.tolist():
        idx = int(top_idx[j].item())
        results.append({
            "idx": idx,
            "rank": len(results) + 1,
            "name": index["paths"][idx].stem,
            "rel_path": index["rel_paths"][idx],
            "path": str(index["paths"][idx]),
            "score": round(float(final_scores[j].item()), 4),
            "global_score": round(float(global_scores[j].item()), 4),
        })
    return {"mode": mode, "topk": topk, "gallery_size": n, "results": results}


# ---------------------------------------------------------------------------
# SearchVerifier backend (Round 13 S1 Phase 1)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_index_search_verifier(directory, recursive, o_model, verifier, device,
                                batch_size=64, backend="search_verifier",
                                residual_mode=None, residual_beta=None):
    """Build a gallery index for the SearchVerifier backend.

    Per icon file:
      * alpha64: normalized foreground alpha on the 64x64 canvas (same
        normalization as ``preprocess_pil``: crop -> longest side 44 -> center);
      * neutral64 = alpha64 * FG + (1 - alpha64) * BG, i.e. the same
        dark-on-white deterministic gallery render used to train/evaluate
        SearchVerifier (``augment.make_views(neutral=True, deterministic=True)``);
      * O (SmallIconCNN) global [128] + tokens [16,128] from neutral64;
      * EPhi fine features F [df,16,16] from neutral64 (stored fp16);
      * alpha bank: alpha64 -> avg_pool2d x2 -> alpha32 -> avg_pool2d x2 -> alpha16
        (same convention as ``search_alignment.build_alpha_templates``).
    """
    from search_alignment import build_alpha_templates

    t0 = time.time()
    files = iter_image_files(directory, recursive)
    if not files:
        raise ValueError("目录下没有可用图片：%s" % directory)

    paths, rel_paths = [], []
    skipped = []
    gz_parts, gt_parts, fine_parts, alpha_parts = [], [], [], []
    batch_alpha, batch_meta = [], []
    fg = torch.tensor(FG, dtype=torch.float32).view(1, 3, 1, 1)
    bg = torch.tensor(BG, dtype=torch.float32).view(1, 3, 1, 1)

    def flush():
        if not batch_meta:
            return
        alpha_stack = torch.stack(batch_alpha, dim=0)             # [b,64,64]
        a1 = alpha_stack[:, None, :, :]                           # [b,1,64,64]
        neutral = (a1 * fg + (1.0 - a1) * bg).to(device)          # [b,3,64,64]
        z, tok = o_model.encode(neutral)
        gz_parts.append(z.detach().cpu())
        if tok is not None:
            gt_parts.append(tok.detach().cpu())
        _C, Fm = verifier.encode(neutral)                         # Fm [b,df,16,16]
        fine_parts.append(Fm.detach().to(torch.float16).cpu())
        alpha_parts.append(a1.detach().cpu())
        for p in batch_meta:
            paths.append(p)
            rel_paths.append(str(p.relative_to(directory)))
        batch_alpha.clear()
        batch_meta.clear()

    for p in files:
        try:
            _tensor, alpha = preprocess_file_with_alpha(p)
        except Exception as e:
            skipped.append({"path": str(p), "error": str(e)})
            continue
        alpha = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
        batch_alpha.append(torch.from_numpy(alpha))
        batch_meta.append(p)
        if len(batch_alpha) >= int(batch_size):
            flush()
    flush()

    if not paths:
        raise ValueError("没有成功读取任何图片")

    gz = torch.cat(gz_parts, dim=0)                               # [N,128]
    gt = torch.cat(gt_parts, dim=0) if gt_parts else None         # [N,16,128] or None
    fine = torch.cat(fine_parts, dim=0)                           # [N,df,16,16] fp16
    alpha64 = torch.cat(alpha_parts, dim=0)                       # [N,1,64,64] fp32
    alpha_bank = build_alpha_templates(alpha64, device=None, dtype=torch.float32)
    return {
        "paths": paths,
        "rel_paths": rel_paths,
        "global": gz,
        "tokens": gt,
        "fine": fine,
        "alpha_bank": alpha_bank,                                 # alpha64/alpha32/alpha16 [N,1,S,S]
        "source": str(directory),
        "recursive": recursive,
        "total_files": len(files),
        "skipped": skipped,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed": round(time.time() - t0, 2),
        "is_late": gt is not None,
        "backend": backend,
        "residual_mode": residual_mode,
        "residual_beta": residual_beta,
    }


@torch.no_grad()
def search_index_search_verifier(query_tensor, index, topk, o_model, verifier, device):
    """SearchVerifier retrieval: O global top-50 candidates -> verify scores.

    Mirrors the evaluation protocol ``verify_top50``: candidates are the O
    global top-50 (or all N when N < 50); the final order is the SearchVerifier
    pair score over those candidates.
    """
    if index is None or len(index["paths"]) == 0:
        raise ValueError("索引为空，请先构建索引")
    topk = max(1, min(int(topk), 100))
    q = query_tensor.unsqueeze(0).to(device)                      # [1,3,64,64]
    qz, qt = o_model.encode(q)
    gz = index["global"].to(device)
    gsim = (qz @ gz.T)[0]                                         # [N]
    n = int(gz.shape[0])
    coarse_k = min(max(50, topk), n)
    top_vals, top_idx = gsim.topk(coarse_k)                       # [C]
    cand_ids = top_idx.unsqueeze(0)                               # [1,C]
    fine_sel = index["fine"][top_idx].to(device=device, dtype=torch.float32)
    fine_sel = fine_sel.unsqueeze(0)                              # [1,C,df,16,16]
    alpha_bank = dict((k, v.to(device)) for k, v in index["alpha_bank"].items())
    verify_scores = verifier.score_pairs(q, cand_ids, fine_sel, alpha_bank)[0]  # [C]
    verify_scores = verify_scores.detach().cpu()

    # Optional O late MaxSim diagnostic within the candidate set.
    o_late = None
    if index.get("tokens") is not None and qt is not None:
        gt = index["tokens"].to(device)[top_idx]                  # [C,16,D]
        sim = torch.einsum("qd,cnd->cqn", qt[0], gt)
        o_late = sim.max(dim=-1).values.mean(dim=-1).detach().cpu()

    # Global rank of each candidate in the full gallery.
    order_all = gsim.argsort(descending=True)
    rank_all = torch.empty(n, dtype=torch.long, device=device)
    rank_all[order_all] = torch.arange(1, n + 1, device=device)
    cand_rank = rank_all[top_idx].detach().cpu()

    gsim_cpu = gsim.detach().cpu()
    order = verify_scores.argsort(descending=True)[:topk]
    results = []
    for j in order.tolist():
        idx = int(top_idx[j].item())
        item = {
            "idx": idx,
            "rank": len(results) + 1,
            "name": index["paths"][idx].stem,
            "rel_path": index["rel_paths"][idx],
            "path": str(index["paths"][idx]),
            "score": round(float(verify_scores[j].item()), 4),
            "global_score": round(float(gsim_cpu[j].item()), 4),
            "global_rank": int(cand_rank[j].item()),
        }
        if o_late is not None:
            item["o_hybrid_score"] = round(float(o_late[j].item()), 4)
        results.append(item)
    return {"mode": "search_verifier", "topk": topk, "gallery_size": n, "results": results}


@torch.no_grad()
def search_index_residual_verifier(query_tensor, index, topk, o_model, verifier,
                                   device, beta=None, hyps=None, cand_k=50):
    """Round 19 residual SearchVerifier retrieval (same protocol as eval).

    Mirrors ``eval_res_verifier.verify_scores_topk_search_res`` for a single
    query:
      * candidates = O global top-k (k = min(50, N));
      * hsim = O late MaxSim masked to those k candidates (-inf outside);
      * T_hat = verifier.align_pairs(maps, cand_idx, alpha_bank, 16+refine);
      * g = verifier.pair_scores(Fq, Fg[cand_idx], T_hat, maps, cand_idx, ...);
      * V_res = beta * hsim + g   (beta = 1/0.07 from ckpt; final ordering).
    Display shows at most min(topk, k) results (protocol candidate set is 50).
    """
    if index is None or len(index["paths"]) == 0:
        raise ValueError("索引为空，请先构建索引")
    if index.get("fine") is None or index.get("alpha_bank") is None:
        raise ValueError("索引缺少 fine 特征或 alpha 模板，请用当前后端重新构建索引")
    if index.get("tokens") is None:
        raise ValueError("residual_verifier 需要 O late tokens，请重新构建索引")
    from evaluate_mv import late_similarities, mask_to_topk
    from residual_verifier import RESIDUAL_BETA

    topk = max(1, min(int(topk), 100))
    beta_f = float(RESIDUAL_BETA if beta is None else beta)
    q = query_tensor.unsqueeze(0).to(device)                      # [1,3,64,64]
    qz, qt = o_model.encode(q)
    if qt is None:
        raise ValueError("O 模型没有 late tokens，无法使用 residual_verifier")
    gz = index["global"].to(device)
    gsim = (qz @ gz.T)                                            # [1,N]
    n = int(gz.shape[0])
    k = min(int(cand_k), n)
    top_vals, top_idx = gsim.topk(k, dim=1)                       # [1,k]
    cand_ids = top_idx                                            # [1,k]

    # O late similarity on the full gallery, masked to the O global top-k
    # exactly like mask_to_topk(gsim, lsim, 50) in the evaluation protocol.
    gt = index["tokens"].to(device)
    lsim_full = late_similarities(qt, gt)                         # [1,N]
    hsim_full = mask_to_topk(gsim, lsim_full, k)                  # [1,N], -inf outside
    hsim_sel = hsim_full[0, top_idx[0]]                           # [k]

    # residual g on the same candidates
    maps = verifier.query_maps(q)                                 # dict [1,...]
    _, Fq = verifier.encode(q)                                    # [1,df,16,16]
    alpha_bank = dict((key, v.to(device)) for key, v in index["alpha_bank"].items())
    T_hat = verifier.align_pairs(maps, cand_ids, alpha_bank, hyps=hyps,
                                 search_config=None)
    Fg_sel = index["fine"][top_idx[0]].to(device=device, dtype=torch.float32)
    Fg_sel = Fg_sel.unsqueeze(0)                                  # [1,k,df,16,16]
    g = verifier.pair_scores(Fq, Fg_sel, T_hat, maps, cand_ids, alpha_bank,
                             return_aux=False)[0]                 # [k]
    g = g.detach().float()
    v_res = beta_f * hsim_sel.to(dtype=g.dtype, device=g.device) + g  # [k]

    # Global rank of each candidate in the full gallery.
    order_all = gsim[0].argsort(descending=True)
    rank_all = torch.empty(n, dtype=torch.long, device=device)
    rank_all[order_all] = torch.arange(1, n + 1, device=device)
    cand_rank = rank_all[top_idx[0]]

    gsim_cpu = gsim[0].detach().cpu()
    hsim_cpu = hsim_sel.detach().cpu()
    g_cpu = g.detach().cpu()
    v_cpu = v_res.detach().cpu()
    # unrounded full-precision ordering; show at most topk results
    order = v_cpu.argsort(descending=True)[:min(topk, k)]
    results = []
    for j in order.tolist():
        idx = int(top_idx[0, j].item())
        item = {
            "idx": idx,
            "rank": len(results) + 1,
            "name": index["paths"][idx].stem,
            "rel_path": index["rel_paths"][idx],
            "path": str(index["paths"][idx]),
            "score": round(float(v_cpu[j].item()), 4),
            "score_raw": float(v_cpu[j].item()),
            "global_score": round(float(gsim_cpu[j].item()), 4),
            "global_rank": int(cand_rank[j].item()),
            "o_hybrid_score": round(float(hsim_cpu[j].item()), 4),
            "residual_g": round(float(g_cpu[j].item()), 4),
            "o_hybrid_beta_score": round(beta_f * float(hsim_cpu[j].item()), 4),
        }
        results.append(item)
    return {
        "mode": "residual_verifier",
        "topk": topk,
        "shown": len(results),
        "candidate_k": int(k),
        "gallery_size": n,
        "residual_beta": beta_f,
        "results": results,
    }


def thumbnail_bytes(path, size=128):
    """Return a display thumbnail: original colored artwork on white, or for
    single-channel mask files (as in data/icons) the normalized dark-on-white view."""
    with Image.open(path) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        if im.mode in ("L", "1"):
            tensor = preprocess_file(path)
            arr = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            out = Image.fromarray(arr, mode="RGB").resize((size, size), Image.LANCZOS)
        else:
            if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                bg.alpha_composite(rgba)
                out = bg.convert("RGB")
            else:
                out = im.convert("RGB")
            out.thumbnail((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()


def decode_data_url(data_url):
    if not data_url:
        raise ValueError("缺少图片数据")
    if "," in data_url:
        header, b64 = data_url.split(",", 1)
        if "base64" not in header:
            raise ValueError("图片数据格式不正确")
    else:
        b64 = data_url
    raw = base64.b64decode(b64, validate=False)
    if len(raw) > 30 * 1024 * 1024:
        raise ValueError("图片太大（限制 30MB）")
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def pick_folder_native():
    """Open the OS folder chooser on the machine running this server."""
    if sys.platform == "darwin":
        start = json.dumps(str(ROOT))
        script = (
            f"set startDir to POSIX file {start}\n"
            'POSIX path of (choose folder with prompt "选择图标文件夹" default location startDir)'
        )
        try:
            proc = subprocess.run(
                ["/usr/bin/osascript", "-e", script],
                capture_output=True, text=True, timeout=600,
            )
        except subprocess.TimeoutExpired:
            raise ValueError("选择窗口等待超时")
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            if "User canceled" in err or "-128" in err:
                raise ValueError("已取消选择")
            raise RuntimeError(err or "打开文件夹选择窗口失败")
        chosen = proc.stdout.strip()
    elif shutil.which("zenity"):
        proc = subprocess.run(
            ["zenity", "--file-selection", "--directory", "--title=选择图标文件夹"],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise ValueError("已取消选择")
        chosen = proc.stdout.strip()
    elif shutil.which("kdialog"):
        proc = subprocess.run(
            ["kdialog", "--getexistingdirectory", str(ROOT), "--title", "选择图标文件夹"],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise ValueError("已取消选择")
        chosen = proc.stdout.strip()
    else:
        raise ValueError("当前系统没有可用的原生文件夹选择器，请直接输入目录路径")
    chosen = chosen.strip()
    if not chosen:
        raise ValueError("未选择目录")
    return chosen.rstrip("/") or "/"


def status_payload():
    index = STATE["index"]
    info = {
        "ready": True,
        "model": {
            "backend": STATE.get("backend"),
            "ckpt": STATE["ckpt"],
            "o_ckpt": STATE.get("o_ckpt"),
            "device": str(STATE["device"]),
            "token_dim": STATE["token_dim"],
            "epoch": STATE["epoch"],
            "o_epoch": STATE.get("o_epoch"),
            "verifier_epoch": STATE.get("verifier_epoch"),
            "has_verifier": STATE.get("verifier") is not None,
            "residual_mode": STATE.get("residual_mode"),
            "residual_beta": STATE.get("residual_beta"),
            "residual_base": STATE.get("residual_base"),
            "saliency_ckpt": STATE["saliency_ckpt"],
        },
        "index": None,
    }
    if index is not None:
        info["index"] = {
            "size": len(index["paths"]),
            "source": index["source"],
            "recursive": index["recursive"],
            "built_at": index["built_at"],
            "elapsed": index["elapsed"],
            "total_files": index["total_files"],
            "skipped": len(index["skipped"]),
            "is_late": index["is_late"],
            "backend": index.get("backend", "legacy"),
            "has_fine": index.get("fine") is not None,
            "has_alpha": index.get("alpha_bank") is not None,
            "residual_mode": index.get("residual_mode"),
            "residual_beta": index.get("residual_beta"),
        }
    return info


class Handler(BaseHTTPRequestHandler):
    server_version = "IconRetrievalDemo/1.0"

    def log_message(self, fmt, *args):
        print("[http] " + (fmt % args), flush=True)

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body, content_type, status=200, cache=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", "public, max-age=3600")
        else:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            raise ValueError("请求体为空")
        if length > 35 * 1024 * 1024:
            raise ValueError("请求体太大")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            raise ValueError("请求体不是合法 JSON")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                html = (WEB_DIR / "index.html").read_bytes()
                self.send_bytes(html, "text/html; charset=utf-8")
                return
            if path == "/api/status":
                self.send_json(status_payload())
                return
            if path == "/api/image":
                qs = parse_qs(parsed.query)
                idx = int(qs.get("idx", ["-1"])[0])
                index = STATE["index"]
                if index is None or idx < 0 or idx >= len(index["paths"]):
                    self.send_json({"error": "无效的图片索引"}, 404)
                    return
                size = int(qs.get("size", ["128"])[0])
                size = max(16, min(size, 512))
                data = thumbnail_bytes(index["paths"][idx], size=size)
                self.send_bytes(data, "image/png", cache=True)
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            traceback.print_exc()
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            data = self.read_json_body()
            if path == "/api/pick-folder":
                folder = pick_folder_native()
                self.send_json({"ok": True, "path": folder})
                return
            if path == "/api/build":
                raw_path = str(data.get("path", "")).strip()
                if not raw_path:
                    raise ValueError("请输入索引目录路径")
                directory = Path(raw_path).expanduser()
                if not directory.is_absolute():
                    directory = ROOT / directory
                directory = directory.resolve()
                if not directory.is_dir():
                    raise ValueError(f"目录不存在：{directory}")
                recursive = bool(data.get("recursive", True))
                with STATE["lock"]:
                    if STATE.get("backend") in ("search_verifier", "residual_verifier"):
                        index = build_index_search_verifier(
                            directory, recursive, STATE["o_model"], STATE["verifier"], STATE["device"],
                            backend=STATE.get("backend") or "search_verifier",
                            residual_mode=STATE.get("residual_mode"),
                            residual_beta=STATE.get("residual_beta"),
                        )
                    else:
                        index = build_index(directory, recursive, STATE["model"], STATE["device"])
                    STATE["index"] = index
                self.send_json({"ok": True, "status": status_payload(), "skipped": index["skipped"][:30]})
                return
            if path == "/api/search":
                im = decode_data_url(data.get("image", ""))
                topk = int(data.get("topk", 12))
                query_tensor = preprocess_query_pil(im)
                with STATE["lock"]:
                    if STATE.get("backend") == "residual_verifier":
                        res = search_index_residual_verifier(
                            query_tensor, STATE["index"], topk, STATE["o_model"],
                            STATE["verifier"], STATE["device"],
                            beta=STATE.get("residual_beta"), hyps=STATE.get("hyps"),
                        )
                    elif STATE.get("backend") == "search_verifier":
                        res = search_index_search_verifier(
                            query_tensor, STATE["index"], topk, STATE["o_model"],
                            STATE["verifier"], STATE["device"],
                        )
                    else:
                        res = search_index(query_tensor, STATE["index"], topk, STATE["model"], STATE["device"])
                self.send_json({"ok": True, **res})
                return
            self.send_json({"error": "not found"}, 404)
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:
            traceback.print_exc()
            self.send_json({"error": f"服务器错误：{e}"}, 500)


def _resolve_ckpt(raw):
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "residual_verifier", "search_verifier", "legacy"],
                        help="auto: residual_verifier ckpt (residual_mode/beta) -> residual_verifier, "
                             "search_verifier ckpt (archive/cfg) -> search_verifier, else legacy")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT,
                        help="SearchVerifier ckpt (default Round 19 residual) or SmallIconCNN ckpt with --backend legacy")
    parser.add_argument("--o-ckpt", default=DEFAULT_O_CKPT, help="O (SmallIconCNN) candidate generator ckpt")
    parser.add_argument("--saliency-ckpt", default=DEFAULT_SALIENCY)
    parser.add_argument("--no-saliency", action="store_true", help="disable learned screenshot region extraction")
    parser.add_argument("--device", default=None, help="mps / cpu / auto")
    args = parser.parse_args()

    if args.device in (None, "auto"):
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    ckpt_path = _resolve_ckpt(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"找不到权重：{ckpt_path}")

    backend = args.backend
    if backend == "auto":
        backend = detect_ckpt_backend(ckpt_path)

    o_model = None
    verifier = None
    o_ckpt_str = None
    o_epoch = None
    verifier_epoch = None
    residual_mode = None
    residual_beta = None
    residual_base = None
    hyps = None
    if backend in ("search_verifier", "residual_verifier"):
        from search_verifier import load_search_ckpt
        from residual_verifier import RESIDUAL_MODE, RESIDUAL_BETA, check_residual_ckpt

        verifier, vckpt = load_search_ckpt(ckpt_path, device=device)
        verifier.eval()
        verifier_epoch = vckpt.get("epoch")
        has_residual = (vckpt.get("residual_mode") is not None
                        or vckpt.get("residual_beta") is not None)
        if has_residual:
            resid = check_residual_ckpt(vckpt, context="verifier ckpt %s" % ckpt_path)
            residual_mode = resid["mode"]
            residual_beta = float(resid["beta"])
            residual_base = resid["base"]
            if backend != "residual_verifier":
                print("[info] ckpt carries residual_* fields (mode=%s beta=%.12g): "
                      "using residual_verifier scoring (requested --backend %s)"
                      % (residual_mode, residual_beta, backend), flush=True)
                backend = "residual_verifier"
        elif backend == "residual_verifier":
            raise SystemExit(
                "--backend residual_verifier requires a ckpt with residual_mode/"
                "residual_beta (frozen: %s, %.12g): %s"
                % (RESIDUAL_MODE, RESIDUAL_BETA, ckpt_path))
        if backend == "residual_verifier":
            from search_alignment import make_hypotheses
            hyps = make_hypotheses(n_theta=int(verifier.cfg.get("search_n_theta", 24)))
        o_path = _resolve_ckpt(args.o_ckpt)
        if not o_path.exists():
            raise SystemExit(f"找不到候选生成权重 O：{o_path}")
        o_model, o_token_dim, o_epoch = load_model(o_path, device)
        o_model.eval()
        o_ckpt_str = _rel_to_root(o_path)
        model = o_model
        token_dim = o_token_dim
        epoch = verifier_epoch
    else:
        o_model, token_dim, epoch = load_model(ckpt_path, device)
        model = o_model

    if backend in ("search_verifier", "residual_verifier"):
        print(f"backend={backend} ckpt={_rel_to_root(ckpt_path)} o_ckpt={o_ckpt_str} "
              f"device={device} token_dim={token_dim} verifier_epoch={verifier_epoch} "
              f"o_epoch={o_epoch} residual_mode={residual_mode} residual_beta={residual_beta}",
              flush=True)
    else:
        print(f"backend=legacy ckpt={_rel_to_root(ckpt_path)} device={device} "
              f"token_dim={token_dim} epoch={epoch}", flush=True)

    sal_ckpt = None
    saliency = None
    if not args.no_saliency:
        sal_path = _resolve_ckpt(args.saliency_ckpt)
        if not sal_path.exists():
            print(f"[warn] 找不到截图区域权重：{sal_path}，已自动禁用 saliency", flush=True)
        else:
            try:
                sal_state = torch.load(str(sal_path), map_location=device)
                saliency = SaliencyNet().to(device)
                saliency.load_state_dict(sal_state["model"])
                saliency.eval()
                sal_ckpt = _rel_to_root(sal_path)
            except Exception as e:
                print(f"[warn] 加载截图区域权重失败（{e}），已自动禁用 saliency", flush=True)
                saliency = None
                sal_ckpt = None
    is_verifier = backend in ("search_verifier", "residual_verifier")
    STATE.update({
        "model": model,
        "o_model": o_model if is_verifier else None,
        "verifier": verifier if is_verifier else None,
        "backend": backend,
        "ckpt": _rel_to_root(ckpt_path),
        "o_ckpt": o_ckpt_str,
        "device": device,
        "token_dim": token_dim,
        "epoch": epoch,
        "o_epoch": o_epoch,
        "verifier_epoch": verifier_epoch,
        "residual_mode": residual_mode,
        "residual_beta": residual_beta,
        "residual_base": residual_base,
        "hyps": hyps,
        "saliency": saliency,
        "saliency_ckpt": sal_ckpt,
    })
    print(f"saliency={sal_ckpt}", flush=True)
    print(f"open http://{args.host}:{args.port}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
