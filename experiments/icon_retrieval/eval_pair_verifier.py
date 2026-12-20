"""Round 10 D1 CCAV evaluation: O global top-50 candidates re-ranked by a
candidate-conditioned aligned pair verifier.

Protocol (frozen, identical query construction to evaluate_mv.build_queries):
  - gallery = split icons, neutral deterministic clean 64px renders;
  - clean (seed 100) / rot (seed 101) / sim (seed 1) / sim_extra (seed 2) /
    sim_occl (seed 3, add_occluder size=24), labels = 2x gallery;
  - head ``global``  : O global cosine over all gallery;
    head ``late``    : O plain MaxSim over all gallery;
    head ``hybrid_top50`` : O late masked to O global top-50 (evaluate_mv);
    head ``verify_top50`` : verification score of the candidate pairs in the
        O global top-50, -inf outside (same masking semantics as
        hybrid_top50; top-1 / R@k / MRR are decided by verify score within
        the O global top-50).
  Also reports 8/16/24/32px occlusion scan, 24px cov buckets, O global top-50
  recall, fix/broken flips vs O hybrid_top50, and a Material-proxy zero-shot
  sanity (not a criterion).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from augment import make_views
from evaluate import load_masks, metrics_from_sim
from evaluate_mv import (
    build_queries, extract, late_similarities, load_model_from_ckpt,
    mask_to_topk,
)
from pair_verifier import load_verifier_ckpt
from probe_distractors import add_occluder

ROOT = Path(__file__).resolve().parent
CONDS = ("clean", "rot", "sim", "sim_extra", "sim_occl")
REG_CONDS = ("clean", "rot", "sim", "sim_extra")
DEFAULT_SIZES = "8,16,24,32"
DEFAULT_O_CKPT = "runs/r2_ctrl_late_corr_broad/best.pt"
DEFAULT_DATA_MP = "data_material_proxy"
COV_BUCKETS = (
    ("<0.10", -1.0, 0.10),
    ("0.10-0.25", 0.10, 0.25),
    ("0.25-0.40", 0.25, 0.40),
    ("0.40-0.50", 0.40, 0.50),
    (">=0.50", 0.50, 10.0),
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def encode_split(verifier, images, batch_size=128):
    """Encode images with E_phi -> (C [N,Dc,8,8], F [N,Df,16,16])."""
    cs, fs = [], []
    for s in range(0, images.shape[0], batch_size):
        c, f = verifier.encode(images[s:s + batch_size])
        cs.append(c)
        fs.append(f)
    return torch.cat(cs, 0), torch.cat(fs, 0)


@torch.no_grad()
def verify_scores_topk(verifier, Cq_all, Fq_all, Cg_gallery, Fg_gallery, gsim,
                       topk=50, chunk_q=16):
    """Score the O global top-k candidates of every query with the verifier.

    Returns a full [Q, N] matrix with verify scores at the O global top-k
    positions and -inf elsewhere (same masking semantics as
    evaluate_mv.mask_to_topk, with the late score replaced by verify score).
    """
    Q, N = gsim.shape
    k = min(int(topk), N)
    idx = gsim.topk(k, dim=1).indices
    out = torch.full((Q, N), float("-inf"), dtype=torch.float32, device=gsim.device)
    for s in range(0, Q, chunk_q):
        e = min(Q, s + chunk_q)
        cand_idx = idx[s:e]                                # [c, k]
        Cg = Cg_gallery[cand_idx]                          # [c, k, Dc, 8, 8]
        Fg = Fg_gallery[cand_idx]                          # [c, k, Df, 16, 16]
        scores = verifier.pair_scores(Cq_all[s:e], Fq_all[s:e], Cg, Fg,
                                      return_aux=False)    # [c, k]
        block = torch.full((e - s, N), float("-inf"), dtype=scores.dtype,
                           device=scores.device)
        block.scatter_(1, cand_idx, scores)
        out[s:e] = block
    return out


def topk_recall(gsim_cpu, labels_cpu, topk=50):
    N = gsim_cpu.shape[1]
    out = {}
    top = min(int(topk), N)
    idx = gsim_cpu.topk(top, dim=1).indices
    out["top%d_recall" % top] = float((idx == labels_cpu[:, None]).any(1).float().mean())
    for k in (10, 20, 50):
        kk = min(k, N)
        if kk == top:
            continue
        ii = gsim_cpu.topk(kk, dim=1).indices
        out["top%d_recall" % kk] = float((ii == labels_cpu[:, None]).any(1).float().mean())
    return out


def flip_stats(labels_cpu, base_sim_cpu, new_sim_cpu):
    b_pred = base_sim_cpu.argmax(dim=1)
    n_pred = new_sim_cpu.argmax(dim=1)
    b_ok = b_pred == labels_cpu
    n_ok = n_pred == labels_cpu
    fixed = int((~b_ok & n_ok).sum().item())
    broken = int((b_ok & ~n_ok).sum().item())
    return {
        "fixed": fixed,
        "broken": broken,
        "net": fixed - broken,
        "base_wrong": int((~b_ok).sum().item()),
        "new_wrong": int((~n_ok).sum().item()),
        "num_queries": int(labels_cpu.numel()),
    }


@torch.no_grad()
def evaluate_single_condition(verifier, o_model, query_imgs, gz, gt, Cg, Fg,
                              labels, topk=50, chunk_q=16, need_preds=False):
    """Metrics for one query condition on a fixed gallery.

    Returns (res, preds) where res = {"metrics": {head: metrics},
    "topk_recall": ..., "flip": ...} (topk_recall/flip only with verifier),
    and preds (only if need_preds and verifier is not None).
    """
    qz, qt = extract(o_model, query_imgs)
    gsim = qz @ gz.T
    lsim = late_similarities(qt, gt) if (gt is not None and qt is not None) else None
    labels_cpu = labels.detach().cpu()
    res = {"metrics": {
        "global": metrics_from_sim(gsim.detach().cpu(), labels_cpu),
    }}
    hsim = None
    if lsim is not None:
        lsim_cpu = lsim.detach().cpu()
        res["metrics"]["late"] = metrics_from_sim(lsim_cpu, labels_cpu)
        hsim = mask_to_topk(gsim, lsim, topk)
        res["metrics"]["hybrid_top%d" % topk] = metrics_from_sim(hsim.detach().cpu(), labels_cpu)

    preds = None
    if verifier is not None:
        Cq, Fq = encode_split(verifier, query_imgs)
        V = verify_scores_topk(verifier, Cq, Fq, Cg, Fg, gsim, topk=topk,
                               chunk_q=chunk_q)
        V_cpu = V.detach().cpu()
        res["metrics"]["verify_top%d" % topk] = metrics_from_sim(V_cpu, labels_cpu)
        res["topk_recall"] = topk_recall(gsim.detach().cpu(), labels_cpu, topk)
        if hsim is not None:
            res["flip"] = flip_stats(labels_cpu, hsim.detach().cpu(), V_cpu)
        if need_preds:
            preds = {
                "labels": labels_cpu,
                "verify_pred": V_cpu.argmax(dim=1),
                "hybrid_pred": hsim.detach().cpu().argmax(dim=1) if hsim is not None else None,
                "global_pred": gsim.detach().cpu().argmax(dim=1),
                "late_pred": lsim.detach().cpu().argmax(dim=1) if lsim is not None else None,
            }
    return res, preds


@torch.no_grad()
def prepare_gallery_context(verifier, o_model, gallery_imgs):
    gz, gt = extract(o_model, gallery_imgs)
    if verifier is None:
        return gz, gt, None, None
    Cg, Fg = encode_split(verifier, gallery_imgs)
    return gz, gt, Cg, Fg


def _add_cond(container, cond, res):
    for head, m in res["metrics"].items():
        container["metrics"].setdefault(head, {})[cond] = m
    if "topk_recall" in res:
        container.setdefault("topk_recall", {})[cond] = res["topk_recall"]
    if "flip" in res:
        container.setdefault("flip", {})[cond] = res["flip"]


@torch.no_grad()
def evaluate_standard(verifier, o_model, gallery_masks, distractor_masks, device,
                      conds=CONDS, topk=50, chunk_q=16, need_preds=False):
    """The 5-condition standard protocol (evaluate_mv.build_queries) with O and
    verifier heads.  With verifier=None returns O global/late/hybrid only.

    Returns {"conds":..., "metrics": {head: {cond: metrics}},
    "topk_recall": {cond: ...}, "flip": {cond: ...}} plus "preds" when
    need_preds (dict cond -> predictions on CPU).
    """
    gallery_imgs, cond_imgs = build_queries(gallery_masks, distractor_masks, device)
    n = gallery_masks.shape[0]
    labels = torch.cat([torch.arange(n), torch.arange(n)])
    gz, gt, Cg, Fg = prepare_gallery_context(verifier, o_model, gallery_imgs)
    out = {"conds": list(conds), "metrics": {}, "topk_recall": {}, "flip": {}}
    preds_all = {}
    for cond in conds:
        res, preds = evaluate_single_condition(
            verifier, o_model, cond_imgs[cond], gz, gt, Cg, Fg, labels,
            topk=topk, chunk_q=chunk_q, need_preds=need_preds,
        )
        _add_cond(out, cond, res)
        if need_preds and preds is not None:
            preds_all[cond] = preds
    if need_preds:
        out["preds"] = preds_all
    return out


@torch.no_grad()
def occlusion_scan(verifier, o_model, gallery_masks, distractor_masks, device,
                   sizes=(8, 16, 24, 32), topk=50, chunk_q=16):
    """Size scan using evaluate_mv's exact sim queries + add_occluder seed 3."""
    gallery_imgs, cond_imgs = build_queries(gallery_masks, distractor_masks, device)
    n = gallery_masks.shape[0]
    labels = torch.cat([torch.arange(n), torch.arange(n)])
    gz, gt, Cg, Fg = prepare_gallery_context(verifier, o_model, gallery_imgs)
    sim_q = cond_imgs["sim"]
    by_size = {}
    for size in sizes:
        q_imgs = add_occluder(sim_q, torch.Generator().manual_seed(3), device,
                              size=int(size))
        res, _ = evaluate_single_condition(
            verifier, o_model, q_imgs, gz, gt, Cg, Fg, labels,
            topk=topk, chunk_q=chunk_q, need_preds=False,
        )
        by_size[str(int(size))] = res
    return {
        "protocol": ("evaluate_mv sim queries (make_views seed 1) + add_occluder "
                     "(seed 3), only block size varies; labels=2x gallery, "
                     "topk=%d" % int(topk)),
        "sizes_px": [int(s) for s in sizes],
        "by_size": by_size,
    }


@torch.no_grad()
def cov_buckets_24px(standard_preds, gallery_masks, device, topk=50):
    """24px cov stratification using standard['preds']['sim_occl'].

    cov = sum(alpha inside 24px block) / sum(alpha of query), alpha from
    make_views(..., return_parts=True) seed 1 (same images as sim condition);
    block mask from add_occluder(seed 3, size=24, return_mask=True).
    """
    if standard_preds is None or "sim_occl" not in standard_preds:
        return {"skipped": True, "reason": "no verify predictions for sim_occl"}
    n = gallery_masks.shape[0]
    idx = torch.arange(n)
    sim_imgs, parts = make_views(
        gallery_masks, idx, torch.Generator().manual_seed(1), device,
        neutral=False, clean_prob=0.0, scale_range=(0.85, 1.10), max_shift=0.08,
        return_parts=True,
    )
    alpha = parts["alpha"]
    # rebuild the exact sim condition images + 24px block mask
    gallery_imgs, cond_imgs = build_queries(gallery_masks, None, device)
    sim_q = cond_imgs["sim"]
    rebuild_diff = float((sim_imgs - sim_q).abs().max().item())
    _, block_mask = add_occluder(sim_q, torch.Generator().manual_seed(3), device,
                                 size=24, return_mask=True)
    alpha_sum = alpha.sum(dim=(1, 2, 3)).clamp_min(1e-8)
    cov = (alpha * block_mask).sum(dim=(1, 2, 3)) / alpha_sum
    cov_np = cov.detach().cpu().numpy()
    preds = standard_preds["sim_occl"]
    labels_np = preds["labels"].numpy()
    verify_ok = (preds["verify_pred"].numpy() == labels_np)
    hybrid_ok = (preds["hybrid_pred"].numpy() == labels_np) if preds["hybrid_pred"] is not None else None
    global_ok = preds["global_pred"].numpy() == labels_np
    late_ok = (preds["late_pred"].numpy() == labels_np) if preds["late_pred"] is not None else None

    def _q(v, p):
        try:
            return float(torch.quantile(torch.tensor(v, dtype=torch.float32), p))
        except Exception:
            return None

    out = {
        "protocol": ("cov = alpha mass inside the 24px block / total query alpha; "
                     "buckets same as round4_h2_step1_stratify"),
        "num_queries": int(cov_np.shape[0]),
        "cov_stats": {
            "mean": float(cov_np.mean()),
            "median": float(torch.tensor(cov_np).median()),
            "q10": _q(cov_np, 0.10), "q25": _q(cov_np, 0.25),
            "q75": _q(cov_np, 0.75), "q90": _q(cov_np, 0.90),
        },
        "checks": {"sim_rebuild_max_abs_diff": rebuild_diff},
        "buckets": {},
    }
    for name, lo, hi in COV_BUCKETS:
        m = (cov_np >= lo) & (cov_np < hi)
        cnt = int(m.sum())
        entry = {
            "n": cnt,
            "cov_mean": float(cov_np[m].mean()) if cnt else None,
            "verify_top%d_r1" % topk: float(verify_ok[m].mean()) if cnt else None,
            "verify_errors": int((~verify_ok[m]).sum()) if cnt else 0,
        }
        if hybrid_ok is not None:
            entry["hybrid_top%d_r1" % topk] = float(hybrid_ok[m].mean()) if cnt else None
            entry["hybrid_errors"] = int((~hybrid_ok[m]).sum()) if cnt else 0
        entry["global_r1"] = float(global_ok[m].mean()) if cnt else None
        if late_ok is not None:
            entry["late_r1"] = float(late_ok[m].mean()) if cnt else None
        out["buckets"][name] = entry
    return out


@torch.no_grad()
def evaluate_material_proxy(verifier, o_model, device, topk=50, chunk_q=16,
                            limit_icons=None, data_dir=DEFAULT_DATA_MP):
    """Zero-shot Material-proxy sanity (same layout as eval_cross_renderer).

    Not a pre-registered criterion (cross-renderer); reported for sanity only.
    """
    data = Path(data_dir)
    if not data.is_absolute():
        data = ROOT / data
    gal = torch.load(str(data / "gallery.pt"), map_location="cpu")
    qd = torch.load(str(data / "queries.pt"), map_location="cpu")
    meta_path = data / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    gallery_masks = gal["masks"].float()
    gallery_rgb = gal.get("gallery_rgb")
    n = gallery_masks.shape[0]
    if limit_icons is not None and limit_icons < n:
        n = int(limit_icons)
        gallery_masks = gallery_masks[:n]
        if gallery_rgb is not None:
            gallery_rgb = gallery_rgb[:n]
    if gallery_rgb is None:
        gallery_rgb = make_views(
            gallery_masks, torch.arange(n), torch.Generator().manual_seed(0), device,
            neutral=True, deterministic=True,
        )[:n]
    gallery_rgb = gallery_rgb.float().to(device)

    q_meta = meta.get("query_meta", [])
    if limit_icons is not None:
        keep = [i for i, m in enumerate(q_meta) if m["icon_id"] < n]
    else:
        keep = list(range(len(q_meta)))
    labels_repeat = torch.cat([torch.arange(n), torch.arange(n)])
    idx = torch.arange(n)
    conds = ("icon_clean", "icon_rot", "icon_sim", "crop")
    q_imgs, q_labels = {}, {}
    q_imgs["icon_clean"] = make_views(
        gallery_masks, idx, torch.Generator().manual_seed(0), device,
        neutral=True, deterministic=True,
    )
    q_labels["icon_clean"] = labels_repeat
    q_imgs["icon_rot"] = make_views(
        gallery_masks, idx, torch.Generator().manual_seed(101), device,
        neutral=True, clean_prob=0.0, scale_range=(1.0, 1.0), max_shift=0.0,
    )
    q_labels["icon_rot"] = labels_repeat
    q_imgs["icon_sim"] = make_views(
        gallery_masks, idx, torch.Generator().manual_seed(1), device,
        neutral=False, clean_prob=0.0, scale_range=(0.85, 1.10), max_shift=0.08,
    )
    q_labels["icon_sim"] = labels_repeat
    crops = qd["crops_64"].float() / 255.0
    labels = qd["labels"]
    if keep and len(keep) != crops.shape[0]:
        crops = crops[keep]
        labels = labels[keep]
    elif limit_icons is not None and len(keep) == 0:
        crops = crops[:0]
        labels = labels[:0]
    q_imgs["crop"] = crops.to(device)
    q_labels["crop"] = labels

    gz, gt, Cg, Fg = prepare_gallery_context(verifier, o_model, gallery_rgb)
    out = {"conds": list(conds), "limit_icons": limit_icons, "num_gallery": int(n),
           "metrics": {}, "topk_recall": {}, "flip": {}}
    for cond in conds:
        if q_imgs[cond].shape[0] == 0:
            continue
        res, _ = evaluate_single_condition(
            verifier, o_model, q_imgs[cond], gz, gt, Cg, Fg, q_labels[cond],
            topk=topk, chunk_q=chunk_q, need_preds=False,
        )
        _add_cond(out, cond, res)
    return out


def _strip_preds(standard):
    if "preds" in standard:
        standard = dict(standard)
        standard.pop("preds", None)
    return standard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True,
                        help="PairVerifier checkpoint (runs/r10_ccav_*/best.pt)")
    parser.add_argument("--o-ckpt", type=str, default=DEFAULT_O_CKPT,
                        help="frozen Phase-1 retriever O checkpoint")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--sizes", type=str, default=DEFAULT_SIZES)
    parser.add_argument("--chunk-q", type=int, default=16,
                        help="queries per verifier pair chunk")
    parser.add_argument("--skip-scan", action="store_true")
    parser.add_argument("--skip-material-proxy", action="store_true")
    parser.add_argument("--mp-limit-icons", type=int, default=None,
                        help="limit Material-proxy gallery icons (smoke only)")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true",
                        help="allow overwriting an existing --out file")
    args = parser.parse_args()

    if args.out and Path(args.out).exists() and not args.overwrite:
        raise SystemExit("refusing to overwrite existing file: %s (pass --overwrite)" % args.out)
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    gallery_masks = load_masks(splits[args.split])
    distractor_masks = load_masks(splits["train"])

    o_model, o_info = load_model_from_ckpt(ROOT / args.o_ckpt, device)
    verifier, vckpt = load_verifier_ckpt(ROOT / args.ckpt, device)
    print("ckpt=%s epoch=%s cfg=%s | o_ckpt=%s split=%s gallery=%d topk=%d device=%s"
          % (args.ckpt, vckpt.get("epoch"), verifier.cfg, args.o_ckpt, args.split,
             len(splits[args.split]), args.topk, device), flush=True)

    timings = {}
    t_all = time.time()

    t0 = time.time()
    standard = evaluate_standard(
        verifier, o_model, gallery_masks, distractor_masks, device,
        conds=CONDS, topk=args.topk, chunk_q=args.chunk_q, need_preds=True,
    )
    timings["standard"] = time.time() - t0
    std_preds = standard.get("preds", {})
    standard_out = _strip_preds(standard)

    hkey = "verify_top%d" % args.topk
    print("standard verify R@1:", {
        c: round(standard_out["metrics"][hkey][c]["recall@1"], 4) for c in CONDS
    }, flush=True)
    print("standard O hybrid R@1:", {
        c: round(standard_out["metrics"]["hybrid_top%d" % args.topk][c]["recall@1"], 4)
        for c in CONDS
    }, flush=True)

    t1 = time.time()
    cov = cov_buckets_24px(std_preds, gallery_masks, device, topk=args.topk)
    timings["cov_buckets"] = time.time() - t1
    print("cov buckets 24px verify R@1:", {
        b: (None if v["verify_top%d_r1" % args.topk] is None
            else round(v["verify_top%d_r1" % args.topk], 4))
        for b, v in cov.get("buckets", {}).items()
    }, flush=True)

    t2 = time.time()
    if args.skip_scan:
        scan = {"skipped": True}
    else:
        scan = occlusion_scan(
            verifier, o_model, gallery_masks, distractor_masks, device,
            sizes=sizes, topk=args.topk, chunk_q=args.chunk_q,
        )
        print("scan verify R@1:", {
            s: round(scan["by_size"][s]["metrics"][hkey]["recall@1"], 4)
            for s in scan["by_size"]
        }, flush=True)
    timings["scan"] = time.time() - t2

    t3 = time.time()
    if args.skip_material_proxy:
        mp = {"skipped": True}
    else:
        mp = evaluate_material_proxy(
            verifier, o_model, device, topk=args.topk, chunk_q=args.chunk_q,
            limit_icons=args.mp_limit_icons,
        )
        print("material-proxy verify R@1:", {
            c: round(mp["metrics"][hkey][c]["recall@1"], 4)
            for c in mp["metrics"].get(hkey, {})
        }, flush=True)
    timings["material_proxy"] = time.time() - t3
    timings["total"] = time.time() - t_all

    code_hashes = {}
    for fname in ("pair_verifier.py", "eval_pair_verifier.py",
                  "train_pair_verifier.py", "evaluate_mv.py", "augment.py",
                  "probe_distractors.py", "model.py", "occ_aware.py"):
        p = ROOT / fname
        if p.exists():
            code_hashes[fname] = sha256_file(p)
    ckpt_hashes = {}
    for tag, rel in (("verifier", args.ckpt), ("O", args.o_ckpt)):
        p = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if p.exists():
            ckpt_hashes[tag] = sha256_file(p)

    out = {
        "stage": "eval_pair_verifier",
        "round": 10,
        "direction": "D1_CCAV",
        "ckpt": args.ckpt,
        "ckpt_epoch": vckpt.get("epoch"),
        "verifier_cfg": vckpt.get("cfg"),
        "o_ckpt": args.o_ckpt,
        "verifier_ckpt_sha256": ckpt_hashes.get("verifier"),
        "o_ckpt_sha256": ckpt_hashes.get("O"),
        "split": args.split,
        "num_gallery": int(len(splits[args.split])),
        "topk": int(args.topk),
        "protocol": ("evaluate_mv.build_queries exact 5 conditions (gallery seed0; "
                     "clean 100; rot 101; sim 1; sim_extra 2; sim_occl 3 size=24); "
                     "global/late/hybrid_top50 as evaluate_mv; verify_top50 = "
                     "verify score on O global top-k, -inf outside (same masking "
                     "as hybrid_top50)."),
        "standard": standard_out,
        "cov_buckets_24px": cov,
        "occlusion_scan": scan,
        "material_proxy": mp,
        "timing_s": timings,
        "code_hashes": code_hashes,
        "env": {"platform": torch.__version__, "device": str(device)},
        "args": vars(args),
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print("saved", args.out, flush=True)
    print("elapsed: standard %.1fs cov %.1fs scan %.1fs mp %.1fs total %.1fs"
          % (timings["standard"], timings["cov_buckets"], timings["scan"],
             timings["material_proxy"], timings["total"]), flush=True)


if __name__ == "__main__":
    main()
