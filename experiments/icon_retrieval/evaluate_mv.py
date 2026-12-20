"""Evaluation for multi-vector (late-interaction) icon retrieval."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from augment import make_views
from evaluate import load_masks, metrics_from_sim
from model import SmallIconCNN
from occ_aware import TRIM_FRAC
from probe_distractors import add_extra_icon, add_occluder

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def extract(model, images, batch_size=128, return_vis=False):
    """images: [N,3,64,64] on device.

    Returns (global [N,D], tokens [N,M,D] or None) on device; with
    return_vis=True returns (global, tokens, visibility_logits [N,M] or None).
    """
    model.eval()
    zs, ts, vs = [], [], []
    for s in range(0, images.shape[0], batch_size):
        chunk = images[s:s + batch_size]
        if return_vis:
            z, t, v = model.encode(chunk, return_vis=True)
            zs.append(z)
            if t is not None:
                ts.append(t)
            vs.append(v)
        else:
            z, t = model.encode(chunk)
            zs.append(z)
            if t is not None:
                ts.append(t)
    z = torch.cat(zs, 0)
    t = torch.cat(ts, 0) if ts else None
    if return_vis:
        v = torch.cat(vs, 0) if vs and vs[0] is not None else None
        return z, t, v
    return z, t


def late_similarities(q, g, chunk=16, trim_frac=None, query_weights=None):
    """MaxSim: [Q,M,D] x [N,M,D] -> [Q,N]; max over gallery tokens, mean over query tokens.

    trim_frac (H2-B): keep the best round(trim_frac*M) query tokens per pair.
    query_weights [Q,M] (H2-C): weighted MaxSim sum_j w_j*best_j / sum_j w_j.
    Default (None, None) is the original plain MaxSim.
    """
    qn, m, d = q.shape
    gn = g.shape[0]
    gflat = g.reshape(gn * m, d)
    outs = []
    for s in range(0, qn, chunk):
        qc = q[s:s + chunk]
        c = qc.shape[0]
        sim = (qc.reshape(c * m, d) @ gflat.T).reshape(c, m, gn, m)
        best = sim.max(dim=-1).values                     # [c, m, gn]
        if trim_frac is not None:
            k = max(1, int(round(trim_frac * m)))
            score = best.permute(0, 2, 1).topk(k, dim=-1).values.mean(dim=-1)
        elif query_weights is not None:
            w = query_weights[s:s + chunk].to(device=best.device, dtype=best.dtype)
            denom = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            score = (best * w[:, :, None]).sum(dim=1) / denom
        else:
            score = best.mean(dim=1)
        outs.append(score)
    return torch.cat(outs, 0)


def mask_to_topk(global_sim, late_sim, k):
    k = min(k, global_sim.shape[1])
    topk = global_sim.topk(k, dim=1).indices
    mask = torch.zeros_like(global_sim, dtype=torch.bool)
    mask.scatter_(1, topk, True)
    return late_sim.masked_fill(~mask, float("-inf"))


def build_queries(gallery_masks, distractor_masks, device):
    n = gallery_masks.shape[0]
    idx = torch.arange(n)
    gallery = make_views(gallery_masks, idx, torch.Generator().manual_seed(0), device,
                         neutral=True, deterministic=True)[:n]
    conds = {}
    conds["clean"] = make_views(gallery_masks, idx, torch.Generator().manual_seed(100), device,
                                neutral=True, deterministic=True)
    conds["rot"] = make_views(gallery_masks, idx, torch.Generator().manual_seed(101), device,
                              neutral=True, clean_prob=0.0, scale_range=(1.0, 1.0), max_shift=0.0)
    gen_sim = torch.Generator().manual_seed(1)
    sim_q = make_views(gallery_masks, idx, gen_sim, device, neutral=False, clean_prob=0.0,
                       scale_range=(0.85, 1.10), max_shift=0.08)
    conds["sim"] = sim_q
    if distractor_masks is not None:
        conds["sim_extra"] = add_extra_icon(sim_q, distractor_masks,
                                            torch.Generator().manual_seed(2), device)
        conds["sim_occl"] = add_occluder(sim_q, torch.Generator().manual_seed(3), device)
    return gallery, conds


def scoring_mode(model):
    """H2 scoring mode attached to the model: 'none' (plain MaxSim), 'trim' or 'gate'."""
    mode = getattr(model, "scoring_mode", "none")
    if mode in (None, "", "auto"):
        mode = "gate" if getattr(model, "vis_head", None) is not None else "none"
    if mode not in ("none", "trim", "gate"):
        raise ValueError(f"unknown scoring_mode={mode!r}")
    return mode


def query_late(model, images, gt):
    """Extract query embeddings and compute mode-aware late similarities [Q,N].

    Default models (scoring_mode='none') take the exact legacy code path.
    """
    mode = scoring_mode(model)
    if mode == "gate":
        qz, qt, qv = extract(model, images, return_vis=True)
        if qv is None:
            raise ValueError("scoring_mode='gate' but model has no visibility head")
        weights = 1.0 - torch.sigmoid(qv)
        lsim = late_similarities(qt, gt, query_weights=weights)
    elif mode == "trim":
        qz, qt = extract(model, images)
        lsim = late_similarities(qt, gt, trim_frac=TRIM_FRAC)
    else:
        qz, qt = extract(model, images)
        lsim = late_similarities(qt, gt)
    return qz, lsim


@torch.no_grad()
def evaluate(model, gallery_masks, distractor_masks, device,
             conds=("clean", "rot", "sim", "sim_extra", "sim_occl"), topk=50):
    n = gallery_masks.shape[0]
    labels = torch.cat([torch.arange(n), torch.arange(n)])
    gallery_imgs, cond_imgs = build_queries(gallery_masks, distractor_masks, device)
    gz, gt = extract(model, gallery_imgs)
    mode = scoring_mode(model)
    result = {"global": {}, "late": {}, f"hybrid_top{topk}": {}}
    for cond in conds:
        if cond not in cond_imgs:
            continue
        if mode == "gate":
            qz, qt, qv = extract(model, cond_imgs[cond], return_vis=True)
            if qv is None:
                raise ValueError("scoring_mode='gate' but model has no visibility head")
        else:
            qz, qt = extract(model, cond_imgs[cond])
            qv = None
        gsim = qz @ gz.T
        result["global"][cond] = metrics_from_sim(gsim.cpu(), labels)
        if gt is not None and qt is not None:
            if mode == "gate":
                lsim = late_similarities(qt, gt, query_weights=1.0 - torch.sigmoid(qv))
            elif mode == "trim":
                lsim = late_similarities(qt, gt, trim_frac=TRIM_FRAC)
            else:
                lsim = late_similarities(qt, gt)
            result["late"][cond] = metrics_from_sim(lsim.cpu(), labels)
            hsim = mask_to_topk(gsim, lsim, topk)
            result[f"hybrid_top{topk}"][cond] = metrics_from_sim(hsim.cpu(), labels)
    return result


def infer_model_from_state(state):
    """Infer SmallIconCNN architecture config from a checkpoint state dict."""
    if "token3_proj.weight" in state:
        token_res = 8
        token_dim = int(state["token3_proj.weight"].shape[0])
    elif "token_proj.weight" in state:
        token_res = 4
        token_dim = int(state["token_proj.weight"].shape[0])
    else:
        token_res = 4
        token_dim = None
    moe_experts = int(state["moe.router.2.weight"].shape[0]) if "moe.router.2.weight" in state else 0
    moe_rank = int(state["moe.experts.0.0.weight"].shape[0]) if "moe.experts.0.0.weight" in state else 32
    vis_hidden = int(state["vis_head.0.weight"].shape[0]) if "vis_head.0.weight" in state else 0
    return {"token_dim": token_dim, "token_res": token_res,
            "moe_experts": moe_experts, "moe_rank": moe_rank,
            "vis_hidden": vis_hidden}


def load_model_from_ckpt(ckpt_path, device):
    """Load a SmallIconCNN state dict, inferring token/moe/visibility config from keys."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    cfg = infer_model_from_state(state)
    model = SmallIconCNN(
        token_dim=cfg["token_dim"], token_res=cfg["token_res"],
        moe_experts=cfg["moe_experts"], moe_rank=cfg["moe_rank"],
        vis_hidden=cfg["vis_hidden"],
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    args = ckpt.get("args") or {}
    mode = args.get("occ_mode", "none") or "none"
    if mode == "gate" and cfg["vis_hidden"] == 0:
        raise ValueError("checkpoint args say occ_mode=gate but state has no vis_head")
    model.scoring_mode = mode
    info = {"epoch": ckpt.get("epoch"), "token_dim": cfg["token_dim"],
            "token_res": cfg["token_res"], "vis_hidden": cfg["vis_hidden"],
            "moe_experts": cfg["moe_experts"], "scoring_mode": mode, "args": args}
    return model, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="runs/late_cnn/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    gallery_masks = load_masks(splits[args.split])
    distractor_masks = load_masks(splits["train"])

    model, info = load_model_from_ckpt(ROOT / args.ckpt, device)
    print(f"ckpt={args.ckpt} token_dim={info['token_dim']} split={args.split} "
          f"gallery={len(splits[args.split])} scoring_mode={info['scoring_mode']}")

    res = evaluate(model, gallery_masks, distractor_masks, device, topk=args.topk)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
