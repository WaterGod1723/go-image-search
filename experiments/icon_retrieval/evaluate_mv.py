"""Evaluation for multi-vector (late-interaction) icon retrieval."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from augment import make_views
from evaluate import load_masks, metrics_from_sim
from model import SmallIconCNN
from probe_distractors import add_extra_icon, add_occluder

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def extract(model, images, batch_size=128):
    """images: [N,3,64,64] on device. Returns (global [N,D], tokens [N,M,D] or None) on device."""
    model.eval()
    zs, ts = [], []
    for s in range(0, images.shape[0], batch_size):
        z, t = model.encode(images[s:s + batch_size])
        zs.append(z)
        if t is not None:
            ts.append(t)
    z = torch.cat(zs, 0)
    t = torch.cat(ts, 0) if ts else None
    return z, t


@torch.no_grad()
def late_similarities(q, g, chunk=16):
    """MaxSim: [Q,M,D] x [N,M,D] -> [Q,N]; max over gallery tokens, mean over query tokens."""
    qn, m, d = q.shape
    gn = g.shape[0]
    gflat = g.reshape(gn * m, d)
    outs = []
    for s in range(0, qn, chunk):
        qc = q[s:s + chunk]
        c = qc.shape[0]
        sim = (qc.reshape(c * m, d) @ gflat.T).reshape(c, m, gn, m)
        outs.append(sim.max(dim=-1).values.mean(dim=1))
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


@torch.no_grad()
def evaluate(model, gallery_masks, distractor_masks, device,
             conds=("clean", "rot", "sim", "sim_extra", "sim_occl"), topk=50):
    n = gallery_masks.shape[0]
    labels = torch.cat([torch.arange(n), torch.arange(n)])
    gallery_imgs, cond_imgs = build_queries(gallery_masks, distractor_masks, device)
    gz, gt = extract(model, gallery_imgs)
    result = {"global": {}, "late": {}, f"hybrid_top{topk}": {}}
    for cond in conds:
        if cond not in cond_imgs:
            continue
        qz, qt = extract(model, cond_imgs[cond])
        gsim = qz @ gz.T
        result["global"][cond] = metrics_from_sim(gsim.cpu(), labels)
        if gt is not None and qt is not None:
            lsim = late_similarities(qt, gt)
            result["late"][cond] = metrics_from_sim(lsim.cpu(), labels)
            hsim = mask_to_topk(gsim, lsim, topk)
            result[f"hybrid_top{topk}"][cond] = metrics_from_sim(hsim.cpu(), labels)
    return result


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

    ckpt = torch.load(ROOT / args.ckpt, map_location=device)
    state = ckpt["model"]
    token_dim = 128 if any(k.startswith("token_proj.") for k in state) else None
    moe_experts = int(state["moe.router.2.weight"].shape[0]) if "moe.router.2.weight" in state else 0
    moe_rank = int(state["moe.experts.0.0.weight"].shape[0]) if "moe.experts.0.0.weight" in state else 32
    model = SmallIconCNN(token_dim=token_dim, moe_experts=moe_experts, moe_rank=moe_rank).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"ckpt={args.ckpt} token_dim={token_dim} split={args.split} gallery={len(splits[args.split])}")

    res = evaluate(model, gallery_masks, distractor_masks, device, topk=args.topk)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
