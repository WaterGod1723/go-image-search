"""Same-checkpoint ablation: keep each view's 16 local tokens instead of
averaging them into one view descriptor.

All rules use the best frozen-encoder ViewLocalModel checkpoint and its learned
boxes.  This isolates the matching representation:

  learned          : current SetEncoder + token/view softmax attention
  mean_ctx_fixed   : current view-mean descriptors, fixed MaxSim after SetEncoder
  mean_raw_fixed   : view-mean descriptors before SetEncoder, fixed MaxSim
  dense_max        : all K*T raw query tokens, mean of per-token gallery MaxSim
  dense_chamfer    : symmetric direction - every gallery token matched to its
                     best query token, averaged over gallery tokens
  dense_uniform    : all K*T raw query tokens, uniform average over gallery tokens

The query view tokens and gallery tokens are encoded in the same frozen encoder
local-token space.  No training happens here.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder, topk_metrics
from train_views import build_gallery, load_split
from view_arch import ViewLocalModel, render_views

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def score_split(model, d, gtok, device, tau=0.10, tau_view=0.10,
                chunk=16):
    """Return {rule: scores [Q,N]} plus box stats for a split."""
    g = F.normalize(gtok.to(device), dim=-1)                 # [N,T,D]
    rules = ("learned", "mean_ctx_fixed", "mean_raw_fixed",
             "dense_max", "dense_chamfer", "dense_uniform")
    scores = {r: [] for r in rules}
    boxes_all = []
    n = d["shots"].shape[0]
    for s in range(0, n, chunk):
        x = d["shots"][s:s + chunk].float().div(255).to(device)
        b = x.shape[0]
        boxes = model.proposer(x)
        boxes_all.append(boxes.cpu())
        views = render_views(x, boxes, model.view_size)
        z, tok = model.encoder.encode(views.reshape(b * model.k, 3,
                                                   model.view_size,
                                                   model.view_size))
        z = z.view(b, model.k, -1)
        tok = tok.view(b, model.k, tok.shape[1], tok.shape[2])
        raw = F.normalize(tok.mean(dim=2), dim=-1)            # [B,K,D]
        cls, ctx = model.set_encoder(raw)
        ctx = F.normalize(ctx, dim=-1)

        # Current learned rule, identical to training.
        sim_ctx = torch.einsum("qkd,ntd->qknt", ctx, g)
        a = torch.softmax(sim_ctx / tau, dim=-1)
        m = (a * sim_ctx).sum(dim=-1)
        v = torch.softmax(m / tau_view, dim=1)
        scores["learned"].append((v * m).sum(dim=1).cpu())

        # Current view-mean descriptors with fixed matching.
        sim_raw = torch.einsum("qkd,ntd->qknt", raw, g)
        scores["mean_raw_fixed"].append(
            sim_raw.max(dim=-1).values.mean(dim=1).cpu())
        sim_mean_ctx = torch.einsum("qkd,ntd->qknt", ctx, g)
        scores["mean_ctx_fixed"].append(
            sim_mean_ctx.max(dim=-1).values.mean(dim=1).cpu())

        # Dense tokens per view [B,K,T,D] against gallery [N,T,D].
        qtok = F.normalize(tok, dim=-1)
        sim = torch.einsum("qktd,nud->qktnu", qtok, g)        # [B,K,T,N,Tg]
        # qktnu is too large to materialize everywhere; use batch size 16.
        # Max over gallery tokens for each query token.
        sim_max = sim.amax(dim=-1)                           # [B,K,T,N]
        dense_max = sim_max.mean(dim=(1, 2))                 # [B,N]
        # Uniform attention over gallery tokens for every query token, then
        # average over all query tokens.
        dense_uniform = (
            (torch.softmax(sim / tau, dim=-1) * sim).sum(dim=-1)
            .mean(dim=(1, 2))
        )
        # Gallery-to-query direction: every gallery token finds its best query
        # token, then averages over gallery tokens.
        dense_chamfer = (
            sim.amax(dim=(1, 2))                             # [B,N,Tg]
            .mean(dim=-1)
        )
        scores["dense_max"].append(dense_max.cpu())
        scores["dense_uniform"].append(dense_uniform.cpu())
        scores["dense_chamfer"].append(dense_chamfer.cpu())
    return {r: torch.cat(v, 0) for r, v in scores.items()}, torch.cat(boxes_all, 0)


def metrics(score, d):
    orders = score.argsort(dim=1, descending=True)
    res = {"all": topk_metrics(orders, d["labels"])}
    for name, v in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = d["variants"] == v
        if m.any():
            res[name] = topk_metrics(orders[m], d["labels"][m])
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/view_arch2/learned_maxsim/best.pt")
    parser.add_argument("--out", default="runs/view_arch2/dense_ablation.json")
    parser.add_argument("--chunk", type=int, default=16)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = load_encoder(ROOT / "runs/color_mix_ft_balanced/best.pt", device)
    model = ViewLocalModel(encoder, k=4, use_proposer=True,
                           use_attention=True).to(device)
    ckpt = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    out = {}
    for split in ("val", "test"):
        d = load_split(split)
        _, gtok, _ = build_gallery(split, encoder, device)
        scores, boxes = score_split(model, d, gtok, device, chunk=args.chunk)
        split_res = {}
        for rule, score in scores.items():
            res = metrics(score, d)
            split_res[rule] = res
            print(split, rule, {k: (round(v["top1"], 3), round(v["top5"], 3))
                                for k, v in res.items()}, flush=True)
        out[split] = split_res
        out[split + "_box_stats"] = {
            "mean": boxes.mean(dim=0).tolist(),
            "mean_pair_iou": None,
        }
    Path(ROOT / args.out).write_text(json.dumps(out, indent=2))
    print("saved", ROOT / args.out)


if __name__ == "__main__":
    main()
