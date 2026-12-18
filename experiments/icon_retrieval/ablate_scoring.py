"""Same-checkpoint scoring-rule ablation for the local-view experiment.

V1: learned boxes from ViewLocalModel.
V2: fixed 2x2 boxes of the same side (0.5), no learned positions.
Score rules on the same checkpoint:
  learned : token softmax + view softmax (training-time rule)
  fixed   : max over gallery tokens, mean over query views (fixed MaxSim)
  uniform : mean over gallery tokens and query views
Raw tokens (before SetEncoder) are also evaluated with fixed MaxSim.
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
def forward_tokens(model, shots, fixed_boxes, chunk=128):
    """Return raw view tokens, contextual tokens, boxes."""
    raws, ctxs, boxes_all = [], [], []
    device = next(model.parameters()).device
    for s in range(0, shots.shape[0], chunk):
        x = shots[s:s + chunk].float().div(255).to(device)
        b = x.shape[0]
        if fixed_boxes is None:
            boxes = model.proposer(x)
        else:
            boxes = fixed_boxes.to(device).expand(b, -1, -1)
        views = render_views(x, boxes, model.view_size)
        _, tok = model.encoder.encode(views.reshape(b * model.k, 3,
                                                    model.view_size, model.view_size))
        tok = tok.view(b, model.k, tok.shape[1], tok.shape[2])
        local = F.normalize(tok.mean(dim=2), dim=-1)
        _, ctx = model.set_encoder(local)
        raws.append(local.cpu())
        ctxs.append(ctx.cpu())
        boxes_all.append(boxes.cpu())
    return torch.cat(raws, 0), torch.cat(ctxs, 0), torch.cat(boxes_all, 0)


@torch.no_grad()
def score_rules(q, gtok, mode, tau=0.10, tau_view=0.10, chunk=64):
    device = next(iter([gtok.device]))
    g = gtok.to(device)
    outs = []
    for s in range(0, q.shape[0], chunk):
        qq = F.normalize(q[s:s + chunk].to(device), dim=-1)
        sim = torch.einsum("qkd,ntd->qknt", qq, g)  # [q,K,N,T]
        if mode == "learned":
            a = torch.softmax(sim / tau, dim=-1)
            m = (a * sim).sum(dim=-1)
            b = torch.softmax(m / tau_view, dim=1)
            score = (b * m).sum(dim=1)
        elif mode == "fixed":
            score = sim.max(dim=-1).values.mean(dim=1)
        elif mode == "uniform":
            score = sim.mean(dim=-1).mean(dim=1)
        else:
            raise ValueError(mode)
        outs.append(score.cpu())
    return torch.cat(outs, 0)


def metrics_for(score, d):
    orders = score.argsort(dim=1, descending=True)
    res = {"all": topk_metrics(orders, d["labels"])}
    for name, v in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = d["variants"] == v
        res[name] = topk_metrics(orders[m], d["labels"][m])
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/view_arch2/learned_maxsim/best.pt")
    parser.add_argument("--out", default="runs/view_arch2/rule_ablation.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = load_encoder(ROOT / "runs/color_mix_ft_balanced/best.pt", device)
    model = ViewLocalModel(encoder, k=4, use_proposer=True,
                           use_attention=True).to(device)
    ckpt = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    fixed = torch.tensor(
        [[[0.25, 0.25, 0.5, 0.5], [0.75, 0.25, 0.5, 0.5],
          [0.25, 0.75, 0.5, 0.5], [0.75, 0.75, 0.5, 0.5]]],
        dtype=torch.float32,
    )
    out = {}
    for split in ("val", "test"):
        d = load_split(split)
        gz, gtok, _ = build_gallery(split, encoder, device)
        # gtok is on CPU; move once for scoring
        gtok = gtok.to(device)
        raw, ctx, boxes = forward_tokens(model, d["shots"], None)
        raw_fixed, ctx_fixed, boxes_fixed = forward_tokens(model, d["shots"], fixed)
        split_res = {}
        for vname, q_raw, q_ctx in (("V1_learned_boxes", raw, ctx),
                                    ("V2_fixed_boxes", raw_fixed, ctx_fixed)):
            for mode, q in (("learned", q_ctx), ("fixed_ctx", q_ctx),
                            ("uniform", q_ctx), ("fixed_raw", q_raw)):
                rule = {"learned": "learned", "fixed_ctx": "fixed",
                        "uniform": "uniform", "fixed_raw": "fixed"}[mode]
                score = score_rules(q, gtok, rule)
                split_res[f"{vname}:{mode}"] = metrics_for(score, d)
                print(split, vname, mode,
                      {k: round(v["top1"], 3) for k, v in split_res[f"{vname}:{mode}"].items()},
                      flush=True)
        out[split] = split_res
        out[split + "_box_stats"] = {
            "V1_mean_center": boxes.mean(dim=0).tolist(),
            "V1_mean_size": boxes[..., 2:].mean(dim=0).tolist(),
            "V2_mean_center": boxes_fixed.mean(dim=0).tolist(),
        }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
