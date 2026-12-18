"""Evaluate the learned HOG fusion branch on 128px val and user holdout."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import (
    encode_images, load_adapter, load_encoder, load_region_front,
)
from eval_full_query import (
    load_gallery_user, orders_global_hybrid, rank_list, split_metrics,
    user_metrics,
)
from evaluate_user import target_files, target_gt_name
from front_net import build_query_tensor
from hog_branch import HogFusionBranch
from query_adapter import make_cond
from query_pipeline import predict_region_pil
from shape_features import hog_descriptor

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def branch_orders(model, z_base, hog, local, gz, gtok, device, mu=1.0, topk=50):
    zs = []
    for s in range(0, z_base.shape[0], 512):
        zs.append(model(z_base[s:s + 512].to(device),
                        hog[s:s + 512].to(device)).cpu())
    z = torch.cat(zs, 0)
    sim = z @ gz.T
    k = min(topk, gz.shape[0])
    top = sim.argsort(dim=1, descending=True)[:, :k]
    if gtok is None or local is None:
        return top, top, top
    cand = gtok[top]
    tok = torch.einsum("qmd,qkgd->qkmg", local, cand)
    tok = tok.max(dim=-1).values.mean(dim=-1)
    h_token = top.gather(1, tok.argsort(dim=1, descending=True))
    score = sim.gather(1, top) + mu * tok
    h_mu = top.gather(1, score.argsort(dim=1, descending=True))
    return top, h_token, h_mu


def eval_hr_val(args, model, device):
    va = torch.load(ROOT / args.cache_dir / "cache_val.pt", map_location="cpu")
    labels = va["labels"]
    n_mono = int(va["n_mono"])
    base_go, base_ho = orders_global_hybrid(
        va["z_base"], va["local"], va["gallery_z"], va["gallery_tok"])
    go, h_token, h_mu = branch_orders(
        model, va["z_base"], va["hog"], va["local"],
        va["gallery_z"], va["gallery_tok"], device, mu=args.mu)
    res = {
        "base": {
            "global": split_metrics(base_go, labels, n_mono),
            "hybrid": split_metrics(base_ho, labels, n_mono),
        },
        "branch": {
            "global": split_metrics(go, labels, n_mono),
            "hybrid_token": split_metrics(h_token, labels, n_mono),
            "hybrid_mu": split_metrics(h_mu, labels, n_mono),
        },
    }
    print(f"HR val base global {res['base']['global']['top1']:.3f}/"
          f"{res['base']['global']['top5']:.3f} hybrid "
          f"{res['base']['hybrid']['top1']:.3f}/{res['base']['hybrid']['top5']:.3f} | "
          f"branch global {res['branch']['global']['top1']:.3f}/"
          f"{res['branch']['global']['top5']:.3f} tok "
          f"{res['branch']['hybrid_token']['top1']:.3f}/"
          f"{res['branch']['hybrid_token']['top5']:.3f} mu{args.mu:g} "
          f"{res['branch']['hybrid_mu']['top1']:.3f}/"
          f"{res['branch']['hybrid_mu']['top5']:.3f}",
          flush=True)
    return res


@torch.no_grad()
def eval_user(args, model, encoder, device):
    adapter = load_adapter(ROOT / args.m3_ckpt, device)
    front = load_region_front(ROOT / args.front_ckpt, device)
    names, gallery, gz, gtok = load_gallery_user(encoder, device)
    name_to_idx = {n: i for i, n in enumerate(names)}
    hog_g = hog_descriptor(gallery.to(device)).cpu()
    orders = {k: {"global": [], "hybrid_token": [], "hybrid_mu": []}
              for k in ("M3", "HOG_branch")}
    gts, rows = [], []
    for p in target_files():
        im = Image.open(p)
        im.load()
        gt = target_gt_name(p)
        if gt not in name_to_idx:
            continue
        gt_idx = name_to_idx[gt]
        gts.append(gt_idx)
        row = {"query": p.name, "gt": gt}
        out = predict_region_pil(front, im, device)
        box = out["box"]
        q = build_query_tensor(
            im, box.numpy(), bg=out["bg"].numpy(), use_bg=True,
            invert=bool(out["invert_prob"] > 0.5),
        )
        cond = make_cond(
            box[None].to(device), out["bg"][None].to(device),
            out["domain_prob"][None].to(device),
            out["invert_prob"][None].to(device),
            out["presence_prob"][None].to(device),
        )
        q = adapter(q[None].to(device), cond)[0]
        qz, qtok = encode_images(encoder, q[None], device)
        hog_q = build_query_tensor(
            im, box.numpy(), bg=out["bg"].numpy(), use_bg=True,
            invert=bool(out["invert_prob"] > 0.5),
            canvas=128, icon_size=88,
        )
        hog_q = hog_descriptor(hog_q[None].to(device)).cpu()

        go, ho = orders_global_hybrid(qz, qtok, gz, gtok)
        for tag, g_order, h_order in (("M3", go, ho),):
            orders[tag]["global"].append(g_order[0].tolist())
            orders[tag]["hybrid_token"].append(h_order[0].tolist())
            orders[tag]["hybrid_mu"].append(h_order[0].tolist())
            row[tag + "_global"] = rank_list(g_order[0], gt_idx)
            row[tag] = rank_list(h_order[0], gt_idx)

        zf = model(qz.to(device), hog_q.to(device)).cpu()
        sim = zf @ gz.T
        top = sim.argsort(dim=1, descending=True)[:, :50]
        cand = gtok[top]
        tok = torch.einsum("qmd,qkgd->qkmg", qtok, cand)
        tok = tok.max(dim=-1).values.mean(-1)
        h_token = top.gather(1, tok.argsort(dim=1, descending=True))
        score = sim.gather(1, top) + args.mu * tok
        h_mu = top.gather(1, score.argsort(dim=1, descending=True))
        orders["HOG_branch"]["global"].append(top[0].tolist())
        orders["HOG_branch"]["hybrid_token"].append(h_token[0].tolist())
        orders["HOG_branch"]["hybrid_mu"].append(h_mu[0].tolist())
        row["HOG_branch_global"] = rank_list(top[0], gt_idx)
        row["HOG_branch_token"] = rank_list(h_token[0], gt_idx)
        row["HOG_branch_mu"] = rank_list(h_mu[0], gt_idx)
        rows.append(row)

    res = {}
    for name, ords in orders.items():
        res[name] = {}
        for key in ("global", "hybrid_token", "hybrid_mu"):
            res[name][key] = user_metrics(ords[key], gts)
    return {"n_queries": len(gts), "n_gallery": len(gz),
            "methods": res, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="runs/hog_branch")
    parser.add_argument("--ckpt", default="runs/hog_branch/best.pt")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--m3-ckpt", default="runs/m3_adapter_50/best.pt")
    parser.add_argument("--mu", type=float, default=1.0)
    parser.add_argument("--skip-user", action="store_true")
    parser.add_argument("--out", default="runs/hog_branch_eval/results.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(ROOT / args.ckpt, map_location="cpu")
    model = HogFusionBranch(emb_dim=128, hog_dim=576).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    out = {"val_hr": eval_hr_val(args, model, device),
           "epoch": ckpt.get("epoch")}
    if not args.skip_user:
        encoder = load_encoder(ROOT / args.encoder_ckpt, device)
        out["user"] = eval_user(args, model, encoder, device)
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({
        "val_hr": {
            group: {kind: {kk: round(v[kk], 3)
                           for kk in ("top1", "top5", "top10", "mrr")}
                    for kind, v in kinds.items()}
            for group, kinds in out["val_hr"].items()
        },
        "user": {k: {kk: {k3: (round(vv, 3) if isinstance(vv, float) else vv)
                          for k3, vv in v[kk].items()
                          if k3 in ("top1", "top5", "top10", "mrr")}
                      for kk in ("global", "hybrid_token", "hybrid_mu")}
                 for k, v in out.get("user", {}).get("methods", {}).items()}
    }, ensure_ascii=False, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
