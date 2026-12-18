"""Final validation/test and 15-screenshot holdout for manual-feature fusion."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import load_region_front
from eval_full_query import user_metrics
from evaluate_user import target_files, target_gt_name
from front_net import build_query_tensor
from manual_features import compute_manual_features, mean_saturation
from manual_fusion import ManualFusionNet
from part_matching_common import (
    ROOT, load_part_model, metrics_from_orders,
)
from query_pipeline import predict_region_pil
from train_manual_fusion import (
    evaluate, full_orders, load_base, load_manual,
)


@torch.no_grad()
def baseline_orders(cache, base):
    sim = base["qz"] @ base["gz"].T
    go = sim.argsort(dim=1, descending=True)
    top = go[:, :min(50, base["gz"].shape[0])]
    cand = base["gtok"][top]
    tok = torch.einsum("qtd,qkgd->qktg", base["qtok"], cand)
    tok = tok.amax(dim=-1).mean(dim=-1)
    ho = full_orders(go, top, tok.argsort(dim=1, descending=True))
    return go, ho


def baseline_metrics(cache, base):
    go, ho = baseline_orders(cache, base)
    return {
        "global": metrics_from_orders(go, cache["labels"], cache["variants"]),
        "hybrid": metrics_from_orders(ho, cache["labels"], cache["variants"]),
    }


def summarize_user(orders, gts):
    m = user_metrics(orders, gts)
    return {k: v for k, v in m.items() if k != "ranks"} | {"ranks": m["ranks"]}


@torch.no_grad()
def eval_user(ckpt, model, names, device, rerank_mu=0.0):
    from eval_full_query import load_gallery_user

    part = load_part_model(device=device)
    front = load_region_front(ROOT / "runs/region_front/best.pt", device)
    gnames, gallery, gz, gtok = load_gallery_user(part, device)
    name_to_idx = {n: i for i, n in enumerate(gnames)}
    gfeats = compute_manual_features(gallery)
    gdom = (mean_saturation(gallery) > 0.05).float().to(device)
    qpaths, qims = [], []
    for p in target_files():
        im = Image.open(p).convert("RGB")
        im.load()
        qpaths.append(p)
        qims.append(im)
    qfeats = {k: [] for k in names}
    qbase, qtok, qdom = [], [], []
    for im in qims:
        out = predict_region_pil(front, im, device)
        q = build_query_tensor(
            im, out["box"].numpy(), bg=out["bg"].numpy(), use_bg=True,
            invert=bool(out["invert_prob"] > 0.5),
        )
        f = compute_manual_features(q[None])
        for k in names:
            qfeats[k].append(f[k])
        qdom.append(float(out["domain_prob"] > 0.5))
        z, t = part.encode(q[None].to(device))
        qbase.append(z.cpu().squeeze(0))
        qtok.append(t.cpu())
    qfeats = {k: torch.cat(v, 0) for k, v in qfeats.items()}
    qz_base = torch.stack(qbase)
    qtok = torch.cat(qtok, 0)
    qdom = torch.tensor(qdom, dtype=torch.float32, device=device)
    gfeats = {k: v.to(device) for k, v in gfeats.items()}
    qfeats = {k: v.to(device) for k, v in qfeats.items()}
    qz_base = qz_base.to(device)
    zq, _ = model(qfeats, base_z=qz_base, domain=qdom)
    zg, _ = model(gfeats, base_z=gz.to(device), domain=gdom)
    zq, zg = zq.cpu(), zg.cpu()
    base_sim = qz_base.cpu() @ gz.T
    bgo = base_sim.argsort(dim=1, descending=True)
    btop = bgo[:, :min(50, gz.shape[0])]
    btok = torch.einsum("qtd,qkgd->qktg", qtok, gtok[btop])
    btok = btok.amax(-1).mean(-1)
    bho = full_orders(bgo, btop, btok.argsort(dim=1, descending=True))

    sim = zq @ zg.T
    go = sim.argsort(dim=1, descending=True)
    top = go[:, :min(50, gz.shape[0])]
    tok = torch.einsum("qtd,qkgd->qktg", qtok, gtok[top])
    tok = tok.amax(-1).mean(-1)
    score = sim.gather(1, top) + rerank_mu * tok
    ho = full_orders(go, top, score.argsort(dim=1, descending=True))
    gts = [name_to_idx[target_gt_name(p)] for p in qpaths]
    out = {
        "n": len(qpaths),
        "n_gallery": len(gnames),
        "base": {
            "global": summarize_user([o.tolist() for o in bgo], gts),
            "hybrid": summarize_user([o.tolist() for o in bho], gts),
        },
        "manual_fusion": {
            "global": summarize_user([o.tolist() for o in go], gts),
            "hybrid": summarize_user([o.tolist() for o in ho], gts),
        },
        "rows": [
            {"query": p.name, "gt": target_gt_name(p),
             "base_global": int((bgo[i] == gts[i]).nonzero()[0].item()) + 1,
             "fusion_global": int((go[i] == gts[i]).nonzero()[0].item()) + 1}
            for i, p in enumerate(qpaths)
        ],
    }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/manual_fusion/manual_all/best.pt")
    parser.add_argument("--out", default="runs/manual_fusion_eval/results.json")
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--skip-user", action="store_true")
    parser.add_argument("--rerank-mu", type=float, default=None)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    st = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    rerank_mu = (args.rerank_mu if args.rerank_mu is not None
                 else float(st.get("args", {}).get("rerank_mu", 0.0)))
    model = ManualFusionNet(st["feature_dims"],
                            use_base=st["args"]["use_base"]).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    names = st["feature_names"]
    out = {"ckpt": args.ckpt, "epoch": st["epoch"],
           "use_base": model.use_base, "rerank_mu": rerank_mu,
           "feature_names": names,
           "val": None, "test": None, "user": None}
    if not args.skip_val:
        va = load_manual("val")
        va_base = load_base("val")
        out["val"] = {"manual_fusion": evaluate(model, va, va_base, names, device,
                                                rerank_mu=rerank_mu),
                      "base": baseline_metrics(va, va_base)}
        for group, res in out["val"].items():
            m = res["hybrid" if "hybrid" in res else "global"]["all"]
            print(f"val {group} {m['top1']:.3f}/{m['top5']:.3f}", flush=True)
    if not args.skip_test:
        te = load_manual("test")
        te_base = load_base("test")
        out["test"] = {"manual_fusion": evaluate(model, te, te_base, names, device,
                                                 rerank_mu=rerank_mu),
                       "base": baseline_metrics(te, te_base)}
        for group, res in out["test"].items():
            m = res["hybrid" if "hybrid" in res else "global"]["all"]
            print(f"test {group} {m['top1']:.3f}/{m['top5']:.3f}", flush=True)
    if not args.skip_user:
        out["user"] = eval_user(st, model, names, device, rerank_mu=rerank_mu)
        for group, res in out["user"].items():
            if group in ("n", "n_gallery", "rows"):
                continue
            for kind in ("global", "hybrid"):
                m = res[kind]
                print(f"user {group} {kind} {m['top1']}/15 top5 {m['top5']} "
                      f"mrr {m['mrr']:.3f}", flush=True)
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
