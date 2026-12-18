"""Analyze top-1 errors when the true icon is in the top-10 candidates."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from screen_attn import SpatialAttentionHead
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_queries(enc, head, shots, device, batch=128):
    zs, ats = [], []
    for s in range(0, shots.shape[0], batch):
        x = shots[s:s + batch].float().div(255.0).to(device)
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        z, a = head(f)
        zs.append(z.float().cpu())
        ats.append(a.float().cpu())
    return torch.cat(zs, 0), torch.cat(ats, 0)


@torch.no_grad()
def encode_gallery(enc, images, device, batch=128):
    zs = []
    for s in range(0, images.shape[0], batch):
        z = F.normalize(enc(images[s:s + batch].to(device)), dim=-1)
        zs.append(z.float().cpu())
    return torch.cat(zs, 0)


def norm_flat(x):
    x = x.flatten(1).float()
    return F.normalize(x, dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-ckpt",
                   default="runs/screen_attn_finetune_pos_all_bn8/encoder_best.pt")
    p.add_argument("--attn-ckpt",
                   default="runs/screen_attn_finetune_pos_all_bn8/head_best.pt")
    p.add_argument("--out", default="runs/top10_analysis/analysis.json")
    p.add_argument("--topn", type=int, default=20)
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    enc.eval()
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    head.eval()

    d = torch.load(ROOT / "data_rl_pos/test.pt", map_location="cpu",
                   weights_only=False)
    qz, attn = encode_queries(enc, head, d["shots"], device)
    labels = d["labels"].long()
    domains = d["domains"].long()
    masks = d["masks"].float().div(255.0)
    areas = masks.mean(dim=(1, 2, 3))
    gal = load_gallery_images("test")
    gz = encode_gallery(enc, gal, device)
    m = json.loads((ROOT / "data/splits.json").read_text())
    c = json.loads((ROOT / "data_color/splits.json").read_text())
    gal_names = m["test"] + c["test"]
    assert len(gal_names) == gz.shape[0]

    sims = qz @ gz.T
    top10 = sims.topk(10, dim=1).indices
    hit = top10 == labels[:, None]
    has = hit.any(dim=1)
    rank = torch.where(has, hit.float().argmax(dim=1) + 1,
                       torch.full_like(labels, 11))
    err = rank != 1
    true = labels[err]
    wrong = top10[err, 0]
    err_idx = err.nonzero(as_tuple=False).flatten()

    # Clean-icon embedding nearest-neighbor ranks, to see whether the wrong
    # candidate is itself one of the true icon's nearest clean neighbors.
    gsim = gz @ gz.T
    gsim.fill_diagonal_(-1e9)
    nn_emb_rank = (gsim[true] > gsim[true, wrong][:, None]).sum(dim=1).clamp_min(0) + 1
    nn_emb_idx = gsim.argmax(dim=1)
    wrong_is_nn = (nn_emb_idx[true] == wrong)

    # Pixel-shape nearest-neighbor ranks on a 16x16 grayscale version of the
    # clean icon, as a model-independent visual-similarity check.
    gray = gal.mean(dim=1, keepdim=True)
    gray = F.interpolate(gray, size=(16, 16), mode="area")
    px = norm_flat(gray)
    psim = px @ px.T
    psim.fill_diagonal_(-1e9)
    nn_px_rank = (psim[true] > psim[true, wrong][:, None]).sum(dim=1).clamp_min(0) + 1
    px_wrong = psim[true, wrong]
    px_nn = psim.max(dim=1).values[true]

    # Rank histogram and simple slice metrics.
    hist = {str(k): int((rank == k).sum()) for k in range(1, 11)}
    hist[">10"] = int((rank > 10).sum())
    out = {
        "n": int(len(labels)),
        "top1": float((rank == 1).float().mean()),
        "top5": float((rank <= 5).float().mean()),
        "top10": float((rank <= 10).float().mean()),
        "rank_hist": hist,
        "domain": {},
        "area_quartile": {},
        "error_pairs": {},
        "examples": [],
    }
    for dom in (0, 1):
        sel = domains == dom
        out["domain"][str(dom)] = {
            "n": int(sel.sum()),
            "top1": float((rank[sel] == 1).float().mean()),
            "top5": float((rank[sel] <= 5).float().mean()),
            "top10": float((rank[sel] <= 10).float().mean()),
        }
    qs = torch.quantile(areas, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    for i in range(4):
        lo, hi = qs[i], qs[i + 1]
        sel = (areas >= lo) & ((areas <= hi) if i == 3 else (areas < hi))
        out["area_quartile"][str(i)] = {
            "n": int(sel.sum()), "lo": float(lo), "hi": float(hi),
            "top1": float((rank[sel] == 1).float().mean()),
            "top5": float((rank[sel] <= 5).float().mean()),
            "top10": float((rank[sel] <= 10).float().mean()),
        }

    pairs = Counter((gal_names[int(a)], gal_names[int(b)])
                    for a, b in zip(true.tolist(), wrong.tolist()))
    out["error_pairs"]["top_counts"] = [
        {"true": a, "wrong_top1": b, "count": n}
        for (a, b), n in pairs.most_common(args.topn)
    ]
    out["error_pairs"]["n_pairs"] = len(pairs)
    out["error_pairs"]["repeat_pair_cases"] = int(sum(n for n in pairs.values() if n > 1))
    out["error_pairs"]["wrong_is_clean_nn"] = float(wrong_is_nn.float().mean())
    out["error_pairs"]["emb_nn_rank_le5"] = float((nn_emb_rank <= 5).float().mean())
    out["error_pairs"]["emb_nn_rank_le10"] = float((nn_emb_rank <= 10).float().mean())
    out["error_pairs"]["emb_sim_true_wrong_mean"] = float(gsim[true, wrong].mean())
    out["error_pairs"]["emb_sim_true_nn_mean"] = float(gsim.max(dim=1).values[true].mean())
    out["error_pairs"]["px_nn_rank_le5"] = float((nn_px_rank <= 5).float().mean())
    out["error_pairs"]["px_nn_rank_le10"] = float((nn_px_rank <= 10).float().mean())
    out["error_pairs"]["px_sim_true_wrong_mean"] = float(px_wrong.mean())
    out["error_pairs"]["px_sim_true_nn_mean"] = float(px_nn.mean())

    # Restrict to errors where the true icon is inside the top-10 candidate
    # set; this is the "rank 2..10" hard-ranking subset.
    sel10 = rank <= 10
    e10 = (rank > 1) & sel10
    true10 = labels[e10]
    wrong10 = top10[e10, 0]
    gsim10 = gz @ gz.T
    gsim10.fill_diagonal_(-1e9)
    emb_rank10 = (gsim10[true10] > gsim10[true10, wrong10][:, None]).sum(dim=1) + 1
    nn10 = gsim10.argmax(dim=1)
    px10_sim = psim[true10, wrong10]
    px10_rank = (psim[true10] > psim[true10, wrong10][:, None]).sum(dim=1) + 1
    out["top10_errors"] = {
        "n": int(e10.sum()),
        "rank_hist": {str(k): int((rank[e10] == k).sum()) for k in range(2, 11)},
        "wrong_is_clean_nn": float((nn10[true10] == wrong10).float().mean()),
        "emb_nn_rank_le5": float((emb_rank10 <= 5).float().mean()),
        "emb_nn_rank_le10": float((emb_rank10 <= 10).float().mean()),
        "emb_sim_true_wrong_mean": float(gsim10[true10, wrong10].mean()),
        "px_nn_rank_le5": float((px10_rank <= 5).float().mean()),
        "px_nn_rank_le10": float((px10_rank <= 10).float().mean()),
        "px_sim_true_wrong_mean": float(px10_sim.mean()),
    }
    # Attention quality by domain and by rank group.
    mc = F.adaptive_avg_pool2d(masks, (16, 16)).flatten(1)
    support = (mc > 0.05).float()
    att_in = (attn * support).sum(dim=1)
    out["attention"] = {
        "all": float(att_in.mean()),
        "correct": float(att_in[rank == 1].mean()),
        "rank_2_10_error": float(att_in[e10].mean()),
        "outside_top10": float(att_in[rank > 10].mean()),
        "mono": float(att_in[domains == 0].mean()),
        "color": float(att_in[domains == 1].mean()),
    }
    # Which gallery domain do errors fall into?
    gal_dom = torch.tensor([0] * len(m["test"]) + [1] * len(c["test"]))
    out["wrong_domain"] = {}
    for dom in (0, 1):
        sel = e10 & (domains == dom)
        wd = gal_dom[top10[sel, 0]]
        out["wrong_domain"][str(dom)] = {
            "n": int(sel.sum()),
            "wrong_mono": int((wd == 0).sum()),
            "wrong_color": int((wd == 1).sum()),
        }

    # Error examples with names, domain, size, and their top-10 competitors.
    err_idx = e10.nonzero(as_tuple=False).flatten()
    for j in err_idx[:args.topn].tolist():
        row = {
            "query_idx": j,
            "query": d["names"][j],
            "true": gal_names[int(labels[j])],
            "wrong_top1": gal_names[int(top10[j, 0])],
            "domain": int(domains[j]),
            "area": float(areas[j]),
            "rank": int(rank[j]),
            "true_emb_nn_rank": int(nn_emb_rank[
                int((err_idx == j).nonzero()[0].item())]),
            "top5": [gal_names[int(x)] for x in top10[j, :5].tolist()],
        }
        out["examples"].append(row)

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "examples"},
                     ensure_ascii=False, indent=2))
    print("--- examples ---")
    for r in out["examples"]:
        print(r)
    print("saved", path)


if __name__ == "__main__":
    main()
