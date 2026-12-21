"""Evaluate score averaging across reranker checkpoints and spatial TTA."""
import argparse, json
from pathlib import Path
import torch

from screen_rerank_heatmap import DenseHeatmapPairScorer
from screen_rerank_heatmap_v2 import DenseHeatmapPairScorerV2
from train_screen_rerank_heatmap import candidate_batch, metrics_from_order

ROOT = Path(__file__).resolve().parent


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    if "pool" in a or "product" in a:
        m = DenseHeatmapPairScorerV2(hidden=a.get("hidden", 32),
                                     dropout=a.get("dropout", 0.1),
                                     product=a.get("product", False),
                                     pool=a.get("pool", "mean"),
                                     soft_weight=a.get("soft_weight", False))
    else:
        m = DenseHeatmapPairScorer(hidden=a.get("hidden", 32),
                                   dropout=a.get("dropout", 0.1))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


def shift_map(x, dy, dx):
    if dy == 0 and dx == 0:
        return x
    y = torch.roll(x, shifts=(dy, dx), dims=(-2, -1))
    if dy == 1:
        y[..., 0, :] = 0
    elif dy == -1:
        y[..., -1, :] = 0
    if dx == 1:
        y[..., :, 0] = 0
    elif dx == -1:
        y[..., :, -1] = 0
    return y


@torch.no_grad()
def scores_for(model, cache, idx, device, shifts=((0, 0),)):
    top, gs, lab, _ = candidate_batch(cache, idx, train=False)
    q = cache["qmap"][idx].float().to(device)
    a = cache["amap"][idx].float().to(device)
    g = cache["gmap"][top].float().to(device)
    gs = gs.to(device)
    out = 0.0
    for dy, dx in shifts:
        out = out + model(shift_map(q, dy, dx), g, shift_map(a, dy, dx), gs)
    return out / len(shifts), top, lab


@torch.no_grad()
def evaluate_models(models, cache, device, shifts, batch=128):
    n = cache["labels"].shape[0]
    orders, tops, labs = [], [], []
    for s in range(0, n, batch):
        idx = torch.arange(s, min(n, s + batch))
        sc = 0
        top = lab = None
        for m in models:
            si, top, lab = scores_for(m, cache, idx, device, shifts)
            sc = sc + si
        order = sc.argsort(dim=1, descending=True).cpu()
        orders.append(top.gather(1, order)); tops.append(top); labs.append(lab)
    order = torch.cat(orders); top = torch.cat(tops); lab = torch.cat(labs)
    hit_g = top == lab[:, None]; hit_r = order == lab[:, None]
    present = hit_g.any(dim=1); wrong = ~hit_g[:, 0]; eligible = wrong & present
    recovered = eligible & hit_r[:, 0]
    rank_g = hit_g.float().argmax(dim=1) + 1
    by_rank = {}
    for lo, hi in ((2, 5), (6, 10), (11, 20)):
        mm = present & (rank_g >= lo) & (rank_g <= hi)
        by_rank[f"{lo}-{hi}"] = {"n": int(mm.sum()),
                                  "recovered": int((mm & hit_r[:, 0]).sum()),
                                  "recovery_rate": float((mm & hit_r[:, 0]).sum() / max(1, mm.sum()))}
    return {"global": metrics_from_order(top, lab),
            "rerank": metrics_from_order(order, lab),
            "recovery": {"eligible": int(eligible.sum()),
                         "recovered": int(recovered.sum()),
                         "recovery_rate": float(recovered.sum() / max(1, eligible.sum())),
                         "by_global_rank": by_rank}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+",
                   default=["runs/screen_rerank_heatmap/best.pt",
                            "runs/screen_rerank_heatmap_v2_e1/best.pt"])
    p.add_argument("--cache-dir", default="runs/screen_rerank_heatmap/cache")
    p.add_argument("--out", default="runs/screen_rerank_heatmap_v2_e1/ensemble_tta.json")
    p.add_argument("--tta", action="store_true")
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models = [load_model(ROOT / c, device)[0] for c in args.ckpts]
    shifts = ((0, 0),) if not args.tta else ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
    out = {"ckpts": args.ckpts, "tta": args.tta, "shifts": shifts, "splits": {}}
    for split in ("val", "test"):
        c = torch.load(ROOT / args.cache_dir / f"{split}.pt", map_location="cpu", weights_only=False)
        m = evaluate_models(models, c, device, shifts)
        out["splits"][split] = m
        print(split, m["rerank"], flush=True)
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
