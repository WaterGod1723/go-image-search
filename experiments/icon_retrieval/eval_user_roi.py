"""Final-only real holdout evaluation for the part-aware ROI architecture.

The 15 user screenshots are evaluated with the existing RegionFront ROI crop
and the already fixed part-aware encoder.  Nothing is trained or selected on
these images.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import load_region_front, topk_metrics
from evaluate_user import gallery_files, target_files, target_gt_name
from front_net import build_query_tensor
from part_aware import PartAwareIconNet
from query_pipeline import predict_region_pil
from web_app import preprocess_file

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode(model, images, device, chunk=128):
    zs, ts = [], []
    for s in range(0, images.shape[0], chunk):
        z, t = model.encode(images[s:s + chunk].to(device))
        zs.append(z.cpu())
        ts.append(t.cpu())
    return torch.cat(zs), torch.cat(ts)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/part_aware/unfrozen/best.pt")
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--out", default="runs/part_aware/user15.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PartAwareIconNet(token_dim=128).to(device)
    st = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    model.eval()
    front = load_region_front(ROOT / args.front_ckpt, device)

    gfiles, gtens = [], []
    for p in gallery_files():
        try:
            gtens.append(preprocess_file(p))
            gfiles.append(p)
        except Exception:
            gtens.pop()
    gallery = torch.stack(gtens, 0)
    gz, gtok = encode(model, gallery, device)
    names = [p.name for p in gfiles]

    qshots, qpaths = [], []
    for p in target_files():
        im = Image.open(p)
        im.load()
        out = predict_region_pil(front, im, device)
        q = build_query_tensor(
            im, out["box"].numpy(), bg=out["bg"].numpy(), use_bg=True,
            invert=bool(out["invert_prob"] > 0.5),
        )
        qshots.append(q)
        qpaths.append(p)
    q = torch.stack(qshots, 0)
    qz, qtok = encode(model, q, device)
    global_orders = (qz @ gz.T).argsort(dim=1, descending=True)
    rows = []
    for i, p in enumerate(qpaths):
        gt = target_gt_name(p)
        gi = names.index(gt) if gt in names else None
        top = global_orders[i, :50]
        cand = gtok[top]
        sim = torch.einsum("td,kgd->ktg", qtok[i], cand)
        tok_score = sim.amax(dim=-1).mean(dim=1)
        hyb = top[tok_score.argsort(descending=True)]
        rank_g = int((global_orders[i] == gi).nonzero()[0].item()) + 1 if gi is not None else None
        rank_h = int((hyb == gi).nonzero()[0].item()) + 1 if gi is not None and (hyb == gi).any() else None
        rows.append({"query": p.name, "gt": gt, "global_rank": rank_g,
                     "hybrid_rank": rank_h})
    out = {"ckpt": args.ckpt, "n": len(rows), "rows": rows}
    for key in ("global_rank", "hybrid_rank"):
        ranks = [r[key] for r in rows]
        out[key] = {
            "top1": sum(r == 1 for r in ranks),
            "top5": sum(r is not None and r <= 5 for r in ranks),
            "top10": sum(r is not None and r <= 10 for r in ranks),
            "mrr": sum((1.0 / r) if r else 0.0 for r in ranks) / len(ranks),
        }
    Path(ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: out[k] for k in ("ckpt", "n", "global_rank", "hybrid_rank")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
