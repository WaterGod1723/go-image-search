"""Training-free MaxSim diagnostic over attention-head top-K candidates."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder, topk_metrics
from screen_attn import SpatialAttentionHead
from train_screen_rerank import encode_gallery, load_query_split
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def maxsim(qt, gt, batch=128):
    """qt [N,T,D], gt [N,K,G,D] -> [N,K] mean-max token similarity."""
    out = []
    for s in range(0, qt.shape[0], batch):
        q = qt[s:s + batch].float()
        g = gt[s:s + batch].float()
        sim = torch.einsum("btd,bkgd->bktg", q, g)
        out.append(sim.max(dim=-1).values.mean(dim=-1))
    return torch.cat(out, 0)


@torch.no_grad()
def run_split(qz, qt, labels, gz, gt, topk, lams):
    global_top = (qz @ gz.T).topk(topk, dim=1).indices
    cand_gz = gz[global_top]
    cand_gt = gt[global_top]
    base = (qz[:, None, :] * cand_gz).sum(dim=-1)
    local = maxsim(qt, cand_gt)
    out = {"candidate_recall": float((global_top == labels[:, None]).any(dim=1).float().mean()),
           "n": int(labels.shape[0]), "lams": {}}
    for lam in lams:
        score = base + lam * local
        order = score.argsort(dim=1, descending=True)
        ranked = global_top.gather(1, order)
        out["lams"][str(lam)] = topk_metrics(ranked, labels, ks=(1, 5))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data_rl_pos")
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--attn-ckpt", default="runs/screen_attn_pos/attn_m0.1_best.pt")
    p.add_argument("--out", default="runs/screen_rerank_pos/maxsim.json")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--q-tokens", type=int, default=16)
    args = p.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    head.eval()
    va = load_query_split(ROOT / args.data_dir / "val.pt", enc, head, device,
                          args.q_tokens)
    te = load_query_split(ROOT / args.data_dir / "test.pt", enc, head, device,
                          args.q_tokens)
    gva = encode_gallery(enc, load_gallery_images("val"), device)
    gte = encode_gallery(enc, load_gallery_images("test"), device)
    lams = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    out = {"topk": args.topk, "q_tokens": args.q_tokens, "lams": lams,
           "val": run_split(va[0], va[1], va[2], gva[0], gva[1], args.topk, lams),
           "test": run_split(te[0], te[1], te[2], gte[0], gte[1], args.topk, lams)}
    for split in ("val", "test"):
        print(split, out[split])
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
