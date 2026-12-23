"""Build/query a distilled student index (pure Python inference).

Usage:
  python distill/query_student.py index -lib distill/work/test/lib -ckpt distill/work/student_distill.pt -out distill/work/test/student.idx
  python distill/query_student.py query -idx distill/work/test/student.idx -q query.png -top 5
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from canon import canonicalize_rgba, canonicalize_query_rgb, load_rgba_png, load_rgb_png
from student_model import StudentEncoder


def load_student(ckpt_path: str, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = StudentEncoder(emb_dim=a.get("emb_dim", 128), width=a.get("width", 32),
                           rot_group=a.get("rot_group", 8),
                           use_group=a.get("rot_group", 8) > 1)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model


@torch.no_grad()
def embed_batch(model, xs, device, batch=128):
    outs = []
    for i in range(0, len(xs), batch):
        x = torch.from_numpy(np.stack(xs[i:i + batch])).float().to(device)
        outs.append(model(x).float().cpu())
    return torch.cat(outs, 0)


def cmd_index(args):
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_student(args.ckpt, dev)
    files = []
    if args.lib:
        for root, _, names in os.walk(args.lib):
            for n in sorted(names):
                if n.lower().endswith((".png", ".webp", ".jpg", ".jpeg", ".bmp")):
                    files.append(os.path.join(root, n))
    else:
        files = [l.strip() for l in open(args.list) if l.strip()]
    t0 = time.time()
    xs = [canonicalize_rgba(load_rgba_png(f)) for f in files]
    emb = embed_batch(model, xs, dev)
    torch.save({"files": files, "emb": emb}, args.out)
    print(f"indexed {len(files)} icons in {time.time()-t0:.1f}s -> {args.out}")


def cmd_query(args):
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_student(args.ckpt, dev) if args.ckpt else None
    idx = torch.load(args.idx, map_location="cpu", weights_only=False)
    if model is None:
        # infer checkpoint meta stored alongside? require --ckpt
        raise SystemExit("--ckpt is required")
    q = np.stack([canonicalize_query_rgb(load_rgb_png(args.q))])
    with torch.no_grad():
        qe = model(torch.from_numpy(q).float().to(dev)).float().cpu()
    sim = (qe @ idx["emb"].t())[0]
    top = torch.topk(sim, min(args.top, sim.numel()))
    for rank, (i, s) in enumerate(zip(top.indices.tolist(), top.values.tolist()), 1):
        print(f"#{rank} score={s:.4f} {idx['files'][i]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index")
    pi.add_argument("-lib", default="")
    pi.add_argument("-list", default="")
    pi.add_argument("-ckpt", default="distill/work/student_distill.pt")
    pi.add_argument("-out", default="distill/work/student.idx")
    pi.set_defaults(func=cmd_index)
    pq = sub.add_parser("query")
    pq.add_argument("-idx", required=True)
    pq.add_argument("-q", required=True)
    pq.add_argument("-ckpt", default="distill/work/student_distill.pt")
    pq.add_argument("-top", type=int, default=5)
    pq.set_defaults(func=cmd_query)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
