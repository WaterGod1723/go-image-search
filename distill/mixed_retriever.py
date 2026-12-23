"""Unified mixed-domain retriever (single embedding space).

Encoder: frozen DINOv3-S/16 global feature + MixedHead (trained on icons + real
photos, distill/train_mixed_head.py) -> 256-d L2 embedding for both domains.

Input preprocessing per domain:
  icon  : canon.py canonical 224 sprite (RGBA transparent -> canonicalize_rgba;
          flat-background screenshot -> canonicalize_query_rgb), composited on white
  photo : raw RGB resized 224 + ImageNet normalize

Usage:
  python distill/mixed_retriever.py index --lib <dir> --out idx.pt [--domain auto]
  python distill/mixed_retriever.py query --idx idx.pt -q <image> --top 5 [--domain auto]
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from canon import canonicalize_rgba, canonicalize_query_rgb, load_rgba_png, load_rgb_png
from general_encoder import GeneralPhotoEncoder
from train_mixed_head import MixedHead
from hybrid_retriever import detect_domain, _list_images, IMG_EXTS

SIZE = 224


def _canon4_to_rgb224(x: np.ndarray) -> np.ndarray:
    rgb = np.transpose(x[:3], (1, 2, 0))
    a = x[3:4].transpose(1, 2, 0)
    return (np.clip(rgb + (1.0 - a), 0.0, 1.0) * 255.0).astype(np.uint8)


class MixedModel:
    def __init__(self, head_ckpt=None, device=None, photo_size: int = 224):
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        ckpt_path = Path(head_ckpt) if head_ckpt else ROOT / "distill/mixed_feats/mixed_head.pt"
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        a = ck.get("args", {})
        self.head_ckpt = str(ckpt_path)
        self.enc = GeneralPhotoEncoder(self.device, img_size=photo_size)
        self.head = MixedHead(in_dim=384, hidden=a.get("hidden", 512),
                              out_dim=a.get("out_dim", 256),
                              dropout=a.get("dropout", 0.1),
                              domain_token=a.get("domain_token", False)).to(self.device).eval()
        self.head.load_state_dict(ck["model"])
        self.domain_token = a.get("domain_token", False)

    def _icon_input(self, path) -> np.ndarray:
        im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if im is not None and im.ndim == 3 and im.shape[2] == 4 and (im[..., 3] < 250).mean() > 0.02:
            rgba = im[..., [2, 1, 0, 3]]
            c = canonicalize_rgba(rgba, size=SIZE)
        else:
            c = canonicalize_query_rgb(load_rgb_png(str(path)), size=SIZE)
        return _canon4_to_rgb224(c)

    def _preprocess(self, path, domain: str) -> torch.Tensor:
        if domain == "icon":
            im = self._icon_input(path)
        else:
            im = load_rgb_png(str(path))
            if im.shape[0] != SIZE or im.shape[1] != SIZE:
                im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA if min(im.shape[:2]) > SIZE else cv2.INTER_LINEAR)
        x = torch.from_numpy(np.ascontiguousarray(im)).float().div_(255.0).permute(2, 0, 1)
        return (x - self.enc.mean[0].cpu()) / self.enc.std[0].cpu()

    @torch.no_grad()
    def embed_paths(self, paths, domains=None, batch: int = 32):
        if domains is None:
            domains = ["photo"] * len(paths)
        embs = []
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            dchunk = domains[i:i + batch]
            xb = torch.stack([self._preprocess(p, d) for p, d in zip(chunk, dchunk)]).to(self.device)
            z = F.normalize(self.enc.model(xb).float(), dim=-1)
            # mixed head was trained with shared head; domain id only matters if domain_token
            # handle homogeneous batches here; if mixed within batch run per item domain id
            if len(set(dchunk)) == 1:
                z2 = self.head(z, 0 if dchunk[0] == "icon" else 1)
            else:
                outs = []
                for j, d in enumerate(dchunk):
                    outs.append(self.head(z[j:j + 1], 0 if d == "icon" else 1))
                z2 = torch.cat(outs, 0)
            embs.append(F.normalize(z2.float(), dim=-1).cpu())
        return torch.cat(embs, 0)


class MixedIndex:
    def __init__(self, data):
        self.data = data

    @staticmethod
    def build(lib_dir, domain="auto", head_ckpt=None, photo_size=224, device=None, batch=32):
        files = _list_images(lib_dir)
        doms = [detect_domain(f) if domain == "auto" else domain for f in files]
        model = MixedModel(head_ckpt, device, photo_size=photo_size)
        embs = model.embed_paths(files, doms, batch=batch) if files else torch.zeros((0, 1))
        return MixedIndex({"files": files, "domains": doms, "emb": embs.float(),
                           "head_ckpt": model.head_ckpt, "photo_size": photo_size,
                           "domain_mode": domain})

    def save(self, path):
        torch.save(self.data, path)

    @staticmethod
    def load(path):
        return MixedIndex(torch.load(path, map_location="cpu", weights_only=False))

    def query(self, query_path, top_k=5, domain="auto", device=None):
        qdom = detect_domain(query_path) if domain == "auto" else domain
        model = MixedModel(self.data.get("head_ckpt"), device,
                           photo_size=int(self.data.get("photo_size", 224)))
        qe = model.embed_paths([query_path], [qdom], batch=1)
        sim = (qe @ self.data["emb"].t())[0]
        k = min(int(top_k), sim.numel())
        vals, idx = torch.topk(sim, k)
        return qdom, [(self.data["files"][i], float(v)) for i, v in zip(idx.tolist(), vals.tolist())]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index")
    pi.add_argument("--lib", required=True)
    pi.add_argument("--out", required=True)
    pi.add_argument("--domain", default="auto", choices=["auto", "icon", "photo"])
    pi.add_argument("--head-ckpt", default=None)
    pi.add_argument("--photo-size", type=int, default=224)
    pq = sub.add_parser("query")
    pq.add_argument("--idx", required=True)
    pq.add_argument("-q", "--query", required=True)
    pq.add_argument("--top", type=int, default=5)
    pq.add_argument("--domain", default="auto", choices=["auto", "icon", "photo"])
    args = ap.parse_args()
    if args.cmd == "index":
        idx = MixedIndex.build(args.lib, domain=args.domain, head_ckpt=args.head_ckpt,
                               photo_size=args.photo_size)
        idx.save(args.out)
        n_icon = sum(1 for d in idx.data["domains"] if d == "icon")
        print(f"indexed {len(idx.data['files'])} images (icon={n_icon}, photo={len(idx.data['files'])-n_icon}) -> {args.out}")
    else:
        idx = MixedIndex.load(args.idx)
        dom, hits = idx.query(args.query, top_k=args.top, domain=args.domain)
        print(f"query domain={dom}")
        for rank, (f, s) in enumerate(hits, 1):
            print(f"#{rank} score={s:.4f} {f}")


if __name__ == "__main__":
    main()
