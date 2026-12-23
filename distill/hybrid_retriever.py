"""Hybrid icon + general-photo Python retriever.

Branches:
  * icon  : distilled compact StudentEncoder on canonicalized icons (existing)
  * photo : frozen DINOv3-S/16 general image encoder on raw/resized images
Domain routing (`--domain auto`) checks alpha transparency + flat-background
statistics to choose icon vs photo per image. Explicit `icon`/`photo` overrides.

Usage:
  python distill/hybrid_retriever.py index --lib <dir> --out idx.pt [--domain auto]
  python distill/hybrid_retriever.py query --idx idx.pt -q <image> --top 5 [--domain auto]
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from canon import canonicalize_rgba, canonicalize_query_rgb, load_rgba_png, load_rgb_png
from query_student import load_student, embed_batch
from general_encoder import GeneralPhotoEncoder

IMG_EXTS = (".png", ".webp", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _image_stats(path):
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        alpha = im[..., 3]
        rgb = im[..., :3]
    else:
        alpha = None
        rgb = im
    trans = float((alpha < 250).mean()) if alpha is not None else 0.0
    q = (rgb >> 4).astype(np.int32)
    key = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    vals, cnt = np.unique(key, return_counts=True)
    mode = float(cnt.max() / key.size)
    border = np.concatenate([key[0, :], key[-1, :], key[:, 0], key[:, -1]])
    bvals, bcnt = np.unique(border, return_counts=True)
    border_mode = float(bcnt.max() / border.size)
    bcols = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
    bstd = float(bcols.astype(np.float32).std(axis=0).mean())
    return trans, mode, border_mode, bstd


def detect_domain(path_or_img) -> str:
    """Return 'icon' for transparent/flat-background icon-like images, else 'photo'."""
    if isinstance(path_or_img, (str, os.PathLike)):
        st = _image_stats(path_or_img)
        if st is None:
            return "photo"
        trans, mode, border_mode, bstd = st
    else:
        im = path_or_img
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if im.shape[2] == 4:
            alpha = im[..., 3]
            rgb = im[..., :3]
            trans = float((alpha < 250).mean())
        else:
            rgb = im
            trans = 0.0
        q = (rgb >> 4).astype(np.int32)
        key = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
        _, cnt = np.unique(key, return_counts=True)
        mode = float(cnt.max() / key.size)
        border = np.concatenate([key[0, :], key[-1, :], key[:, 0], key[:, -1]])
        _, bcnt = np.unique(border, return_counts=True)
        border_mode = float(bcnt.max() / border.size)
        bcols = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
        bstd = float(bcols.astype(np.float32).std(axis=0).mean())
    if trans > 0.02:
        return "icon"
    if border_mode > 0.52 and mode > 0.38 and bstd < 30.0:
        return "icon"
    return "photo"


def _canonicalize_icon_query(path):
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if im is not None and im.ndim == 3 and im.shape[2] == 4 and (im[..., 3] < 250).mean() > 0.02:
        return canonicalize_rgba(im[..., [2, 1, 0, 3]])
    return canonicalize_query_rgb(load_rgb_png(str(path)))


def _list_images(lib_dir):
    files = []
    for root, _, names in os.walk(lib_dir):
        for n in sorted(names):
            if n.lower().endswith(IMG_EXTS):
                files.append(os.path.join(root, n))
    return sorted(files)


class HybridIndex:
    def __init__(self, data):
        self.data = data
        self.branches = data["branches"]

    @staticmethod
    def build(lib_dir, domain="auto", icon_ckpt=None, photo_size=224, device=None, batch=128):
        dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        files = _list_images(lib_dir)
        domains = {}
        for f in files:
            domains[f] = detect_domain(f) if domain == "auto" else domain
        icon_files = [f for f in files if domains[f] == "icon"]
        photo_files = [f for f in files if domains[f] == "photo"]
        branches = {}
        if icon_files:
            ckpt = Path(icon_ckpt) if icon_ckpt else ROOT / "distill/work_hard/student_hard.pt"
            if not ckpt.is_absolute():
                ckpt = ROOT / ckpt
            model = load_student(str(ckpt), dev)
            xs = [canonicalize_rgba(load_rgba_png(f)) for f in icon_files]
            embs = embed_batch(model, xs, dev, batch=batch)
            branches["icon"] = {"files": icon_files, "emb": embs, "ckpt": str(ckpt)}
        if photo_files:
            enc = GeneralPhotoEncoder(dev, img_size=photo_size)
            embs = enc.embed_paths(photo_files, batch=32)
            branches["photo"] = {"files": photo_files, "emb": embs,
                                 "model": enc.MODEL_NAME, "img_size": photo_size}
        data = {"branches": branches, "domains": domains, "lib": str(lib_dir),
                "domain_mode": domain}
        # encode the student checkpoint policy into the index
        return HybridIndex(data)

    def save(self, path):
        torch.save(self.data, path)

    @staticmethod
    def load(path):
        return HybridIndex(torch.load(path, map_location="cpu", weights_only=False))

    def query(self, query_path, top_k=5, domain="auto", device=None):
        dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        qdom = detect_domain(query_path) if domain == "auto" else domain
        if qdom not in self.branches:
            qdom = "photo" if "photo" in self.branches else next(iter(self.branches))
        br = self.branches[qdom]
        if qdom == "icon":
            model = load_student(br["ckpt"], dev)
            x = _canonicalize_icon_query(query_path)
            qe = embed_batch(model, [x], dev)
        else:
            enc = GeneralPhotoEncoder(dev, img_size=int(br.get("img_size", 224)))
            qe = enc.embed_paths([query_path], batch=1)
        sim = (qe @ br["emb"].t())[0]
        k = min(int(top_k), sim.numel())
        vals, idx = torch.topk(sim, k)
        return qdom, [(br["files"][i], float(v)) for i, v in zip(idx.tolist(), vals.tolist())]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index")
    pi.add_argument("--lib", required=True)
    pi.add_argument("--out", required=True)
    pi.add_argument("--domain", default="auto", choices=["auto", "icon", "photo"])
    pi.add_argument("--icon-ckpt", default=None)
    pi.add_argument("--photo-size", type=int, default=224)
    pq = sub.add_parser("query")
    pq.add_argument("--idx", required=True)
    pq.add_argument("-q", "--query", required=True)
    pq.add_argument("--top", type=int, default=5)
    pq.add_argument("--domain", default="auto", choices=["auto", "icon", "photo"])
    args = ap.parse_args()
    if args.cmd == "index":
        idx = HybridIndex.build(args.lib, domain=args.domain, icon_ckpt=args.icon_ckpt,
                                photo_size=args.photo_size)
        idx.save(args.out)
        print(f"indexed {sum(len(b['files']) for b in idx.branches.values())} images "
              f"(icon={len(idx.branches.get('icon',{}).get('files',[]))}, "
              f"photo={len(idx.branches.get('photo',{}).get('files',[]))}) -> {args.out}")
    else:
        idx = HybridIndex.load(args.idx)
        dom, hits = idx.query(args.query, top_k=args.top, domain=args.domain)
        print(f"query domain={dom}")
        for rank, (f, s) in enumerate(hits, 1):
            print(f"#{rank} score={s:.4f} {f}")


if __name__ == "__main__":
    main()
