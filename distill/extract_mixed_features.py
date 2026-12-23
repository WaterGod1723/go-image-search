"""Cache frozen DINOv3-S/16 global features for mixed icon/photo training."""
from __future__ import annotations
import argparse, json, os, random, sys, time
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

SIZE = 224


def canon4_to_rgb224(x: np.ndarray) -> np.ndarray:
    # x [4,H,W] premult RGB + alpha -> RGB on white [H,W,3] uint8
    rgb = np.transpose(x[:3], (1, 2, 0))
    a = x[3:4].transpose(1, 2, 0)
    out = np.clip(rgb + (1.0 - a), 0.0, 1.0) * 255.0
    return out.astype(np.uint8)


@torch.no_grad()
def extract_rgb(enc: GeneralPhotoEncoder, imgs_u8, batch=64):
    embs = []
    dev = enc.device
    for i in range(0, len(imgs_u8), batch):
        arrs = []
        for im in imgs_u8[i:i + batch]:
            if im.shape[0] != enc.img_size or im.shape[1] != enc.img_size:
                im = cv2.resize(im, (enc.img_size, enc.img_size), interpolation=cv2.INTER_AREA if min(im.shape[:2]) > enc.img_size else cv2.INTER_LINEAR)
            arrs.append(im)
        xb = torch.from_numpy(np.stack(arrs)).float().div_(255.0).permute(0, 3, 1, 2).to(dev)
        xb = (xb - enc.mean) / enc.std
        z = enc.model(xb)
        embs.append(F.normalize(z.float(), dim=-1).cpu().half())
    return torch.cat(embs, 0)


def process_icon_split(enc, src_dir: Path, out_path: Path):
    lib = src_dir / "lib"
    qdir = src_dir / "queries"
    gnames = sorted([n[:-4] for n in os.listdir(lib) if n.endswith(".png")])
    t0 = time.time()
    gimgs = [canon4_to_rgb224(canonicalize_rgba(load_rgba_png(str(lib / (n + ".png"))), size=SIZE)) for n in gnames]
    gembs = extract_rgb(enc, gimgs)
    manifest = json.load(open(qdir / "manifest.json"))
    qimgs, qfiles, targets, types = [], [], [], []
    for m in manifest:
        qpath = qdir / m["image"]
        qimgs.append(canon4_to_rgb224(canonicalize_query_rgb(load_rgb_png(str(qpath)), size=SIZE)))
        qfiles.append(m["image"])
        targets.append(m["src"][:-4])
        types.append(m.get("type", "clean"))
    qembs = extract_rgb(enc, qimgs)
    torch.save({"gallery_ids": gnames, "gallery_emb": gembs,
                "query_files": qfiles, "query_emb": qembs,
                "targets": targets, "types": types}, out_path)
    print(f"[icon] {src_dir} -> {out_path}: {len(gnames)} gallery, {len(qfiles)} queries in {time.time()-t0:.1f}s", flush=True)


def make_photo_crops(gallery, fracs=(0.3, 0.5, 0.7), seed=123):
    rng = random.Random(seed)
    crops, targets, qfracs, files = [], [], [], []
    for p in gallery:
        img = load_rgb_png(str(p))
        H, W = img.shape[:2]
        for frac in fracs:
            side = int(round(frac * min(H, W)))
            x0 = rng.randint(0, max(0, W - side))
            y0 = rng.randint(0, max(0, H - side))
            crops.append(img[y0:y0 + side, x0:x0 + side])
            targets.append(p.stem)
            qfracs.append(frac)
            files.append(f"{p.stem}_{int(round(frac*100)):02d}")
    return crops, targets, qfracs, files


def process_photo_split(enc, gdir: Path, out_path: Path, qdir: Path | None = None,
                        fracs=(0.3, 0.5, 0.7), seed=123):
    t0 = time.time()
    gallery = sorted(gdir.glob("*.jpg")) + sorted(gdir.glob("*.png"))
    gallery = [p for p in gallery if p.suffix.lower() in (".jpg", ".png")]
    gimgs = [load_rgb_png(str(p)) for p in gallery]
    gembs = extract_rgb(enc, gimgs)
    if qdir is not None:
        specs = json.load(open(qdir / "specs_meta.json"))
        qimgs = [load_rgb_png(str(s["file"])) for s in specs]
        targets = [s["target"] for s in specs]
        qfracs = [s["frac"] for s in specs]
        qfiles = [s["image"] for s in specs]
    else:
        qimgs, targets, qfracs, qfiles = make_photo_crops(gallery, fracs=fracs, seed=seed)
    qembs = extract_rgb(enc, qimgs)
    torch.save({"gallery_ids": [p.stem for p in gallery],
                "gallery_files": [str(p) for p in gallery],
                "gallery_emb": gembs,
                "query_emb": qembs, "query_targets": targets,
                "query_fracs": qfracs, "query_files": qfiles}, out_path)
    print(f"[photo] {gdir} -> {out_path}: {len(gallery)} gallery, {len(qimgs)} queries in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="distill/mixed_feats")
    args = ap.parse_args()
    out = ROOT / args.out if not os.path.isabs(args.out) else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc = GeneralPhotoEncoder(dev, img_size=SIZE)
    # icons: work_hard train/val/test + clean test
    process_icon_split(enc, ROOT / "distill/work_hard/train", out / "icon_train.pt")
    process_icon_split(enc, ROOT / "distill/work_hard/val", out / "icon_val.pt")
    process_icon_split(enc, ROOT / "distill/work_hard/test", out / "icon_test_hard.pt")
    process_icon_split(enc, ROOT / "distill/work/test", out / "icon_test_clean.pt")
    # photos
    mp = ROOT / "distill/mixed_photos"
    process_photo_split(enc, mp / "train/gallery", out / "photo_train.pt", seed=321)
    process_photo_split(enc, mp / "val/gallery", out / "photo_val.pt", seed=654)
    rp = ROOT / "distill/real_photos"
    process_photo_split(enc, rp / "gallery", out / "photo_test.pt", qdir=rp / "queries")


if __name__ == "__main__":
    main()
