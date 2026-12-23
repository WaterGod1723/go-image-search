"""Build a richer hard-query distillation set from the clean gentest queries.

Adds (per split) a mix of:
  clean    : existing no-text gentest queries
  text     : gentest queries with edge text (default gentest mode)
  degraded : low-res upscaled, JPEG, blur/noise
  distractor: 1-3 other icons pasted around the target on the query canvas
  crop     : screenshot cropped from edges while keeping >=70% of target bbox
"""
from __future__ import annotations
import argparse, copy, json, math, os, random, shutil, subprocess
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import sys
sys.path.insert(0, str(HERE))
from canon import load_rgba_png, load_rgb_png


def target_bbox(meta):
    """Reconstruct approximate target screen bbox [x0,y0,x1,y1] from gentest manifest."""
    w, h = meta["canvas"]
    crop = meta["crop"]  # x,y,w,h trimmed source sprite
    sw, sh = crop[2], crop[3]
    deg = meta["rotation"]
    rad = math.radians(deg)
    cs, sn = math.cos(rad), math.sin(rad)
    rot_w = sw * abs(cs) + sh * abs(sn)
    rot_h = sw * abs(sn) + sh * abs(cs)
    scale = meta["scale"]
    tx, ty = meta.get("translate", [0, 0])
    ox, oy = w / 2.0 + tx, h / 2.0 + ty
    hw, hh = rot_w * scale / 2.0, rot_h * scale / 2.0
    return [ox - hw, oy - hh, ox + hw, oy + hh]


def warp_sprite_canvas(sp_rgba, canvas_w, canvas_h, cx, cy, side_px, theta):
    sp_h, sp_w = sp_rgba.shape[:2]
    scale = side_px / float(max(sp_w, sp_h))
    c, s = math.cos(theta), math.sin(theta)
    c0, r0 = sp_w / 2.0, sp_h / 2.0
    M = np.array([[scale * c, -scale * s, cx - scale * (c * c0 - s * r0)],
                  [scale * s, scale * c, cy - scale * (s * c0 + c * r0)]], dtype=np.float32)
    return cv2.warpAffine(sp_rgba, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def composite(canvas_rgb, layer_rgba, opacity=0.6):
    a = layer_rgba[..., 3:4].astype(np.float32) / 255.0 * opacity
    rgb = layer_rgba[..., :3].astype(np.float32)
    out = canvas_rgb.astype(np.float32) * (1 - a) + rgb * a
    return np.clip(out, 0, 255).astype(np.uint8)


def augment_degraded(img, rng):
    H, W = img.shape[:2]
    out = img
    # low-resolution screenshot: downscale then back up
    if rng.random() < 0.8:
        f = rng.uniform(0.22, 0.55)
        small = cv2.resize(out, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.6:
        q = rng.randint(35, 85)
        ok, enc = cv2.imencode(".jpg", out[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    if rng.random() < 0.5:
        sig = rng.uniform(0.4, 1.8)
        out = cv2.GaussianBlur(out, (0, 0), sig)
    if rng.random() < 0.5:
        out = np.clip(out.astype(np.float32) + np.random.normal(0, rng.uniform(2, 10), out.shape), 0, 255).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="distill/work")
    ap.add_argument("--out", default="distill/work_hard")
    ap.add_argument("--clean-train", type=int, default=2000)
    ap.add_argument("--clean-val", type=int, default=400)
    ap.add_argument("--clean-test", type=int, default=800)
    ap.add_argument("--per-type-train", type=int, default=600)
    ap.add_argument("--per-type-val", type=int, default=150)
    ap.add_argument("--per-type-test", type=int, default=250)
    ap.add_argument("--crop-train", type=int, default=300)
    ap.add_argument("--crop-val", type=int, default=100)
    ap.add_argument("--crop-test", type=int, default=120)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--gentest", default="/tmp/gentest")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    work = Path(args.work)
    if not work.is_absolute():
        work = ROOT / work
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    split_cfg = {
        "train": (args.clean_train, args.per_type_train, args.crop_train, args.seed + 11),
        "val": (args.clean_val, args.per_type_val, args.crop_val, args.seed + 22),
        "test": (args.clean_test, args.per_type_test, args.crop_test, args.seed + 33),
    }
    for split, (n_clean, n_type, n_crop, seed) in split_cfg.items():
        src_dir = work / split
        out_dir = out_root / split
        qdir = out_dir / "queries"
        if out_dir.exists() and args.force:
            shutil.rmtree(out_dir)
        qdir.mkdir(parents=True, exist_ok=True)
        # lib symlink or copy path? create symlink to source lib for convenience
        lib_link = out_dir / "lib"
        if not lib_link.exists():
            os.symlink(str(src_dir / "lib"), str(lib_link))
        clean_manifest = json.load(open(src_dir / "queries" / "manifest.json"))
        clean_manifest = [m for m in clean_manifest if (src_dir / "queries" / m["image"]).exists()]
        rng = random.Random(seed)
        manifest = []
        # select clean subset
        clean_sel = rng.sample(clean_manifest, min(n_clean, len(clean_manifest)))
        for i, m in enumerate(clean_sel):
            name = f"clean_{i:05d}.png"
            src_img = src_dir / "queries" / m["image"]
            dst = qdir / name
            if not dst.exists():
                os.symlink(str(src_img), str(dst))
            manifest.append({"image": name, "src": m["src"], "type": "clean"})
        print(f"[{split}] clean {len(clean_sel)}", flush=True)

        # text queries via gentest
        text_tmp = out_dir / "_text_tmp"
        if text_tmp.exists():
            shutil.rmtree(text_tmp)
        subprocess.run([args.gentest, "-src", str(src_dir / "lib"), "-out", str(text_tmp),
                        "-n", str(n_type), "-seed", str(seed + 101)], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
        tman = json.load(open(text_tmp / "manifest.json"))
        # prefer queries that actually have text
        with_text = [m for m in tman if m.get("texts")]
        use_text = with_text[:n_type] if len(with_text) >= n_type else tman[:n_type]
        for i, m in enumerate(use_text):
            name = f"text_{i:05d}.png"
            shutil.copyfile(text_tmp / m["image"], qdir / name)
            manifest.append({"image": name, "src": m["src"], "type": "text"})
        shutil.rmtree(text_tmp)
        print(f"[{split}] text {len(use_text)}", flush=True)

        # degraded from clean
        degr_sel = rng.sample(clean_manifest, min(n_type, len(clean_manifest)))
        for i, m in enumerate(degr_sel):
            img = load_rgb_png(str(src_dir / "queries" / m["image"]))
            img = augment_degraded(img, rng)
            name = f"degr_{i:05d}.png"
            cv2.imencode(".png", img[..., ::-1])[1].tofile(str(qdir / name))
            manifest.append({"image": name, "src": m["src"], "type": "degraded"})
        print(f"[{split}] degraded {len(degr_sel)}", flush=True)

        # distractor overlay from clean
        all_lib = sorted([n[:-4] for n in os.listdir(src_dir / "lib") if n.endswith(".png")])
        sprite_cache = {}
        def get_sprite(sid):
            if sid not in sprite_cache:
                if len(sprite_cache) > 128:
                    sprite_cache.clear()
                sprite_cache[sid] = load_rgba_png(str(src_dir / "lib" / (sid + ".png")))
            return sprite_cache[sid]
        distr_sel = rng.sample(clean_manifest, min(n_type, len(clean_manifest)))
        for i, m in enumerate(distr_sel):
            img = load_rgb_png(str(src_dir / "queries" / m["image"]))
            H, W = img.shape[:2]
            tb = target_bbox(m)
            target_id = m["src"][:-4]
            placed = 0
            want = rng.randint(1, 3)
            for _ in range(want * 15):
                if placed >= want:
                    break
                did = rng.choice(all_lib)
                if did == target_id:
                    continue
                sp = get_sprite(did)
                side = rng.uniform(0.12, 0.28) * min(W, H)
                ang = rng.uniform(-math.pi, math.pi)
                cx = rng.uniform(side * 0.5, W - side * 0.5)
                cy = rng.uniform(side * 0.5, H - side * 0.5)
                # reject overlap with target bbox (expanded)
                if (cx + side * 0.5 > tb[0] - 4 and cx - side * 0.5 < tb[2] + 4 and
                        cy + side * 0.5 > tb[1] - 4 and cy - side * 0.5 < tb[3] + 4):
                    continue
                layer = warp_sprite_canvas(sp, W, H, cx, cy, side, ang)
                if (layer[..., 3] > 8).sum() < 16:
                    continue
                img = composite(img, layer, rng.uniform(0.35, 0.8))
                placed += 1
            name = f"distr_{i:05d}.png"
            cv2.imencode(".png", img[..., ::-1])[1].tofile(str(qdir / name))
            manifest.append({"image": name, "src": m["src"], "type": "distractor"})
        print(f"[{split}] distractor {len(distr_sel)}", flush=True)

        # crop from clean while keeping >=70% target bbox
        crop_sel = rng.sample(clean_manifest, min(n_crop, len(clean_manifest)))
        for i, m in enumerate(crop_sel):
            img = load_rgb_png(str(src_dir / "queries" / m["image"]))
            H, W = img.shape[:2]
            tb = target_bbox(m)
            tarea = max(1.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            out = img
            for _try in range(30):
                f1 = rng.uniform(0.03, 0.14)
                f2 = rng.uniform(0.0, 0.10)
                side = rng.randint(0, 3)
                x0, y0, x1, y1 = 0, 0, W, H
                if side == 0:
                    x0 = int(W * f1)
                elif side == 1:
                    x1 = int(W * (1 - f1))
                elif side == 2:
                    y0 = int(H * f1)
                else:
                    y1 = int(H * (1 - f1))
                # optionally a bit from orthogonal side
                if rng.random() < 0.4:
                    y0 += int(H * f2 * 0.5)
                if x1 - x0 < W * 0.6 or y1 - y0 < H * 0.6:
                    continue
                ix0, iy0 = max(tb[0], x0), max(tb[1], y0)
                ix1, iy1 = min(tb[2], x1), min(tb[3], y1)
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                if inter / tarea >= 0.7 and ix1 > ix0 and iy1 > iy0:
                    out = img[y0:y1, x0:x1]
                    break
            name = f"crop_{i:05d}.png"
            cv2.imencode(".png", out[..., ::-1])[1].tofile(str(qdir / name))
            manifest.append({"image": name, "src": m["src"], "type": "crop"})
        print(f"[{split}] crop {len(crop_sel)}", flush=True)
        json.dump(manifest, open(qdir / "manifest.json", "w"), indent=1)
        print(f"[{split}] total {len(manifest)} queries -> {qdir}", flush=True)


if __name__ == "__main__":
    main()
