"""Download real photos from picsum.photos, crop parts as queries, evaluate.

Compares:
  * Go teacher engine (hand-crafted features + MLP, built on the photo gallery)
  * distilled clean-icon student
  * distilled hard-query student
No training on these photos; this is a zero-shot cross-domain retrieval test.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, json, os, random, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from canon import canonicalize_rgba, canonicalize_query_rgb, load_rgba_png, load_rgb_png
from query_student import load_student, embed_batch


def download_one(args):
    idx, url, out, retries = args
    if out.exists() and out.stat().st_size > 1000:
        return idx, True
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
    for k in range(retries):
        try:
            with urlopen(req, timeout=25) as r:
                data = r.read()
            if len(data) > 1000:
                out.write_bytes(data)
                return idx, True
        except Exception as e:
            if k == retries - 1:
                print(f"  download fail idx={idx}: {e}", flush=True)
            time.sleep(1.0 + k)
    return idx, False


def download_gallery(gdir: Path, n: int, seeds_prefix: str = "realphoto"):
    gdir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i in range(n):
        out = gdir / f"p{i:04d}.jpg"
        url = f"https://picsum.photos/seed/{seeds_prefix}{i:04d}/800/600"
        tasks.append((i, url, out, 3))
    ok = 0
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for idx, good in ex.map(download_one, tasks):
            ok += int(good)
            if (idx + 1) % 20 == 0:
                print(f"  downloaded/checked {idx+1}/{n} (ok={ok})", flush=True)
    return sorted([p for p in gdir.glob("*.jpg") if p.stat().st_size > 1000])


def make_crop_queries(gallery, qdir: Path, fracs=(0.3, 0.5, 0.7), seed=123):
    qdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    specs = []
    for gi, p in enumerate(gallery):
        gid = p.stem
        img = load_rgb_png(str(p))
        H, W = img.shape[:2]
        for frac in fracs:
            side = int(round(frac * min(H, W)))
            x0 = rng.randint(0, max(0, W - side))
            y0 = rng.randint(0, max(0, H - side))
            crop = img[y0:y0 + side, x0:x0 + side]
            name = f"crop_{gid}_{int(round(frac*100)):02d}.png"
            out = qdir / name
            cv2.imencode(".png", crop[..., ::-1])[1].tofile(str(out))
            specs.append({"file": str(out), "target": gid, "frac": frac,
                          "image": name})
    with open(qdir / "specs.jsonl", "w") as f:
        for s in specs:
            f.write(json.dumps({"file": s["file"], "target": s["target"]}) + "\n")
    with open(qdir / "specs_meta.json", "w") as f:
        json.dump(specs, f)
    return specs


def score_rank(rows, specs, fracs):
    by_file = {os.path.basename(r["file"]): r for r in rows}
    out = {}
    for frac in fracs:
        sel = [s for s in specs if abs(s["frac"] - frac) < 1e-6]
        t1 = t5 = t10 = 0
        ranks = []
        for s in sel:
            r = by_file.get(s["image"])
            if r is None:
                continue
            tr = r.get("target_rank", -1)
            if tr == 1:
                t1 += 1
            if 0 < tr <= 5:
                t5 += 1
            if 0 < tr <= 10:
                t10 += 1
            ranks.append(tr if tr > 0 else 1000)
        n = max(1, len(sel))
        out[f"{frac:.1f}"] = {
            "n": len(sel), "top1": t1 / n, "top5": t5 / n, "top10": t10 / n,
            "median_rank": float(np.median(ranks)) if ranks else None,
        }
    return out


@torch.no_grad()
def eval_student(model, gallery, specs, dev, batch=128):
    gxs = [canonicalize_rgba(load_rgba_png(str(p))) for p in gallery]
    gemb = embed_batch(model, gxs, dev)
    qxs = [canonicalize_query_rgb(load_rgb_png(s["file"])) for s in specs]
    qemb = embed_batch(model, qxs, dev, batch=batch)
    gidx = {p.stem: i for i, p in enumerate(gallery)}
    sim = qemb @ gemb.t()
    top = sim.topk(min(10, gemb.shape[0]), dim=1).indices.cpu().numpy()
    fracs = sorted({s["frac"] for s in specs})
    out = {}
    for frac in fracs:
        sel_idx = [i for i, s in enumerate(specs) if abs(s["frac"] - frac) < 1e-6]
        t1 = t5 = t10 = 0
        ranks = []
        for i in sel_idx:
            ti = gidx[specs[i]["target"]]
            row = top[i]
            where = np.where(row == ti)[0]
            rank = int(where[0]) + 1 if len(where) else 1000
            t1 += int(rank == 1)
            t5 += int(rank <= 5)
            t10 += int(rank <= 10)
            ranks.append(rank)
        n = max(1, len(sel_idx))
        out[f"{frac:.1f}"] = {
            "n": len(sel_idx), "top1": t1 / n, "top5": t5 / n, "top10": t10 / n,
            "median_rank": float(np.median(ranks)) if ranks else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dir", default="distill/real_photos")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--redo-queries", action="store_true")
    ap.add_argument("--fracs", default="0.3,0.5,0.7")
    args = ap.parse_args()
    fracs = tuple(float(x) for x in args.fracs.split(","))
    base = Path(args.dir)
    if not base.is_absolute():
        base = ROOT / base
    gdir = base / "gallery"
    qdir = base / "queries"
    if not args.skip_download:
        print(f"downloading {args.n} real photos from picsum.photos ...", flush=True)
        gallery = download_gallery(gdir, args.n)
    else:
        gallery = sorted(gdir.glob("*.jpg"))
    print(f"gallery: {len(gallery)} downloaded photos", flush=True)
    if not gallery:
        raise SystemExit("no photos")
    if args.redo_queries or not (qdir / "specs_meta.json").exists():
        specs = make_crop_queries(gallery, qdir, fracs=fracs)
    else:
        specs = json.load(open(qdir / "specs_meta.json"))
    print(f"queries: {len(specs)} crops at fracs={fracs}", flush=True)

    # 1) Go teacher
    t0 = time.time()
    t_out = base / "teacher.jsonl"
    cmd = ["/tmp/exportteacher", "-lib", str(gdir), "-index", str(base / "teacher.idx"),
           "-specs", str(qdir / "specs.jsonl"), "-top", "10", "-weights", str(ROOT / "weights.gob"),
           "-out", str(t_out), "-workers", "8"]
    print("running Go teacher ...", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    trows = [json.loads(l) for l in open(t_out)]
    t_metrics = score_rank(trows, specs, fracs)
    print(f"Go teacher done in {time.time()-t0:.1f}s", flush=True)

    # 2) Students
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results = {"gallery": len(gallery), "queries": len(specs),
               "random_baseline": {"top1": 1 / len(gallery),
                                   "top5": 5 / len(gallery), "top10": 10 / len(gallery)},
               "teacher": t_metrics}
    for name, ckpt in [("student_clean", ROOT / "distill/work/student_distill.pt"),
                       ("student_hard", ROOT / "distill/work_hard/student_hard.pt")]:
        if not ckpt.exists():
            continue
        model = load_student(str(ckpt), dev)
        m = eval_student(model, gallery, specs, dev)
        results[name] = m

    # 3) General-photo branch (frozen DINOv3-S/16)
    from general_encoder import GeneralPhotoEncoder
    qpaths = [x["file"] for x in specs]
    enc = GeneralPhotoEncoder(dev, img_size=224)
    gemb = enc.embed_paths([str(p) for p in gallery], batch=32)
    qemb = enc.embed_paths(qpaths, batch=32)
    sim = qemb @ gemb.t()
    top = sim.topk(10, dim=1).indices.numpy()
    gidx = {p.stem: i for i, p in enumerate(gallery)}
    dino_m = {}
    for frac in fracs:
        sel = [i for i, s in enumerate(specs) if abs(s["frac"] - frac) < 1e-6]
        t1 = t5 = t10 = 0
        ranks = []
        for i in sel:
            ti = gidx[specs[i]["target"]]
            row = top[i]
            w = np.where(row == ti)[0]
            rank = int(w[0]) + 1 if len(w) else 1000
            t1 += int(rank == 1)
            t5 += int(rank <= 5)
            t10 += int(rank <= 10)
            ranks.append(rank)
        n = max(1, len(sel))
        dino_m[f"{frac:.1f}"] = {"n": len(sel), "top1": t1 / n, "top5": t5 / n,
                                 "top10": t10 / n, "median_rank": float(np.median(ranks))}
    results["general_photo_dino"] = dino_m

    print("\n=== real-photo crop retrieval (top-1 / top-5, n per frac) ===")
    for frac in fracs:
        key = f"{frac:.1f}"
        print(f"\ncrop frac {key}:")
        for name in ["teacher", "student_clean", "student_hard", "general_photo_dino"]:
            if name not in results:
                continue
            r = results[name][key]
            print(f"  {name:18s} top1={r['top1']:.3f} top5={r['top5']:.3f} "
                  f"top10={r['top10']:.3f} median_rank={r['median_rank']}")
    out_json = base / "results.json"
    json.dump(results, open(out_json, "w"), indent=2)
    print(f"\nsaved {out_json}")


if __name__ == "__main__":
    main()
