"""Prepare teacher-student distillation data from icon-vec's icon corpus.

Samples disjoint train/val/test icon sets (by icon-vec manifest split, which
splits by icon collection), hardlinks clean sprites into flat directories,
then generates Go-teacher-style screenshot queries with Go's cmd/gentest.

Output layout:
  work/<split>/lib/<safe_id>.png       clean library / query-source icons
  work/<split>/queries/sample_*.png    generated queries
  work/<split>/queries/manifest.json   gentest manifest (image -> src)
  work/<split>/ids.json                safe_id -> icon-vec id
"""
from __future__ import annotations
import argparse, json, os, random, shutil, subprocess, sys
from pathlib import Path

ICON_VEC = Path("/Users/pyj/code/py/icon-vec")
GO_ROOT = Path("/Users/pyj/code/go/go-image-search")


def safe_id(e):
    return e["prefix"] + "__" + e["name"]


def stratified_sample(entries, n, rng):
    by_p = {}
    for e in entries:
        by_p.setdefault(e["prefix"], []).append(e)
    prefixes = sorted(by_p)
    # round-robin across collections so every collection is represented
    for p in prefixes:
        rng.shuffle(by_p[p])
    out = []
    idx = {p: 0 for p in prefixes}
    while len(out) < n:
        progress = False
        for p in prefixes:
            if idx[p] < len(by_p[p]):
                out.append(by_p[p][idx[p]])
                idx[p] += 1
                progress = True
                if len(out) >= n:
                    break
        if not progress:
            break
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="distill/work")
    ap.add_argument("--train-icons", type=int, default=1500)
    ap.add_argument("--val-icons", type=int, default=400)
    ap.add_argument("--test-icons", type=int, default=700)
    ap.add_argument("--train-queries", type=int, default=4500)
    ap.add_argument("--val-queries", type=int, default=800)
    ap.add_argument("--test-queries", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-text", action="store_true", help="generate queries without edge text")
    args = ap.parse_args()

    work = Path(args.work)
    if not work.is_absolute():
        work = GO_ROOT / work
    manifest = json.load(open(ICON_VEC / "data/manifest.json"))
    rng = random.Random(args.seed)
    splits = {
        "train": (manifest["splits"]["train"], args.train_icons, args.train_queries, args.seed + 1),
        "val": (manifest["splits"]["val"], args.val_icons, args.val_queries, args.seed + 2),
        "test": (manifest["splits"]["test"], args.test_icons, args.test_queries, args.seed + 3),
    }
    gentest_bin = "gentest"
    if shutil.which(gentest_bin) is None:
        gentest_bin = "/tmp/gentest"
    for split, (entries, n_icons, n_queries, seed) in splits.items():
        sdir = work / split
        lib = sdir / "lib"
        qdir = sdir / "queries"
        if args.force and sdir.exists():
            shutil.rmtree(sdir)
        lib.mkdir(parents=True, exist_ok=True)
        qdir.mkdir(parents=True, exist_ok=True)
        id_map = {}
        chosen = stratified_sample(entries, n_icons, rng)
        for e in chosen:
            sid = safe_id(e)
            src = ICON_VEC / "data/sprites" / e["prefix"] / (e["name"] + ".png")
            dst = lib / (sid + ".png")
            id_map[sid] = e["id"]
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
        json.dump(id_map, open(sdir / "ids.json", "w"), indent=1)
        print(f"[{split}] {len(chosen)} icons -> {lib}")
        if not (qdir / "manifest.json").exists() or args.force:
            cmd = [gentest_bin, "-src", str(lib), "-out", str(qdir),
                   "-n", str(n_queries), "-seed", str(seed)]
            if args.no_text:
                cmd.append("-no-text")
            subprocess.run(cmd, check=True, cwd=GO_ROOT)
        else:
            print(f"[{split}] queries already exist, skipping gentest")


if __name__ == "__main__":
    main()
