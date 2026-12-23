"""Distill the Go teacher ranking engine into a compact Python student encoder.

The student maps a canonical 64x64 sprite (premultiplied RGB + alpha) to an
L2-normalized embedding. We train with listwise KL against the teacher's
top-K relevance distribution plus a ground-truth cross-entropy term.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from canon import canonicalize_rgba, canonicalize_query_rgb, load_rgba_png, load_rgb_png
from student_model import StudentEncoder


def get_canon(split_dir: Path, size: int = 64, force: bool = False):
    cache = split_dir / f"canon{size}.pt"
    if cache.exists() and not force:
        return torch.load(cache, map_location="cpu", weights_only=False)
    lib = split_dir / "lib"
    qdir = split_dir / "queries"
    gnames = sorted([n[:-4] for n in os.listdir(lib) if n.endswith(".png")])
    g = np.stack([canonicalize_rgba(load_rgba_png(str(lib / (n + ".png"))), size=size) for n in gnames])
    manifest = json.load(open(qdir / "manifest.json"))
    qfiles = [str(qdir / m["image"]) for m in manifest]
    q = np.stack([canonicalize_query_rgb(load_rgb_png(f), size=size) for f in qfiles])
    targets = [os.path.basename(m["src"])[:-4] for m in manifest]
    out = {
        "gallery_ids": gnames,
        "gallery_x": torch.from_numpy(g).to(torch.float16),
        "query_files": qfiles,
        "query_x": torch.from_numpy(q).to(torch.float16),
        "targets": targets,
    }
    torch.save(out, cache)
    return out


def load_teacher(split_dir: Path):
    rows = [json.loads(l) for l in open(split_dir / "teacher.jsonl")]
    by_file = {os.path.basename(r["file"]): r for r in rows}
    return by_file


def build_target(rows, query_files, gallery_ids, gt_weight: float, kd_temp: float):
    gidx = {g: i for i, g in enumerate(gallery_ids)}
    target_idx = torch.zeros(len(query_files), dtype=torch.long)
    tgt_dist = torch.zeros(len(query_files), len(gallery_ids), dtype=torch.float32)
    teacher_top1 = []
    for qi, f in enumerate(query_files):
        r = rows[os.path.basename(f)]
        tid = gidx.get(r["target"])
        target_idx[qi] = tid if tid is not None else 0
        hits = [(h["id"], h["score"]) for h in (r.get("hits") or []) if h["id"] in gidx]
        # teacher soft distribution over its top-K hits
        if hits:
            scores = torch.tensor([s for _, s in hits], dtype=torch.float32) / kd_temp
            p = torch.softmax(scores, dim=0)
            for (gid, _), pv in zip(hits, p):
                tgt_dist[qi, gidx[gid]] += (1 - gt_weight) * pv
            teacher_top1.append(gidx[hits[0][0]])
        else:
            teacher_top1.append(-1)
        # ground-truth target always gets positive mass (teacher is ~94% top1)
        if tid is not None and gt_weight > 0:
            tgt_dist[qi, tid] += gt_weight
        s = tgt_dist[qi].sum()
        if s > 0:
            tgt_dist[qi] /= s
    return target_idx, tgt_dist, torch.tensor(teacher_top1, dtype=torch.long)


def augment_batch(x, rng):
    """Small random affine/contrast jitter on canonical 4ch sprites (on CPU)."""
    B, C, H, W = x.shape
    # random rotation +/-10 deg + scale 0.92..1.08 + shift +/-2 px
    ang = (torch.rand(B) * 2 - 1) * (10 * np.pi / 180)
    sc = 0.92 + torch.rand(B) * 0.16
    tx = (torch.rand(B) * 2 - 1) * (2.0 / (H / 2))
    ty = (torch.rand(B) * 2 - 1) * (2.0 / (H / 2))
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3)
    # affine_grid maps output->input; inverse of rotate/scale leads to this matrix
    theta[:, 0, 0] = c / sc
    theta[:, 0, 1] = s / sc
    theta[:, 1, 0] = -s / sc
    theta[:, 1, 1] = c / sc
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, size=(B, C, H, W), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def embed_all(model, x, device, batch=128):
    model.eval()
    out = []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(device).float()
        out.append(model(xb).float().cpu())
    model.train()
    return torch.cat(out, 0)


@torch.no_grad()
def evaluate(model, split_name, canon, device, batch=128, work_dir=None):
    gx = canon["gallery_x"].float()
    qx = canon["query_x"].float()
    gemb = embed_all(model, gx, device, batch)
    qemb = embed_all(model, qx, device, batch)
    sim = qemb @ gemb.t()
    gidx = {g: i for i, g in enumerate(canon["gallery_ids"])}
    tgt = torch.tensor([gidx[t] for t in canon["targets"]], dtype=torch.long)
    top = sim.topk(5, dim=1).indices
    top1 = (top[:, 0] == tgt).float().mean().item()
    top5 = (top == tgt[:, None]).any(dim=1).float().mean().item()
    # teacher agreement
    teacher = load_teacher((work_dir or (HERE.parent / "distill/work")) / split_name)
    agree = 0
    n = 0
    for i, f in enumerate(canon["query_files"]):
        r = teacher[os.path.basename(f)]
        if r.get("hits"):
            t1 = gidx.get(r["hits"][0]["id"])
            if t1 is not None:
                agree += int(top[i, 0].item() == t1)
                n += 1
    return {"top1": top1, "top5": top5, "teacher_top1_agree": agree / max(1, n), "n": len(tgt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="distill/work")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--rot-group", type=int, default=8)
    ap.add_argument("--kd-temp", type=float, default=0.12)
    ap.add_argument("--gt-weight", type=float, default=0.25)
    ap.add_argument("--logit-scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="distill/work/student_distill.pt")
    ap.add_argument("--force-canon", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = Path("/Users/pyj/code/go/go-image-search")
    work = Path(args.work)
    if not work.is_absolute():
        work = root / work
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_dir = work / args.train_split
    val_dir = work / args.val_split
    test_dir = work / args.test_split
    tr = get_canon(train_dir, force=args.force_canon)
    va = get_canon(val_dir, force=args.force_canon)
    te = get_canon(test_dir, force=args.force_canon)
    tr_rows = load_teacher(train_dir)
    tgt_idx, tgt_dist, tr_teacher_top1 = build_target(
        tr_rows, tr["query_files"], tr["gallery_ids"], args.gt_weight, args.kd_temp)
    tgt_idx = tgt_idx.to(device)
    tgt_dist = tgt_dist.to(device)
    gx = tr["gallery_x"].float()
    qx = tr["query_x"].float()
    Nq = qx.shape[0]

    model = StudentEncoder(emb_dim=args.emb_dim, width=args.width,
                           rot_group=args.rot_group, use_group=args.rot_group > 1).to(device)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    gx_dev = gx.to(device)

    best = -1.0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, Nq, (args.batch,)).to(device)
        qb = qx[idx.cpu()].to(device).float()
        if args.rot_group > 1:
            qb = augment_batch(qb.cpu(), None).to(device)
        # encode full gallery with grad (small gallery; ensures both towers learn)
        gb = gx_dev
        if args.rot_group > 1 and step % 2 == 0:
            gb = augment_batch(gx, None).to(device)
        qemb = model(qb)
        gemb = model(gb)
        logits = (qemb @ gemb.t()) * args.logit_scale
        logp = F.log_softmax(logits, dim=1)
        loss_kl = F.kl_div(logp, tgt_dist[idx], reduction="batchmean")
        loss_ce = F.cross_entropy(logits, tgt_idx[idx])
        loss = loss_kl + 0.5 * loss_ce
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            print(f"step {step}/{args.steps} loss={loss.item():.4f} kl={loss_kl.item():.4f} "
                  f"ce={loss_ce.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        if step % 100 == 0 or step == args.steps:
            rv = evaluate(model, args.val_split, va, device, work_dir=work)
            print(f"  [eval step {step}] val top1={rv['top1']:.4f} top5={rv['top5']:.4f} "
                  f"agree={rv['teacher_top1_agree']:.4f}", flush=True)
            score = rv["top1"] + 0.2 * rv["top5"] + 0.1 * rv["teacher_top1_agree"]
            if score > best:
                best = score
                ck = {"model": model.state_dict(), "args": vars(args), "val": rv, "step": step}
                out = root / args.out if not os.path.isabs(args.out) else Path(args.out)
                torch.save(ck, out)
                print(f"  saved best -> {out}", flush=True)
    # final held-out test report
    te_ck = torch.load(root / args.out if not os.path.isabs(args.out) else args.out, map_location="cpu", weights_only=False)
    model.load_state_dict(te_ck["model"])
    rt = evaluate(model, args.test_split, te, device, work_dir=work)
    te_ck["test"] = rt
    torch.save(te_ck, root / args.out if not os.path.isabs(args.out) else args.out)
    print(f"  [final test] top1={rt['top1']:.4f} top5={rt['top5']:.4f} "
          f"agree={rt['teacher_top1_agree']:.4f}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
