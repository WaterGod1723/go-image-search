"""Train a top-K candidate reranker on full-screenshot attention retrieval.

Stage 1 is the frozen attention-pooling head (global recall).  Stage 2 sees
the top-K candidates from stage 1 and compares attended query patch tokens
against each candidate clean-icon token set with cross-attention.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder, topk_metrics
from screen_attn import SpatialAttentionHead
from screen_rerank import ScreenReranker
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_queries(enc, head, shots, device, top_tokens=16, batch=128):
    qz, qt = [], []
    for s in range(0, shots.shape[0], batch):
        x = shots[s:s + batch].float().div(255.0).to(device)
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        z, attn = head(f)
        tokens = F.normalize(f.flatten(2).transpose(1, 2), dim=-1)
        idx = attn.topk(top_tokens, dim=1).indices
        tok = tokens.gather(1, idx[:, :, None].expand(-1, -1, tokens.shape[-1]))
        qz.append(z.float().cpu())
        qt.append(tok.half().cpu())
    return torch.cat(qz, 0), torch.cat(qt, 0)


@torch.no_grad()
def encode_gallery(enc, images, device, batch=128):
    zs, ts = [], []
    for s in range(0, images.shape[0], batch):
        z, tok = enc.encode(images[s:s + batch].to(device))
        zs.append(z.float().cpu())
        ts.append(tok.half().cpu())
    return torch.cat(zs, 0), torch.cat(ts, 0)


def load_query_split(path, enc, head, device, top_tokens=16, limit=0):
    d = torch.load(path, map_location="cpu", weights_only=False)
    n = len(d["labels"]) if not limit else min(limit, len(d["labels"]))
    qz, qt = encode_queries(enc, head, d["shots"][:n], device,
                            top_tokens=top_tokens)
    labels = d["labels"][:n].long()
    variants = int(d["meta"]["variants"])
    del d
    return qz, qt, labels, variants


def select_candidates(sim, labels, topk):
    top = sim.topk(topk, dim=1).indices
    cand = top.clone()
    targets = []
    in_top = 0
    for i, lab in enumerate(labels.tolist()):
        pos = (top[i] == lab).nonzero(as_tuple=False)
        if len(pos):
            targets.append(int(pos[0].item()))
            in_top += 1
        else:
            cand[i, -1] = lab
            targets.append(topk - 1)
    return cand, torch.tensor(targets, dtype=torch.long), in_top / max(1, len(labels))


@torch.no_grad()
def evaluate(model, qz, qt, labels, gz, gt, device, topk=10, batch=128):
    global_top = (qz @ gz.T).topk(topk, dim=1).indices
    global_m = topk_metrics(global_top, labels, ks=(1, 5, 10))
    cand_recall = float((global_top == labels[:, None]).any(dim=1).float().mean())
    reranked = global_top.clone()
    for s in range(0, qz.shape[0], batch):
        idx = global_top[s:s + batch]
        scores = model(
            qt[s:s + batch].float().to(device),
            gt[idx].float().to(device),
            qz[s:s + batch].float().to(device),
            gz[idx].to(device),
        )
        order = scores.argsort(dim=1, descending=True).cpu()
        reranked[s:s + batch] = idx.gather(1, order)
    rerank_m = topk_metrics(reranked, labels, ks=(1, 5, 10))
    return {"global": global_m, "rerank": rerank_m,
            "candidate_recall": cand_recall, "n": int(labels.shape[0])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data_rl_pos")
    p.add_argument("--encoder-ckpt", default="runs/rl_active/encoder/best.pt")
    p.add_argument("--attn-ckpt", default="runs/screen_attn_pos/attn_m0.1_best.pt")
    p.add_argument("--out-dir", default="runs/screen_rerank_pos")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--q-tokens", type=int, default=16)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    for q in enc.parameters():
        q.requires_grad_(False)
    enc.eval()
    st = torch.load(ROOT / args.attn_ckpt, map_location="cpu", weights_only=False)
    head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
    head.load_state_dict(st["model"])
    head.eval()
    for q in head.parameters():
        q.requires_grad_(False)
    print(f"device={device} data={args.data_dir} attn={args.attn_ckpt} "
          f"topk={args.topk} q_tokens={args.q_tokens}", flush=True)

    t0 = time.time()
    print("extracting query tokens + gallery tokens...", flush=True)
    tr_qz, tr_qt, tr_l, tr_v = load_query_split(
        ROOT / args.data_dir / "train.pt", enc, head, device, args.q_tokens)
    va_qz, va_qt, va_l, va_v = load_query_split(
        ROOT / args.data_dir / "val.pt", enc, head, device, args.q_tokens)
    te_qz, te_qt, te_l, te_v = load_query_split(
        ROOT / args.data_dir / "test.pt", enc, head, device, args.q_tokens)
    tr_gz, tr_gt = encode_gallery(enc, load_gallery_images("train"), device)
    va_gz, va_gt = encode_gallery(enc, load_gallery_images("val"), device)
    te_gz, te_gt = encode_gallery(enc, load_gallery_images("test"), device)
    print(f"queries train={tuple(tr_qt.shape)} val={tuple(va_qt.shape)} "
          f"test={tuple(te_qt.shape)} galleries={tuple(tr_gt.shape)} "
          f"({time.time() - t0:.1f}s)", flush=True)

    model = ScreenReranker().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    n_icons = tr_l.shape[0] // tr_v
    steps = (n_icons + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    best_epoch = -1
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_icons, generator=gen)
        tot, cnt, in_top = 0.0, 0, 0.0
        t0 = time.time()
        for s in range(0, n_icons, args.batch):
            icons = order[s:s + args.batch]
            v = torch.randint(0, tr_v, (len(icons),), generator=gen)
            idx = icons * tr_v + v
            qz = tr_qz[idx]
            qt = tr_qt[idx].float().to(device)
            sim = qz @ tr_gz.T
            cand, target, hit = select_candidates(sim, tr_l[idx], args.topk)
            gz = tr_gz[cand].to(device)
            gt = tr_gt[cand].float().to(device)
            score = model(qt, gt, qz.to(device), gz)
            loss = F.cross_entropy(score, target.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach().cpu()) * len(icons)
            cnt += len(icons)
            in_top += hit * len(icons)
        vm = evaluate(model, va_qz, va_qt, va_l, va_gz, va_gt, device,
                      topk=args.topk)
        msg = (f"ep {ep:2d}/{args.epochs} loss={tot / max(cnt, 1):.4f} "
               f"in_top={in_top / max(cnt, 1):.3f} "
               f"val global={vm['global']['top1']:.3f}/{vm['global']['top5']:.3f} "
               f"rerank={vm['rerank']['top1']:.3f}/{vm['rerank']['top5']:.3f} "
               f"cand={vm['candidate_recall']:.3f} time={time.time() - t0:.1f}s")
        score = vm["rerank"]["top1"] + 0.2 * vm["rerank"]["top5"]
        if score > best:
            best = score
            best_epoch = ep
            torch.save({"model": model.state_dict(), "val": vm,
                        "args": vars(args)}, out_dir / "best.pt")
            msg += " *"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": tot / max(cnt, 1), "val": vm})
    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    val_m = evaluate(model, va_qz, va_qt, va_l, va_gz, va_gt, device,
                     topk=args.topk)
    test_m = evaluate(model, te_qz, te_qt, te_l, te_gz, te_gt, device,
                      topk=args.topk)
    out = {"args": vars(args), "best_epoch": best_epoch,
           "val": val_m, "test": test_m,
           "global_test": test_m["global"],
           "history": history}
    (out_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False,
                                                 indent=2))
    print(f"best epoch={best_epoch}", flush=True)
    print(f"val  {val_m}", flush=True)
    print(f"test {test_m}", flush=True)
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
