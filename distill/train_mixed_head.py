"""Mixed-domain training of a shared projection head on frozen DINOv3 features.

Jointly trains one MLP head (icons + real photos in the same embedding space):
  * icon branch : listwise KD to Go teacher top-K + ground-truth CE over gallery
  * photo branch: crop -> full-photo retrieval CE over the train photo gallery
Cached DINOv3-S/16 features come from distill/extract_mixed_features.py.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class MixedHead(nn.Module):
    def __init__(self, in_dim=384, hidden=512, out_dim=256, dropout=0.1,
                 domain_token=False, residual_scale=False):
        super().__init__()
        self.domain_token = bool(domain_token)
        self.emb = nn.Embedding(2, in_dim) if domain_token else None
        if domain_token:
            nn.init.normal_(self.emb.weight, std=0.02)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x, domain_id: int = 0):
        if self.emb is not None:
            tok = self.emb.weight[domain_id].unsqueeze(0).expand_as(x)
            x = x + tok
        z = self.net(x)
        return F.normalize(z.float(), dim=-1)


def load_teacher_targets(torch_path, gallery_ids, teacher_jsonl, gt_weight=0.4, kd_temp=0.12):
    d = torch.load(torch_path, map_location="cpu", weights_only=False)
    gidx = {g: i for i, g in enumerate(gallery_ids)}
    rows = [json.loads(l) for l in open(teacher_jsonl)]
    by_file = {os.path.basename(r["file"]): r for r in rows}
    nq, ng = len(d["query_files"]), len(gallery_ids)
    tgt_dist = torch.zeros(nq, ng, dtype=torch.float32)
    tgt_idx = torch.zeros(nq, dtype=torch.long)
    for qi, qf in enumerate(d["query_files"]):
        r = by_file.get(qf)
        target_id = d["targets"][qi]
        ti = gidx.get(target_id)
        tgt_idx[qi] = ti if ti is not None else 0
        if r:
            hits = [(h["id"], h["score"]) for h in (r.get("hits") or []) if h["id"] in gidx]
            if hits:
                scores = torch.tensor([s for _, s in hits], dtype=torch.float32) / kd_temp
                p = torch.softmax(scores, dim=0)
                for (gid, _), pv in zip(hits, p):
                    tgt_dist[qi, gidx[gid]] += (1 - gt_weight) * pv
        if ti is not None and gt_weight > 0:
            tgt_dist[qi, ti] += gt_weight
        s = tgt_dist[qi].sum()
        if s > 0:
            tgt_dist[qi] /= s
    return tgt_dist, tgt_idx


@torch.no_grad()
def embed(head, feats, domain, batch=256):
    head.eval()
    dev = next(head.parameters()).device
    out = []
    for i in range(0, feats.shape[0], batch):
        out.append(head(feats[i:i + batch].float().to(dev), domain).float().cpu())
    return torch.cat(out, 0)


def topk_metrics(query_emb, gallery_emb, tgt_idx, k=5):
    sim = query_emb @ gallery_emb.t()
    top = sim.topk(min(k, gallery_emb.shape[0]), dim=1).indices
    tgt = torch.as_tensor(tgt_idx, dtype=torch.long)
    t1 = (top[:, 0] == tgt).float().mean().item()
    t5 = (top == tgt[:, None]).any(1).float().mean().item() if top.shape[1] >= 5 else None
    t10 = (top == tgt[:, None]).any(1).float().mean().item() if top.shape[1] >= 10 else None
    return {"top1": t1, "top5": t5, "top10": t10}


@torch.no_grad()
def evaluate(head, data, domain, teacher_jsonl=None, types=None):
    gidx = {g: i for i, g in enumerate(data["gallery_ids"])}
    tgt = lambda key: [gidx.get(t, -1) for t in data[key]]
    ge = embed(head, data["gallery_emb"], domain)
    qe = embed(head, data["query_emb"], domain)
    tg = tgt("targets" if "targets" in data else "query_targets")
    res = topk_metrics(qe, ge, tg, k=10)
    out = {"overall": res}
    if types is not None:
        per = {}
        qidx = {}
        for i, t in enumerate(types):
            qidx.setdefault(t, []).append(i)
        sim = qe @ ge.t()
        for t, idxs in sorted(qidx.items()):
            sub = sim[idxs]
            tsub = torch.tensor([tg[i] for i in idxs])
            top = sub.topk(min(5, ge.shape[0]), dim=1).indices
            per[t] = {"n": len(idxs),
                      "top1": (top[:, 0] == tsub).float().mean().item(),
                      "top5": (top == tsub[:, None]).any(1).float().mean().item()}
        out["per_type"] = per
    if teacher_jsonl is not None and os.path.exists(teacher_jsonl):
        rows = {os.path.basename(r["file"]): r for r in (json.loads(l) for l in open(teacher_jsonl))}
        t1 = n = 0
        for qf in data["query_files"]:
            r = rows.get(qf)
            if r:
                n += 1
                t1 += int(r.get("target_rank") == 1)
        out["teacher_top1"] = t1 / max(1, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="distill/mixed_feats")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-icon", type=int, default=64)
    ap.add_argument("--batch-photo", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--out-dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--domain-token", action="store_true")
    ap.add_argument("--kd-temp", type=float, default=0.12)
    ap.add_argument("--gt-weight", type=float, default=0.4)
    ap.add_argument("--icon-scale", type=float, default=5.0)
    ap.add_argument("--photo-scale", type=float, default=15.0)
    ap.add_argument("--photo-weight", type=float, default=1.0)
    ap.add_argument("--icon-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="distill/mixed_feats/mixed_head.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    fd = ROOT / args.feats if not os.path.isabs(args.feats) else Path(args.feats)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    itr = torch.load(fd / "icon_train.pt", map_location="cpu", weights_only=False)
    iva = torch.load(fd / "icon_val.pt", map_location="cpu", weights_only=False)
    ith = torch.load(fd / "icon_test_hard.pt", map_location="cpu", weights_only=False)
    itc = torch.load(fd / "icon_test_clean.pt", map_location="cpu", weights_only=False)
    ptr = torch.load(fd / "photo_train.pt", map_location="cpu", weights_only=False)
    pva = torch.load(fd / "photo_val.pt", map_location="cpu", weights_only=False)
    pte = torch.load(fd / "photo_test.pt", map_location="cpu", weights_only=False)

    tgt_dist, tgt_idx = load_teacher_targets(
        fd / "icon_train.pt", itr["gallery_ids"],
        ROOT / "distill/work_hard/train/teacher.jsonl", args.gt_weight, args.kd_temp)
    i_g = itr["gallery_emb"].float().to(dev)
    i_q = itr["query_emb"].float().to(dev)
    tgt_dist_d = tgt_dist.to(dev)
    tgt_idx_d = tgt_idx.to(dev)
    p_g = ptr["gallery_emb"].float().to(dev)
    p_q = ptr["query_emb"].float().to(dev)
    pgidx = {g: i for i, g in enumerate(ptr["gallery_ids"])}
    p_tgt = torch.tensor([pgidx[t] for t in ptr["query_targets"]], dtype=torch.long, device=dev)

    head = MixedHead(in_dim=itr["gallery_emb"].shape[1], hidden=args.hidden,
                     out_dim=args.out_dim, dropout=args.dropout,
                     domain_token=args.domain_token).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)
    n_i, n_p = i_q.shape[0], p_q.shape[0]
    best = -1.0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        # icon batch: listwise KD over full gallery + CE
        ii = torch.randint(0, n_i, (args.batch_icon,), device=dev)
        ie = head(i_q[ii], 0)  # [Bi,out]
        ig = head(i_g, 0)      # [Ng,out]
        ilogits = (ie @ ig.t()) * args.icon_scale
        loss_kl = F.kl_div(F.log_softmax(ilogits, dim=1), tgt_dist_d[ii], reduction="batchmean")
        loss_ce_i = F.cross_entropy(ilogits, tgt_idx_d[ii])
        loss_i = loss_kl + 0.5 * loss_ce_i
        # photo batch: crop -> full-photo CE over full gallery
        pi = torch.randint(0, n_p, (args.batch_photo,), device=dev)
        pe = head(p_q[pi], 1)
        pg = head(p_g, 1)
        plogits = (pe @ pg.t()) * args.photo_scale
        loss_p = F.cross_entropy(plogits, p_tgt[pi])
        loss = args.icon_weight * loss_i + args.photo_weight * loss_p
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step}/{args.steps} loss={loss.item():.4f} "
                  f"(icon={loss_i.item():.4f} kl={loss_kl.item():.4f} ce={loss_ce_i.item():.4f}, photo={loss_p.item():.4f}) "
                  f"({time.time()-t0:.1f}s)", flush=True)
        if step % 200 == 0 or step == args.steps:
            rv_i = evaluate(head, iva, 0, ROOT / "distill/work_hard/val/teacher.jsonl",
                            types=iva.get("types"))
            rv_p = evaluate(head, pva, 1)
            # combined selection score: icon val hard + photo val top1
            score = rv_i["overall"]["top1"] + rv_p["overall"]["top1"]
            print(f"  [eval {step}] icon_val top1={rv_i['overall']['top1']:.4f} "
                  f"top5={rv_i['overall']['top5']:.4f} (teacher={rv_i.get('teacher_top1',0):.3f}) | "
                  f"photo_val top1={rv_p['overall']['top1']:.4f} top5={rv_p['overall']['top5']:.4f} "
                  f"score={score:.4f}", flush=True)
            if score > best:
                best = score
                out = ROOT / args.out if not os.path.isabs(args.out) else Path(args.out)
                torch.save({"model": head.state_dict(), "args": vars(args),
                            "icon_val": rv_i, "photo_val": rv_p, "step": step}, out)
                print(f"  saved best -> {out}", flush=True)
    # final reports on held-out test
    ck = torch.load(ROOT / args.out if not os.path.isabs(args.out) else args.out,
                    map_location="cpu", weights_only=False)
    head.load_state_dict(ck["model"])
    reports = {
        "icon_test_hard": evaluate(head, ith, 0, ROOT / "distill/work_hard/test/teacher.jsonl", types=ith.get("types")),
        "icon_test_clean": evaluate(head, itc, 0),
        "photo_test": evaluate(head, pte, 1),
    }
    # photo per crop frac
    pte_eval = reports["photo_test"]
    qe = embed(head, pte["query_emb"], 1); ge = embed(head, pte["gallery_emb"], 1)
    sim = qe @ ge.t(); top = sim.topk(10, dim=1).indices
    gidx = {g: i for i, g in enumerate(pte["gallery_ids"])}
    per_frac = {}
    for frac in sorted(set(pte["query_fracs"])):
        idxs = [i for i, f in enumerate(pte["query_fracs"]) if abs(f - frac) < 1e-6]
        t1 = t5 = t10 = 0
        for i in idxs:
            ti = gidx[pte["query_targets"][i]]
            row = top[i].tolist()
            t1 += int(row[0] == ti)
            t5 += int(ti in row[:5])
            t10 += int(ti in row[:10])
        n = len(idxs)
        per_frac[f"{frac:.1f}"] = {"top1": t1 / n, "top5": t5 / n, "top10": t10 / n}
    reports["photo_test_per_frac"] = per_frac
    ck["reports"] = reports
    torch.save(ck, ROOT / args.out if not os.path.isabs(args.out) else args.out)
    print("\n=== FINAL TEST ===")
    print("icon hard:", json.dumps(reports["icon_test_hard"], indent=1))
    print("icon clean:", json.dumps(reports["icon_test_clean"]))
    print("photo test:", json.dumps(reports["photo_test"]))
    print("photo per frac:", json.dumps(per_frac, indent=1))


if __name__ == "__main__":
    main()
