"""Train the M4 candidate-conditioned verifier and validate top-K reranking."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import (
    encode_images, load_adapter, load_encoder, make_query_batches,
    retrieve_hybrid, topk_metrics,
)
from evaluate import load_masks
from evaluate_color import load_color_icons
from front_net import compute_front_targets
from query_adapter import count_params
from query_pipeline import gallery_images
from verifier import CandidateVerifier

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def verifier_scores(verifier, queries, conds, candidates, gallery, device,
                    batch=512):
    """queries [Q,3,64,64], conds [Q,10], candidates [Q,K] -> [Q,K] scores."""
    qn, K = candidates.shape
    outs = []
    for s in range(0, qn, batch):
        sl = slice(s, min(qn, s + batch))
        q = queries[sl]
        c = conds[sl]
        cand = candidates[sl]
        b = q.shape[0]
        for inner in range(0, b, 64):
            qq = q[inner:inner + 64]
            cc = c[inner:inner + 64]
            cd = cand[inner:inner + 64]
            kk = cd.shape[1]
            qrep = qq[:, None].expand(-1, kk, -1, -1, -1).reshape(-1, 3, 64, 64)
            crep = gallery[cd.reshape(-1)].to(device)
            condrep = cc[:, None].expand(-1, kk, -1).reshape(-1, cc.shape[1])
            logit, _ = verifier(qrep.to(device), crep, condrep.to(device))
            outs.append(logit.cpu().view(qq.shape[0], kk))
    return torch.cat(outs, 0)


@torch.no_grad()
def evaluate_val(verifier, encoder, adapter, val_q, val_cond, val_orders,
                 val_labels, val_gallery, device, topk_rerank=20):
    base = topk_metrics(val_orders, val_labels)
    verifier.eval()
    K = min(topk_rerank, val_orders.shape[1])
    scores = verifier_scores(verifier, val_q, val_cond, val_orders[:, :K],
                             val_gallery, device)
    local = scores.argsort(dim=1, descending=True)
    reranked_head = val_orders[:, :K].gather(1, local)
    if val_orders.shape[1] > K:
        reranked = torch.cat([reranked_head, val_orders[:, K:]], dim=1)
    else:
        reranked = reranked_head
    return base, topk_metrics(reranked, val_labels), reranked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--front-dir", default="runs/region_front")
    parser.add_argument("--adapter-ckpt", default="runs/m3_adapter/best.pt")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--out-dir", default="runs/m4_verifier")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rerank-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = torch.load(ROOT / args.data / "train.pt", map_location="cpu")
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    tr_targets = compute_front_targets(tr)
    tr_pred = torch.load(ROOT / args.front_dir / "preds_train.pt", map_location="cpu")
    va_pred = torch.load(ROOT / args.front_dir / "preds_val.pt", map_location="cpu")
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    tr_gallery = gallery_images(load_masks(mono["train"]),
                                *load_color_icons(color["train"]))
    va_gallery = gallery_images(load_masks(mono["val"]),
                                *load_color_icons(color["val"]))
    n_mono_tr, n_color_tr = len(mono["train"]), len(color["train"])
    n_icons = n_mono_tr + n_color_tr
    n_mono_va, n_color_va = len(mono["val"]), len(color["val"])
    tr_variants = int(tr.get("meta", {}).get("variants", 4))
    va_variants = int(va.get("meta", {}).get("variants", 2))
    va_labels = torch.cat([
        torch.arange(n_mono_va).repeat_interleave(va_variants),
        n_mono_va + torch.arange(n_color_va).repeat_interleave(va_variants),
    ])

    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    encoder.requires_grad_(False)
    adapter = load_adapter(ROOT / args.adapter_ckpt, device)
    adapter.requires_grad_(False)
    tr_emb, _ = encode_images(encoder, tr_gallery, device)
    va_emb, va_tok = encode_images(encoder, va_gallery, device)

    _, va_q, va_cond = make_query_batches(va["shots"], va_pred, adapter, device)
    va_orders = retrieve_hybrid(encoder, va_q, va_emb, va_tok, device, topk=50)

    verifier = CandidateVerifier().to(device)
    print(f"device={device} verifier_params={count_params(verifier):,} "
          f"train_icons={n_icons} val_queries={va_q.shape[0]}", flush=True)
    opt = torch.optim.AdamW(verifier.parameters(), lr=args.lr, weight_decay=1e-4)
    per_domain = args.batch // 2
    steps = max(1, min(n_mono_tr, n_color_tr) // per_domain)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        verifier.train()
        mono_order = torch.randperm(n_mono_tr, generator=gen)
        color_order = torch.randperm(n_color_tr, generator=gen)
        losses = []
        t0 = time.time()
        for step in range(steps):
            m_ids = mono_order[step * per_domain:(step + 1) * per_domain]
            c_ids = color_order[step * per_domain:(step + 1) * per_domain]
            if len(m_ids) < per_domain:
                break
            b = per_domain * 2
            m_var = torch.randint(0, tr_variants, (per_domain,), generator=gen)
            c_var = torch.randint(0, tr_variants, (per_domain,), generator=gen)
            idx = torch.cat([m_ids * tr_variants + m_var,
                             n_mono_tr * tr_variants + c_ids * tr_variants + c_var], 0)
            icon_ids = torch.cat([m_ids, n_mono_tr + c_ids], 0)
            with torch.no_grad():
                _, qa, cond = make_query_batches(tr["shots"][idx], {
                    k: v[idx] for k, v in tr_pred.items() if isinstance(v, torch.Tensor)
                }, adapter, device, chunk=b)
                qa = qa.to(device)
                cond = cond.to(device)
                zq, _ = encoder.encode(qa)
                sim = zq @ tr_emb.to(device).T
                top10 = sim.topk(10, dim=1).indices.cpu()
            hard = torch.empty(b, 2, dtype=torch.long)
            for i in range(b):
                gt_i = int(icon_ids[i])
                cand = [int(v) for v in top10[i] if int(v) != gt_i][:2]
                while len(cand) < 2:
                    cand.append((gt_i + 1 + len(cand)) % n_icons)
                hard[i] = torch.tensor(cand)
            rand_neg = torch.randint(0, n_icons, (b,), generator=gen)
            rand_neg = torch.where(rand_neg == icon_ids, (rand_neg + 1) % n_icons, rand_neg)
            cand_ids = torch.cat([icon_ids[:, None], rand_neg[:, None], hard], dim=1)  # [B,4]
            kk = 4
            qrep = qa[:, None].expand(-1, kk, -1, -1, -1).reshape(-1, 3, 64, 64)
            crep = tr_gallery[cand_ids.reshape(-1)].to(device)
            condrep = cond[:, None].expand(-1, kk, -1).reshape(-1, cond.shape[1])
            logit, delta = verifier(qrep, crep, condrep)
            labels = torch.zeros(b, kk, device=device)
            labels[:, 0] = 1.0
            loss_match = F.binary_cross_entropy_with_logits(logit.view(b, kk), labels)
            gt_box = tr_targets["boxes"][idx].to(device)
            pred_box = tr_pred["box"][idx].to(device)
            target_delta = gt_box - pred_box
            pos_delta = delta.view(b, kk, 4)[:, 0]
            loss_box = F.l1_loss(pos_delta, target_delta) * 5.0
            loss = loss_match + loss_box
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        msg = f"epoch {epoch:2d}/{args.epochs} loss {sum(losses)/len(losses):.4f} {time.time()-t0:.1f}s"
        val_res = None
        if epoch % 2 == 0 or epoch == args.epochs:
            base, val_res, _ = evaluate_val(
                verifier, encoder, adapter, va_q, va_cond, va_orders, va_labels,
                va_gallery, device, topk_rerank=args.rerank_k)
            msg += (f" | M3 top1 {base['top1']:.3f} top5 {base['top5']:.3f} -> "
                    f"M4 top1 {val_res['top1']:.3f} top5 {val_res['top5']:.3f}")
            score = val_res["top1"] + 0.2 * val_res["top5"]
            if score > best:
                best = score
                torch.save({"model": verifier.state_dict(), "epoch": epoch,
                            "metrics": val_res, "args": vars(args)},
                           out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses),
                        "val": val_res})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done best={best:.3f}", flush=True)


if __name__ == "__main__":
    main()
