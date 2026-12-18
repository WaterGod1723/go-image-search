"""Train the part-aware multi-scale encoder on full icons and ROI crops.

The query path is the existing RegionFront ROI crop, but it is now a single
canonical crop.  The encoder owns the part representation: full icons and
crops share the same encoder; the crop must retrieve its full icon.  There is
no learned view proposer and no cross-view Set Attention.

Training losses:
  * global query->full in-batch InfoNCE
  * full->full in-batch InfoNCE (keeps the gallery geometry stable)
  * local-token MaxSim query->full InfoNCE (encourages part correspondence)
  * optional symmetric full->query InfoNCE

Validation/test use full-gallery retrieval.  Checkpoint selection is on val
only; test is evaluated once at the end.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import topk_metrics
from part_aware import load_part_aware_from_base
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


def token_maxsim_pair(qtok, gtok, tau=0.1):
    """qtok, gtok [B,T,D] -> [B,B] MaxSim over tokens."""
    q = F.normalize(qtok, dim=-1)
    g = F.normalize(gtok, dim=-1)
    sim = torch.einsum("btd,nud->btnu", q, g)      # B,T,N,U
    return sim.amax(dim=-1).mean(dim=1)


@torch.no_grad()
def hybrid_orders(qz, qtok, gz, gtok, topk=50, chunk=64):
    qz = F.normalize(qz, dim=-1)
    gz = F.normalize(gz, dim=-1)
    orders = []
    for s in range(0, qz.shape[0], chunk):
        z = qz[s:s + chunk]
        sim = z @ gz.T
        top = sim.argsort(dim=1, descending=True)[:, :topk]
        if qtok is None:
            orders.append(top)
            continue
        q = F.normalize(qtok[s:s + chunk], dim=-1)
        cand = gtok[top]                            # B,K,T,D
        tok_sim = torch.einsum("qtd,qkgd->qktg", q, cand)
        tok_sim = tok_sim.amax(dim=-1).mean(dim=2)  # [B,K], mean query token
        local_order = tok_sim.argsort(dim=1, descending=True)
        orders.append(top.gather(1, local_order))
    return torch.cat(orders, 0)


def metrics_from_orders(orders, d):
    out = {"all": topk_metrics(orders, d["labels"])}
    for name, v in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = d["variants"] == v
        if m.any():
            out[name] = topk_metrics(orders[m], d["labels"][m])
    return out


@torch.no_grad()
def eval_split(model, roi, gallery, device, batch=128):
    model.eval()
    gz, gtok = [], []
    for s in range(0, gallery.shape[0], batch):
        z, tok = model.encode(gallery[s:s + batch].to(device))
        gz.append(z.cpu())
        gtok.append(tok.cpu())
    gz, gtok = torch.cat(gz), torch.cat(gtok)
    qz, qtok = [], []
    for s in range(0, roi["shots"].shape[0], batch):
        x = roi["shots"][s:s + batch].float().div(255).to(device)
        z, tok = model.encode(x)
        qz.append(z.cpu())
        qtok.append(tok.cpu())
    qz, qtok = torch.cat(qz), torch.cat(qtok)
    global_orders = (qz @ gz.T).argsort(dim=1, descending=True)
    hyb_orders = hybrid_orders(qz, qtok, gz, gtok)
    return {
        "global": metrics_from_orders(global_orders, roi),
        "hybrid": metrics_from_orders(hyb_orders, roi),
    }


def fmt(res):
    return " ".join(
        f"{k} {res[k]['top1']:.3f}/{res[k]['top5']:.3f}"
        for k in ("all", "clean", "occluded", "local") if k in res
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--temp", type=float, default=0.10)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--full-weight", type=float, default=0.25)
    parser.add_argument("--token-weight", type=float, default=0.5)
    parser.add_argument("--sym-weight", type=float, default=0.25)
    parser.add_argument("--local-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--base-ckpt",
                        default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--roi-dir", default="runs/part_aware/roi")
    parser.add_argument("--out-dir", default="runs/part_aware/unfrozen")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model, copied = load_part_aware_from_base(ROOT / args.base_ckpt, device)
    print(f"base copied keys={len(copied)} trainable="
          f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
    model.train()

    roi_train = torch.load(ROOT / args.roi_dir / "train.pt",
                           map_location="cpu", weights_only=False)
    roi_val = torch.load(ROOT / args.roi_dir / "val.pt",
                         map_location="cpu", weights_only=False)
    roi_test = torch.load(ROOT / args.roi_dir / "test.pt",
                          map_location="cpu", weights_only=False)
    train_gal = load_gallery_images("train")
    val_gal = load_gallery_images("val")
    test_gal = load_gallery_images("test")
    n_icons = int(train_gal.shape[0])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = (n_icons + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    probs = torch.tensor([(1.0 - args.local_prob) / 2.0,
                          (1.0 - args.local_prob) / 2.0,
                          args.local_prob])
    best = -1.0
    results = {"args": vars(args), "copied_keys": len(copied),
               "params": int(sum(p.numel() for p in model.parameters()))}

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_icons)
        total, tg, tf, tt, ts, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        t0 = time.time()
        for s in range(0, n_icons, args.batch):
            labels = order[s:s + args.batch]
            variants = torch.multinomial(probs, len(labels), replacement=True)
            idx = labels * 3 + variants
            q = roi_train["shots"][idx].float().div(255).to(device)
            full = train_gal[labels].to(device)
            qz, qtok = model.encode(q)
            gz, gtok = model.encode(full)
            target = torch.arange(len(labels), device=device)
            lq = F.cross_entropy(qz @ gz.T / args.temp, target)
            lf = F.cross_entropy(gz @ gz.T / args.temp, target)
            ls = F.cross_entropy((qz @ gz.T).T / args.temp, target)
            lt = F.cross_entropy(token_maxsim_pair(qtok, gtok) / args.temp, target)
            loss = (args.global_weight * lq + args.full_weight * lf +
                    args.token_weight * lt + args.sym_weight * ls)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if device.type == "mps":
                torch.mps.empty_cache()
            total += float(loss.detach().cpu())
            tg += float(lq.detach().cpu())
            tf += float(lf.detach().cpu())
            tt += float(lt.detach().cpu())
            ts += float(ls.detach().cpu())
            n += 1

        msg = (f"epoch {epoch:2d}/{args.epochs} loss {total/max(1,n):.4f} "
               f"(q {tg/max(1,n):.4f} f {tf/max(1,n):.4f} "
               f"t {tt/max(1,n):.4f} s {ts/max(1,n):.4f}) "
               f"{time.time()-t0:.1f}s")
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            r = eval_split(model, roi_val, val_gal, device)
            msg += " | global " + fmt(r["global"]) + " | hybrid " + fmt(r["hybrid"])
            score = r["hybrid"]["all"]["top1"] + 0.2 * r["hybrid"]["all"]["top5"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "metrics": r, "args": vars(args)},
                           out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

    ckpt = torch.load(out_dir / "best.pt", map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["model"])
    results["best_epoch"] = ckpt["epoch"]
    results["val"] = ckpt["metrics"]
    results["test"] = eval_split(model, roi_test, test_gal, device)
    print("test global", fmt(results["test"]["global"]), flush=True)
    print("test hybrid", fmt(results["test"]["hybrid"]), flush=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", out_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
