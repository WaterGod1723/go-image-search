"""Train handcrafted feature branches + MLP fusion on the public split.

The frozen part-aware encoder is optional: with ``--use-base`` its global
embedding is the residual anchor, otherwise the fused handcrafted embedding is
used alone.  Model selection uses validation only; test is never loaded here.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import topk_metrics
from manual_fusion import ManualFusionNet
from part_matching_common import FEATURE_DIR, ROOT, metrics_from_orders

MANUAL_DIR = ROOT / "runs/manual_fusion/features"
FEATURES = ("hog", "color", "shape")


def full_orders(global_order, top, sorted_idx):
    qn = top.shape[0]
    first = top.gather(1, sorted_idx)
    used = torch.zeros_like(global_order, dtype=torch.bool)
    used.scatter_(1, top, True)
    tail = global_order[~used].view(qn, -1)
    return torch.cat([first, tail], 1)


def contrastive(a, b, temp):
    target = torch.arange(a.shape[0], device=a.device)
    logits = a @ b.T / temp
    return 0.5 * (F.cross_entropy(logits, target) +
                  F.cross_entropy(logits.T, target))


def load_base(split):
    if split == "train":
        q = torch.load(FEATURE_DIR / "train_q.pt", map_location="cpu",
                       weights_only=False)
        g = torch.load(FEATURE_DIR / "train.pt", map_location="cpu",
                       weights_only=False)
        return {"qz": q["qz"], "qtok": q["qtok"],
                "gz": g["gz"], "gtok": g["gtok"]}
    d = torch.load(FEATURE_DIR / f"{split}.pt", map_location="cpu",
                   weights_only=False)
    return {"qz": d["qz"], "qtok": d["qtok"],
            "gz": d["gz"], "gtok": d["gtok"]}


def load_manual(split):
    return torch.load(MANUAL_DIR / f"{split}.pt", map_location="cpu",
                      weights_only=False)


def feature_batch(cache, idx, prefix, names, device):
    return {name: cache[f"{prefix}{name}"][idx].to(device) for name in names}


@torch.no_grad()
def encode_domain(model, cache, base_z, names, device, prefix,
                  domain_key, chunk=512):
    zs = []
    base = base_z if model.use_base else None
    dom = cache[domain_key]
    total = cache[f"{prefix}{names[0]}"].shape[0]
    for s in range(0, total, chunk):
        idx = torch.arange(s, min(s + chunk, total))
        feats = feature_batch(cache, idx, prefix, names, device)
        bz = base[idx].to(device) if base is not None else None
        d = dom[idx].to(device)
        z, _ = model(feats, base_z=bz, domain=d)
        zs.append(z.cpu())
    return torch.cat(zs, 0)


@torch.no_grad()
def evaluate(model, cache, base, names, device, rerank_mu=0.0):
    zq = encode_domain(model, cache, base["qz"], names, device,
                       "", "domains")
    zg = encode_domain(model, cache, base["gz"], names, device,
                       "g_", "g_domains")
    sim = zq @ zg.T
    go = sim.argsort(dim=1, descending=True)
    res = {"global": metrics_from_orders(go, cache["labels"], cache["variants"])}
    if base.get("gtok") is not None and base.get("qtok") is not None:
        top = go[:, :min(50, zg.shape[0])]
        cand = base["gtok"][top]
        tok = torch.einsum("qtd,qkgd->qktg", base["qtok"], cand)
        tok = tok.amax(dim=-1).mean(dim=-1)
        score = sim.gather(1, top) + rerank_mu * tok
        ho = full_orders(go, top, score.argsort(dim=1, descending=True))
        res["hybrid"] = metrics_from_orders(ho, cache["labels"], cache["variants"])
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/manual_fusion/manual")
    parser.add_argument("--features", default="hog,color,shape")
    parser.add_argument("--use-base", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--full-weight", type=float, default=0.25)
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--rerank-mu", type=float, default=0.0,
                        help="weight of base-token score added to fused global score")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=1)
    args = parser.parse_args()
    names = [x.strip() for x in args.features.split(",") if x.strip()]
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = load_manual("train")
    va = load_manual("val")
    tr_base = load_base("train")
    va_base = load_base("val")
    feature_dims = {name: int(tr[name].shape[1]) for name in names}
    n_mono, n_color = int(tr["n_mono"]), int(tr["n_color"])
    n_icons, n_variants = int(tr["n_icons"]), int(tr["n_variants"])
    labels = tr["labels"]
    assert torch.equal(torch.arange(n_icons).repeat_interleave(n_variants), labels)
    print(f"device={device} features={feature_dims} use_base={args.use_base} "
          f"train={tr['hog'].shape[0]} val={va['hog'].shape[0]} "
          f"n_mono={n_mono} n_color={n_color}", flush=True)

    model = ManualFusionNet(feature_dims, use_base=args.use_base).to(device)
    print(f"trainable_params={sum(p.numel() for p in model.parameters()):,}",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps = max(1, n_icons // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    history = []
    selection_key = "hybrid" if args.use_base else "global"
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_icons, generator=gen)
        losses, main_losses = [], []
        t0 = time.time()
        for step in range(steps):
            icon_ids = perm[step * args.batch:(step + 1) * args.batch]
            if icon_ids.numel() < 2:
                break
            v = torch.randint(0, n_variants, (icon_ids.numel(),), generator=gen)
            q_idx = icon_ids * n_variants + v
            qf = feature_batch(tr, q_idx, "", names, device)
            gf = feature_batch(tr, icon_ids, "g_", names, device)
            qd = tr["domains"][q_idx].to(device).float()
            gd = tr["g_domains"][icon_ids].to(device).float()
            qbase = tr_base["qz"][q_idx].to(device)
            gbase = tr_base["gz"][icon_ids].to(device)

            zq, eq = model(qf, base_z=qbase, domain=qd)
            zg, eg = model(gf, base_z=gbase, domain=gd)
            main = contrastive(zq, zg, args.temp)
            main = main + args.full_weight * contrastive(zg, zg, args.temp)
            loss = main
            color_mask = (qd > 0.5) & (gd > 0.5)
            for name in names:
                if name == "color":
                    if int(color_mask.sum()) < 2:
                        continue
                    aux = contrastive(eq[name][color_mask],
                                      eg[name][color_mask], args.temp)
                else:
                    aux = contrastive(eq[name], eg[name], args.temp)
                loss = loss + args.aux_weight * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
            main_losses.append(float(main.detach().cpu()))

        msg = (f"epoch {epoch:2d}/{args.epochs} loss "
               f"{sum(losses)/len(losses):.4f} main "
               f"{sum(main_losses)/len(main_losses):.4f} "
               f"{time.time()-t0:.1f}s")
        val_res = None
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_res = evaluate(model, va, va_base, names, device,
                               rerank_mu=args.rerank_mu)
            m = val_res[selection_key]["all"]
            msg += (f" | {selection_key} all {m['top1']:.3f}/"
                    f"{m['top5']:.3f} clean {val_res[selection_key]['clean']['top1']:.3f} "
                    f"local {val_res[selection_key]['local']['top1']:.3f}")
            score = m["top1"] + 0.2 * m["top5"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "metrics": val_res, "args": vars(args),
                            "feature_dims": feature_dims,
                            "feature_names": names},
                           out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        history.append({"epoch": epoch, "loss": sum(losses)/len(losses),
                        "main": sum(main_losses)/len(main_losses),
                        "val": val_res})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done best score={best:.4f} out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
