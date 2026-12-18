"""Train the HOG + base-embedding fusion branch on cached 128px data."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import topk_metrics
from hog_branch import HogFusionBranch

ROOT = Path(__file__).resolve().parent


def val_metrics(model, cache, device):
    model.eval()
    zs = []
    z_base = cache["z_base"]
    hog = cache["hog"]
    with torch.no_grad():
        for s in range(0, z_base.shape[0], 512):
            zs.append(model(z_base[s:s + 512].to(device),
                            hog[s:s + 512].to(device)).cpu())
    z = torch.cat(zs, 0)
    labels = cache["labels"]
    gz, gtok = cache["gallery_z"], cache["gallery_tok"]
    local = cache["local"]
    sim = z @ gz.T
    global_order = sim.argsort(dim=1, descending=True)[:, :50]
    res = {"global": topk_metrics(global_order, labels)}
    k = min(50, gz.shape[0])
    top = global_order[:, :k]
    cand = gtok[top]
    tok = torch.einsum("qmd,qkgd->qkmg", local, cand)
    tok = tok.max(dim=-1).values.mean(dim=-1)
    h_token = top.gather(1, tok.argsort(dim=1, descending=True))
    res["hybrid_token"] = topk_metrics(h_token, labels)
    for mu in (1.0, 1.5):
        score = sim.gather(1, top) + mu * tok
        h = top.gather(1, score.argsort(dim=1, descending=True))
        res[f"hybrid_mu{mu:g}"] = topk_metrics(h, labels)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/hog_branch")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = torch.load(out_dir / "cache_train.pt", map_location="cpu")
    va = torch.load(out_dir / "cache_val.pt", map_location="cpu")
    tr_z, tr_hog, tr_labels = tr["z_base"], tr["hog"], tr["labels"]
    tr_gz = tr["gallery_z"]
    n_mono, n_color, variants = tr["n_mono"], tr["n_color"], tr["variants"]
    print(f"device={device} train={tr_z.shape[0]} val={va['z_base'].shape[0]} "
          f"hog_dim={tr_hog.shape[1]} base_val={va.get('base_metrics')}", flush=True)

    model = HogFusionBranch(emb_dim=tr_z.shape[1],
                            hog_dim=tr_hog.shape[1]).to(device)
    print(f"trainable_params={sum(p.numel() for p in model.parameters()):,}",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    per_domain = args.batch // 2
    steps = max(1, min(n_mono, n_color) // per_domain)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        mono_order = torch.randperm(n_mono, generator=gen)
        color_order = torch.randperm(n_color, generator=gen)
        losses = []
        t0 = time.time()
        for step in range(steps):
            m_ids = mono_order[step * per_domain:(step + 1) * per_domain]
            c_ids = color_order[step * per_domain:(step + 1) * per_domain]
            if len(m_ids) < per_domain:
                break
            m_var = torch.randint(0, variants, (per_domain,), generator=gen)
            c_var = torch.randint(0, variants, (per_domain,), generator=gen)
            m_idx = m_ids * variants + m_var
            c_idx = n_mono * variants + c_ids * variants + c_var
            idx = torch.cat([m_idx, c_idx], 0)
            icon_ids = torch.cat([m_ids, n_mono + c_ids], 0)
            z = model(tr_z[idx].to(device), tr_hog[idx].to(device))
            zg = tr_gz[icon_ids].to(device)
            sim = z @ zg.T / args.temp
            labels = torch.arange(z.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(sim, labels) +
                          F.cross_entropy(sim.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        msg = (f"epoch {epoch:2d}/{args.epochs} loss "
               f"{sum(losses)/len(losses):.4f} {time.time()-t0:.1f}s")
        val_res = None
        if epoch % 2 == 0 or epoch == args.epochs:
            val_res = val_metrics(model, va, device)
            msg += (f" | global {val_res['global']['top1']:.3f}/"
                    f"{val_res['global']['top5']:.3f} token {val_res['hybrid_token']['top1']:.3f}/"
                    f"{val_res['hybrid_token']['top5']:.3f} mu1 {val_res['hybrid_mu1']['top1']:.3f}/"
                    f"{val_res['hybrid_mu1']['top5']:.3f}")
            score = (val_res["global"]["top1"] +
                     0.2 * val_res["global"]["top5"])
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch,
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
