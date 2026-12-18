"""Train the M3 query adapter on actual M2 front predictions.

The retrieval encoder is frozen; only the lightweight adapter learns.  Training
icons come from the public train split, validation from the public val split.
The user's screenshots are never used here.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate import load_masks
from evaluate_color import load_color_icons
from evaluate_user import load_icon_model
from query_adapter import QueryAdapter, count_params, make_cond
from query_pipeline import build_query_batch, gallery_images

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def embed_gallery(encoder, images, device, batch=256):
    encoder.eval()
    outs = []
    for s in range(0, images.shape[0], batch):
        z, _ = encoder.encode(images[s:s + batch].to(device))
        outs.append(z.cpu())
    return torch.cat(outs, 0)


@torch.no_grad()
def evaluate_val(adapter, encoder, data, preds, gallery_emb, device, variants):
    adapter.eval()
    encoder.eval()
    shots = data["shots"]
    zs = []
    for s in range(0, shots.shape[0], 256):
        xb = shots[s:s + 256].float().div(255).to(device)
        box = preds["box"][s:s + 256].to(device)
        bg = preds["bg"][s:s + 256].to(device)
        inv = preds["invert_logit"][s:s + 256].to(device)
        cond = make_cond(
            box, bg,
            torch.sigmoid(preds["domain_logit"][s:s + 256].to(device)),
            torch.sigmoid(inv),
            torch.sigmoid(preds["presence_logit"][s:s + 256].to(device)),
        )
        q = build_query_batch(xb, box, bg, torch.sigmoid(inv), use_bg=True)
        q = adapter(q, cond)
        z, _ = encoder.encode(q)
        zs.append(z.cpu())
    z = torch.cat(zs, 0)
    sim = z @ gallery_emb.T
    n = z.shape[0]
    top = sim.topk(min(5, gallery_emb.shape[0]), dim=1).indices
    order = sim.argsort(dim=1, descending=True)
    return {
        "n": n,
        "labels": None,
        "top5_idx": top,
        "order": order,
    }


def val_metrics(sim_order, labels):
    n = labels.shape[0]
    rank = (sim_order == labels[:, None]).float().argmax(dim=1) + 1
    return {
        "top1": float((rank <= 1).float().mean()),
        "top5": float((rank <= 5).float().mean()),
        "mrr": float((1.0 / rank.float()).mean()),
        "n": int(n),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--front-dir", default="runs/region_front")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--out-dir", default="runs/m3_adapter")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = torch.load(ROOT / args.data / "train.pt", map_location="cpu")
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    tr_pred = torch.load(ROOT / args.front_dir / "preds_train.pt", map_location="cpu")
    va_pred = torch.load(ROOT / args.front_dir / "preds_val.pt", map_location="cpu")
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    tr_mono = load_masks(mono["train"])
    tr_color_rgb, tr_color_a = load_color_icons(color["train"])
    va_mono = load_masks(mono["val"])
    va_color_rgb, va_color_a = load_color_icons(color["val"])
    tr_gallery = gallery_images(tr_mono, tr_color_rgb, tr_color_a)
    va_gallery = gallery_images(va_mono, va_color_rgb, va_color_a)
    n_mono_tr, n_color_tr = len(mono["train"]), len(color["train"])
    n_mono_va, n_color_va = len(mono["val"]), len(color["val"])
    tr_variants = int(tr.get("meta", {}).get("variants", 4))
    va_variants = int(va.get("meta", {}).get("variants", 2))

    encoder, _ = load_icon_model(ROOT / args.encoder_ckpt, device)
    encoder.eval()
    encoder.requires_grad_(False)
    tr_emb = embed_gallery(encoder, tr_gallery, device)
    va_emb = embed_gallery(encoder, va_gallery, device)
    val_labels = torch.cat([
        torch.arange(n_mono_va).repeat_interleave(va_variants),
        n_mono_va + torch.arange(n_color_va).repeat_interleave(va_variants),
    ])

    adapter = QueryAdapter().to(device)
    print(f"device={device} adapter_params={count_params(adapter):,} "
          f"train_icons={n_mono_tr}+{n_color_tr} val_icons={n_mono_va}+{n_color_va}",
          flush=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
    per_domain = args.batch // 2
    steps = max(1, min(n_mono_tr, n_color_tr) // per_domain)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        adapter.train()
        encoder.eval()
        mono_order = torch.randperm(n_mono_tr, generator=gen)
        color_order = torch.randperm(n_color_tr, generator=gen)
        losses = []
        t0 = time.time()
        for step in range(steps):
            m_ids = mono_order[step * per_domain:(step + 1) * per_domain]
            c_ids = color_order[step * per_domain:(step + 1) * per_domain]
            if len(m_ids) < per_domain:
                break
            m_var = torch.randint(0, tr_variants, (per_domain,), generator=gen)
            c_var = torch.randint(0, tr_variants, (per_domain,), generator=gen)
            m_idx = m_ids * tr_variants + m_var
            c_idx = n_mono_tr * tr_variants + c_ids * tr_variants + c_var
            idx = torch.cat([m_idx, c_idx], 0)
            icon_ids = torch.cat([m_ids, n_mono_tr + c_ids], 0)
            shots = tr["shots"][idx].float().div(255).to(device)
            box = tr_pred["box"][idx].to(device)
            bg = tr_pred["bg"][idx].to(device)
            inv_logit = tr_pred["invert_logit"][idx].to(device)
            cond = make_cond(
                box, bg,
                torch.sigmoid(tr_pred["domain_logit"][idx].to(device)),
                torch.sigmoid(inv_logit),
                torch.sigmoid(tr_pred["presence_logit"][idx].to(device)),
            )
            q = build_query_batch(shots, box, bg, torch.sigmoid(inv_logit), use_bg=True)
            q = adapter(q, cond)
            z, _ = encoder.encode(q)
            zg = tr_emb[icon_ids].to(device)
            sim = z @ zg.T / args.temp
            labels = torch.arange(z.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        eval_every = 2
        msg = f"epoch {epoch:2d}/{args.epochs} loss {sum(losses)/len(losses):.4f} {time.time()-t0:.1f}s"
        val_res = None
        if epoch % eval_every == 0 or epoch == args.epochs:
            order = evaluate_val(adapter, encoder, va, va_pred, va_emb, device, va_variants)["order"]
            val_res = val_metrics(order, val_labels)
            msg += f" | val top1 {val_res['top1']:.3f} top5 {val_res['top5']:.3f} mrr {val_res['mrr']:.3f}"
            score = val_res["top1"] + 0.2 * val_res["top5"]
            if score > best:
                best = score
                torch.save({"model": adapter.state_dict(), "epoch": epoch,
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
