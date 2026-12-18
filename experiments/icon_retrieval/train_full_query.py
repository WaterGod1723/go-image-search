"""Train full-image query encoders F1/F2/F3 on actual frozen front outputs."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import topk_metrics
from evaluate import load_masks
from evaluate_color import load_color_icons
from evaluate_user import load_icon_model
from full_query import FullImageQueryEncoder, count_params
from query_adapter import make_cond
from query_pipeline import gallery_images
from train_adapter import embed_gallery

ROOT = Path(__file__).resolve().parent


def val_conditions(preds, sl, device):
    box = preds["box"][sl].to(device)
    bg = preds["bg"][sl].to(device)
    inv = torch.sigmoid(preds["invert_logit"][sl].to(device))
    cond = make_cond(
        box, bg,
        torch.sigmoid(preds["domain_logit"][sl].to(device)),
        inv,
        torch.sigmoid(preds["presence_logit"][sl].to(device)),
    )
    return box, cond


@torch.no_grad()
def encode_val(model, val, preds, device, chunk=256):
    model.eval()
    zs, ls = [], []
    for s in range(0, val["shots"].shape[0], chunk):
        sl = slice(s, min(val["shots"].shape[0], s + chunk))
        shots = val["shots"][sl].float().div(255).to(device)
        box, cond = val_conditions(preds, sl, device)
        z, local = model.encode(shots, box if model.use_geom else None,
                                cond if model.use_cond else None)
        zs.append(z.cpu())
        ls.append(local.cpu())
    return torch.cat(zs, 0), torch.cat(ls, 0)


@torch.no_grad()
def evaluate_val(model, val, preds, gallery_z, gallery_tok, labels, device):
    z, local = encode_val(model, val, preds, device)
    sim = z @ gallery_z.T
    global_order = sim.argsort(dim=1, descending=True)[:, :50]
    res = {"global": topk_metrics(global_order, labels)}
    k = min(50, gallery_z.shape[0])
    top = global_order[:, :k]
    if gallery_tok is not None:
        cand = gallery_tok[top]                      # [Q,K,Mg,D]
        tok_sim = torch.einsum("qmd,qkgd->qkmg", local, cand)
        tok_sim = tok_sim.max(dim=-1).values.mean(dim=-1)  # [Q,K]
        local_order = tok_sim.argsort(dim=1, descending=True)
        hybrid_order = top.gather(1, local_order)
        res["hybrid"] = topk_metrics(hybrid_order, labels)
    else:
        res["hybrid"] = res["global"]
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["none", "cond", "geo"], default="geo")
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--front-dir", default="runs/region_front")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unfreeze-backbone", action="store_true")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = f"runs/full_{args.mode}"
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
    tr_gallery = gallery_images(load_masks(mono["train"]),
                                *load_color_icons(color["train"]))
    va_gallery = gallery_images(load_masks(mono["val"]),
                                *load_color_icons(color["val"]))
    n_mono_tr, n_color_tr = len(mono["train"]), len(color["train"])
    n_mono_va, n_color_va = len(mono["val"]), len(color["val"])
    tr_variants = int(tr.get("meta", {}).get("variants", 4))
    va_variants = int(va.get("meta", {}).get("variants", 2))
    val_labels = torch.cat([
        torch.arange(n_mono_va).repeat_interleave(va_variants),
        n_mono_va + torch.arange(n_color_va).repeat_interleave(va_variants),
    ])

    encoder, _ = load_icon_model(ROOT / args.encoder_ckpt, device)
    encoder.eval()
    encoder.requires_grad_(False)
    tr_emb = embed_gallery(encoder, tr_gallery, device)
    va_emb, va_tok = None, None
    with torch.no_grad():
        # encode val gallery globally and with token head via encoder.encode
        zs, ts = [], []
        for s in range(0, va_gallery.shape[0], 256):
            z, tok = encoder.encode(va_gallery[s:s + 256].to(device))
            zs.append(z.cpu())
            ts.append(tok.cpu() if tok is not None else None)
        va_emb = torch.cat(zs, 0)
        va_tok = torch.cat(ts, 0) if ts and ts[0] is not None else None

    model = FullImageQueryEncoder(mode=args.mode, encoder=encoder).to(device)
    if args.unfreeze_backbone:
        model.backbone.requires_grad_(True)
    print(f"device={device} mode={args.mode} trainable_params={count_params(model):,} "
          f"train_icons={n_mono_tr}+{n_color_tr} val_icons={n_mono_va}+{n_color_va}",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    per_domain = args.batch // 2
    steps = max(1, min(n_mono_tr, n_color_tr) // per_domain)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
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
            z, _ = model.encode(
                shots,
                box if model.use_geom else None,
                cond if model.use_cond else None,
            )
            zg = tr_emb[icon_ids].to(device)
            sim = z @ zg.T / args.temp
            labels = torch.arange(z.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        msg = f"epoch {epoch:2d}/{args.epochs} loss {sum(losses)/len(losses):.4f} {time.time()-t0:.1f}s"
        val_res = None
        if epoch % 2 == 0 or epoch == args.epochs:
            val_res = evaluate_val(model, va, va_pred, va_emb, va_tok, val_labels, device)
            msg += (f" | global top1 {val_res['global']['top1']:.3f} "
                    f"top5 {val_res['global']['top5']:.3f} | hybrid top1 "
                    f"{val_res['hybrid']['top1']:.3f} top5 {val_res['hybrid']['top5']:.3f}")
            score = val_res["global"]["top1"] + 0.2 * val_res["global"]["top5"]
            if score > best:
                best = score
                state = model.state_dict()
                if not args.unfreeze_backbone:
                    state = {k: v for k, v in state.items()
                             if not k.startswith("backbone.")}
                torch.save({"model": state, "epoch": epoch,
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
