"""Train the soft-ROI query encoder end-to-end with retrieval loss.

The query side (front backbone, dense ROI head, ROI attributes and QueryAdapter)
is trainable; the icon encoder is frozen because the gallery index is built from
it.  No front supervision is used in this experiment: the only loss is the
symmetric InfoNCE retrieval loss against gallery embeddings.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import encode_images, load_region_front, topk_metrics
from evaluate import load_masks
from evaluate_color import load_color_icons
from evaluate_user import load_icon_model
from query_adapter import QueryAdapter
from query_pipeline import gallery_images
from soft_roi import SoftROIQueryEncoder

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate_val(model, val, gallery_z, gallery_tok, labels, device, chunk=256):
    model.eval()
    zs, ls = [], []
    shots = val["shots"]
    for s in range(0, shots.shape[0], chunk):
        xb = shots[s:s + chunk].float().div(255).to(device)
        z, local = model.encode(xb)
        zs.append(z.cpu())
        ls.append(local.cpu())
    z = torch.cat(zs, 0)
    local = torch.cat(ls, 0)
    sim = z @ gallery_z.T
    global_order = sim.argsort(dim=1, descending=True)[:, :50]
    res = {"global": topk_metrics(global_order, labels)}
    k = min(50, gallery_z.shape[0])
    top = global_order[:, :k]
    cand = gallery_tok[top]
    tok_sim = torch.einsum("qmd,qkgd->qkmg", local, cand)
    tok_sim = tok_sim.max(dim=-1).values.mean(dim=-1)
    local_order = tok_sim.argsort(dim=1, descending=True)
    hybrid_order = top.gather(1, local_order)
    res["hybrid"] = topk_metrics(hybrid_order, labels)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--init-adapter", default="")
    parser.add_argument("--out-dir", default="runs/soft_roi")
    parser.add_argument("--epochs", type=int, default=50)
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
    tr_emb, _ = encode_images(encoder, tr_gallery, device)
    va_emb, va_tok = encode_images(encoder, va_gallery, device)

    front = load_region_front(ROOT / args.front_ckpt, device)
    adapter = QueryAdapter()
    if args.init_adapter:
        st = torch.load(ROOT / args.init_adapter, map_location="cpu")
        adapter.load_state_dict(st["model"])
    model = SoftROIQueryEncoder(
        front=front,
        encoder=copy.deepcopy(encoder),
        adapter=adapter,
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"device={device} trainable_params={sum(p.numel() for p in trainable):,} "
          f"train_icons={n_mono_tr}+{n_color_tr} val_icons={n_mono_va}+{n_color_va} "
          f"init_adapter={args.init_adapter or 'scratch'}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    per_domain = args.batch // 2
    steps = max(1, min(n_mono_tr, n_color_tr) // per_domain)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    history = []

    if args.init_adapter:
        init_res = evaluate_val(model, va, va_emb, va_tok, val_labels, device)
        best = init_res["global"]["top1"] + 0.2 * init_res["global"]["top5"]
        torch.save({"model": model.state_dict(), "epoch": 0,
                    "metrics": init_res, "args": vars(args)},
                   out_dir / "best.pt")
        print(f"epoch  0 init | global top1 {init_res['global']['top1']:.3f} "
              f"top5 {init_res['global']['top5']:.3f} | hybrid top1 "
              f"{init_res['hybrid']['top1']:.3f} top5 "
              f"{init_res['hybrid']['top5']:.3f} *saved*", flush=True)
        history.append({"epoch": 0, "loss": None, "val": init_res})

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
            z, _ = model.encode(shots)
            zg = tr_emb[icon_ids].to(device)
            sim = z @ zg.T / args.temp
            labels = torch.arange(z.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))

        msg = (f"epoch {epoch:2d}/{args.epochs} loss {sum(losses)/len(losses):.4f} "
               f"{time.time()-t0:.1f}s")
        val_res = None
        if epoch % 2 == 0 or epoch == args.epochs:
            val_res = evaluate_val(model, va, va_emb, va_tok, val_labels, device)
            msg += (f" | global top1 {val_res['global']['top1']:.3f} "
                    f"top5 {val_res['global']['top5']:.3f} | hybrid top1 "
                    f"{val_res['hybrid']['top1']:.3f} top5 "
                    f"{val_res['hybrid']['top5']:.3f}")
            score = val_res["global"]["top1"] + 0.2 * val_res["global"]["top5"]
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
