"""Train the attention-based query encoder on synthetic screenshots.

Backbone and gallery embeddings are frozen so existing clean-icon retrieval is
untouched.  Only the query attention head + projection are trained.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate import load_masks
from evaluate_color import load_color_icons
from icon_utils import composite_tensor
from model import SmallIconCNN
from query_attn import QueryAttentionHead, mask_to_cell_target

ROOT = Path(__file__).resolve().parent
FG = torch.tensor([0.07, 0.09, 0.15])
BG = torch.tensor([1.0, 1.0, 1.0])


def load_model(ckpt, device):
    st = torch.load(ROOT / ckpt, map_location=device)
    sd = st["model"]
    td = int(sd["token_proj.weight"].shape[0]) if "token_proj.weight" in sd else None
    model = SmallIconCNN(token_dim=td).to(device)
    model.load_state_dict(sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def clean_gallery(mono_names, color_names, device):
    tensors = []
    if mono_names:
        masks = load_masks(mono_names).to(device)
        x = masks * FG.to(device)[None, :, None, None] + (1 - masks) * BG.to(device)[None, :, None, None]
        tensors.append(x)
    if color_names:
        rgb, a = load_color_icons(color_names)
        cols = []
        for i in range(rgb.shape[0]):
            cols.append(composite_tensor(rgb[i].permute(1, 2, 0).numpy(), a[i, 0].numpy(),
                                         bg=[1.0, 1.0, 1.0]))
        if cols:
            tensors.append(torch.stack(cols))
    return torch.cat([t.cpu() for t in tensors], dim=0)


@torch.no_grad()
def embed(model, tensors, device, batch=256):
    outs = []
    for s in range(0, tensors.shape[0], batch):
        x = tensors[s:s + batch].to(device)
        z, _ = model.encode(x)
        outs.append(z.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def fmap_features(model, shots, device, batch=128):
    model.eval()
    out = torch.empty(shots.shape[0], 128, 8, 8, dtype=torch.float16)
    for s in range(0, shots.shape[0], batch):
        x = shots[s:s + batch].float().div(255).to(device)
        f = model.stage3(model.stage2(model.stage1(model.stem(x))))
        out[s:s + shots[s:s + batch].shape[0]] = f.cpu().half()
    return out


def evaluate_q(qhead, model, feats, masks, names, domains, val_gz, name_to_idx, device, max_n=400):
    qhead.eval()
    n = min(max_n, feats.shape[0])
    correct1 = correct5 = 0
    att_loss = 0.0
    with torch.no_grad():
        for s in range(0, n, 128):
            f = feats[s:s + 128].float().to(device)
            m = masks[s:s + 128].float().div(255).to(device)
            z, attn, logits = qhead(f)
            tgt = mask_to_cell_target(m)
            att_loss += float(-(tgt * (attn.clamp_min(1e-6).log())).sum(dim=1).mean().cpu())
            sim = z @ val_gz.T  # [batch, gallery]
            top = sim.topk(min(5, sim.shape[1]), dim=1).indices
            for j in range(top.shape[0]):
                gi = name_to_idx.get((int(domains[s + j]), names[s + j]))
                if gi is None:
                    continue
                correct1 += int(top[j, 0].item() == gi)
                correct5 += int(gi in top[j].tolist())
    return correct1 / n, correct5 / n, att_loss / max(1, (n + 127) // 128)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--data", default="data_screens")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--att-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="runs/query_attn")
    parser.add_argument("--eval-every", type=int, default=5)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(args.ckpt, device)

    mono_s = json.loads((ROOT / "data" / "splits.json").read_text())
    color_s = json.loads((ROOT / "data_color" / "splits.json").read_text())
    tr = torch.load(ROOT / args.data / "train.pt", map_location="cpu")
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    tr_names = mono_s["train"] + color_s["train"]
    va_names = mono_s["val"] + color_s["val"]
    tr_dom = [0] * len(mono_s["train"]) + [1] * len(color_s["train"])
    va_dom = [0] * len(mono_s["val"]) + [1] * len(color_s["val"])
    # shot -> gallery index
    tr_key = {(d, n): i for i, (d, n) in enumerate(zip(tr_dom, tr_names))}
    va_key = {(d, n): i for i, (d, n) in enumerate(zip(va_dom, va_names))}
    shot_icon = [tr_key[(int(d), n)] for d, n in zip(tr["domains"], tr["names"])]
    shot_icon = torch.tensor(shot_icon, dtype=torch.long)
    print("precomputing clean gallery embeddings + screenshot features...", flush=True)
    t0 = time.time()
    tr_g = torch.cat([
        clean_gallery(mono_s["train"], [], device),
        clean_gallery([], color_s["train"], device),
    ], dim=0)
    va_g = torch.cat([
        clean_gallery(mono_s["val"], [], device),
        clean_gallery([], color_s["val"], device),
    ], dim=0)
    tr_gz = embed(model, tr_g, device)
    va_gz = embed(model, va_g, device).to(device)
    tr_feats = fmap_features(model, tr["shots"], device)
    va_feats = fmap_features(model, va["shots"], device)
    print(f"precomputed in {time.time()-t0:.1f}s train={len(tr_feats)} val={len(va_feats)}", flush=True)

    qhead = QueryAttentionHead().to(device)
    opt = torch.optim.AdamW(qhead.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(tr_names) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_gz_dev = tr_gz.to(device)
    # variant indices per icon (variants contiguous)
    n_icons = len(tr_names)
    variants_per = tr["meta"]["variants"]
    assert len(tr["shots"]) == n_icons * variants_per
    history = []
    for ep in range(1, args.epochs + 1):
        qhead.train()
        order = torch.randperm(n_icons, generator=gen)
        losses = []
        for s in range(0, n_icons - args.batch + 1, args.batch):
            icons = order[s:s + args.batch]
            v = torch.randint(0, variants_per, (len(icons),), generator=gen)
            shot_idx = icons * variants_per + v
            f = tr_feats[shot_idx].float().to(device)
            m = tr["masks"][shot_idx].float().div(255).to(device)
            z, attn, logits = qhead(f)
            gz = tr_gz_dev[icons]
            logits_sim = z @ gz.T / args.temp
            loss = F.cross_entropy(logits_sim, torch.arange(len(icons), device=device))
            tgt = mask_to_cell_target(m)
            att_loss = -(tgt * (attn.clamp_min(1e-6).log())).sum(dim=1).mean()
            loss = loss + args.att_weight * att_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        msg = f"epoch {ep:3d}/{args.epochs} loss {sum(losses)/len(losses):.4f}"
        if ep % args.eval_every == 0 or ep == args.epochs:
            r1, r5, al = evaluate_q(qhead, model, va_feats, va["masks"], va["names"], va["domains"],
                                    va_gz, va_key, device)
            # validate on clean icons too? gallery retrieval untouched; screenshot val is what matters
            score = r1 + 0.2 * r5 - 0.001 * al
            msg += f" | synth val R@1 {r1:.3f} R@5 {r5:.3f} att {al:.3f}"
            if score > best:
                best = score
                torch.save({"model": qhead.state_dict(), "epoch": ep, "val": {"r1": r1, "r5": r5},
                            "args": vars(args)}, out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": sum(losses) / len(losses)})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done best={best:.3f}", flush=True)


if __name__ == "__main__":
    main()
