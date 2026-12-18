"""Train the multi-vector model on both mono Lucide line icons and colored icons.

Mono icons use the existing make_views (single random foreground color); colored
icons use make_color_views (original multi-color artwork, random background).
Both types share one encoder, one contrastive batch, and the same late-interaction
and token-correspondence losses.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from augment import add_random_distractor, make_color_views, make_views
from evaluate import load_masks
from evaluate_color import evaluate_color, load_color_icons
from evaluate_mv import evaluate as evaluate_mono
from model import SmallIconCNN, count_params
from train_mv import (
    contrastive_from_sim,
    late_pair_similarities,
    token_correspondence_loss,
)

ROOT = Path(__file__).resolve().parent


def combine_batches(mono_views, mono_geoms, color_views, color_geoms, bm, bc):
    if bm == 0:
        return color_views, color_geoms
    if bc == 0:
        return mono_views, mono_geoms
    view0 = torch.cat([mono_views[:bm], color_views[:bc]], dim=0)
    view1 = torch.cat([mono_views[bm:], color_views[bc:]], dim=0)
    views = torch.cat([view0, view1], dim=0)
    geoms = []
    for v in range(2):
        geoms.append(tuple(torch.cat([mono_geoms[v][k], color_geoms[v][k]], dim=0)
                           for k in range(5)))
    return views, geoms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--late-temp", type=float, default=0.07)
    parser.add_argument("--late-weight", type=float, default=1.0)
    parser.add_argument("--corr-weight", type=float, default=1.0)
    parser.add_argument("--corr-temp", type=float, default=0.1)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--moe-experts", type=int, default=0)
    parser.add_argument("--moe-rank", type=int, default=32)
    parser.add_argument("--moe-lb-weight", type=float, default=0.02)
    parser.add_argument("--distractor-prob", type=float, default=0.4)
    parser.add_argument("--color-grayscale-prob", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--init-ckpt", type=str, default=None,
                        help="optional checkpoint to initialize the model weights from")
    parser.add_argument("--balanced-batches", action="store_true",
                        help="force 50/50 mono/color samples per batch")
    parser.add_argument("--out-dir", type=str, default="runs/color_mix")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mono_splits = json.loads((ROOT / "data" / "splits.json").read_text())
    train_masks = load_masks(mono_splits["train"])
    val_masks = load_masks(mono_splits["val"])
    color_splits = json.loads((ROOT / "data_color" / "splits.json").read_text())
    train_rgb, train_alpha = load_color_icons(color_splits["train"])
    val_rgb, val_alpha = load_color_icons(color_splits["val"])
    n_mono = train_masks.shape[0]
    n_color = train_rgb.shape[0]
    n_train = n_mono + n_color

    model = SmallIconCNN(token_dim=args.token_dim, moe_experts=args.moe_experts,
                         moe_rank=args.moe_rank).to(device)
    if args.init_ckpt:
        init = torch.load(ROOT / args.init_ckpt, map_location=device)
        missing, unexpected = model.load_state_dict(init["model"], strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in init checkpoint: {unexpected[:5]}")
        if missing:
            print(f"new modules initialized: {len(missing)} keys (e.g. {missing[:3]})", flush=True)
        print(f"initialized from {args.init_ckpt} (epoch {init.get('epoch')})", flush=True)
    print(f"device={device} mono_train={n_mono} color_train={n_color} total={n_train} "
          f"mono_val={val_masks.shape[0]} color_val={val_rgb.shape[0]} "
          f"params={count_params(model):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    mono_per_batch = args.batch // 2
    color_per_batch = args.batch - mono_per_batch
    if args.balanced_batches:
        batches_per_epoch = max(1, n_color // color_per_batch)
    else:
        batches_per_epoch = n_train // args.batch
    total_steps = max(1, args.epochs * batches_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    gen = torch.Generator().manual_seed(args.seed)
    history = []
    best_score = -1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.balanced_batches:
            color_pool = torch.randperm(n_color, generator=gen)
            batch_pairs = []
            for step in range(batches_per_epoch):
                mono_idx = torch.randperm(n_mono, generator=gen)[:mono_per_batch]
                color_idx = color_pool[step * color_per_batch:(step + 1) * color_per_batch]
                batch_pairs.append((mono_idx, color_idx))
        else:
            perm = torch.randperm(n_train, generator=gen)
            batch_pairs = []
            for step in range(batches_per_epoch):
                batch = perm[step * args.batch:(step + 1) * args.batch]
                batch_pairs.append((
                    batch[batch < n_mono],
                    batch[batch >= n_mono] - n_mono,
                ))
        losses, gl, ll, cl = [], [], [], []
        t_epoch = time.time()
        for mono_idx, color_idx in batch_pairs:
            bm, bc = len(mono_idx), len(color_idx)

            if bm:
                mono_views, mono_geoms = make_views(
                    train_masks, mono_idx, gen, device, clean_prob=0.25,
                    return_geom=True, color_mode="broad",
                )
            else:
                mono_views, mono_geoms = None, None
            if bc:
                color_views, color_geoms = make_color_views(
                    train_rgb, train_alpha, color_idx, gen, device, clean_prob=0.25,
                    return_geom=True, grayscale_prob=args.color_grayscale_prob,
                )
            else:
                color_views, color_geoms = None, None

            views, geoms = combine_batches(
                mono_views, mono_geoms, color_views, color_geoms, bm, bc
            )
            if args.distractor_prob > 0:
                views = add_random_distractor(
                    views, train_masks, gen, device,
                    prob=args.distractor_prob, color_mode="broad",
                )

            z, tok, gates = model.encode(views, return_gates=True)
            lg = contrastive_from_sim(z @ z.T, args.temp)
            lsim = late_pair_similarities(tok)
            lloss = contrastive_from_sim(lsim, args.late_temp)
            loss = lg + args.late_weight * lloss
            gl.append(float(lg.detach().cpu()))
            ll.append(float(lloss.detach().cpu()))
            if args.moe_experts > 1 and gates is not None and args.moe_lb_weight > 0:
                # coefficient of variation squared of expert usage; 0 = balanced
                usage = gates.mean(dim=0)
                lb = (usage.pow(2).sum() * args.moe_experts - 1.0)
                loss = loss + args.moe_lb_weight * lb
            if args.corr_weight > 0:
                b = views.shape[0] // 2
                corr = token_correspondence_loss(tok[:b], tok[b:], geoms, args.corr_temp)
                loss = loss + args.corr_weight * corr
                cl.append(float(corr.detach().cpu()))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))

        mean_loss = float(sum(losses) / len(losses))
        elapsed = time.time() - t_epoch
        entry = {"epoch": epoch, "loss": mean_loss, "seconds": elapsed}
        msg = (f"epoch {epoch:3d}/{args.epochs} loss {mean_loss:.4f} "
               f"(g {sum(gl)/len(gl):.4f} l {sum(ll)/len(ll):.4f} c {sum(cl)/len(cl):.4f}) "
               f"{elapsed:.1f}s")

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics_m = evaluate_mono(
                model, val_masks, None, device, conds=("sim",), topk=50
            )
            metrics_c = evaluate_color(
                model, val_rgb, val_alpha, device, conds=("sim",), topk=50
            )
            hkey = "hybrid_top50"
            r1_m = metrics_m[hkey]["sim"]["recall@1"]
            r1_c = metrics_c[hkey]["sim"]["recall@1"]
            score = 0.5 * (r1_m + r1_c)
            entry["val_mono"] = metrics_m
            entry["val_color"] = metrics_c
            msg += f" | val mono R@1 {r1_m:.3f} color R@1 {r1_c:.3f} avg {score:.3f}"
            if score > best_score:
                best_score = score
                torch.save({
                    "model": model.state_dict(), "epoch": epoch,
                    "val_metrics": {"mono": metrics_m, "color": metrics_c},
                    "args": vars(args),
                }, out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        history.append(entry)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    torch.save({"model": model.state_dict(), "epoch": args.epochs, "args": vars(args)},
               out_dir / "last.pt")
    print(f"done in {time.time() - t0:.1f}s best_avg={best_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
