"""Train multi-vector late-interaction model (global InfoNCE + MaxSim InfoNCE).

Also supports --no-late to train a global-only ablation with the same distractor
augmentation, so the benefit of late interaction can be isolated.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from augment import add_random_distractor, make_views
from evaluate import load_masks
from evaluate_mv import evaluate
from model import SmallIconCNN, count_params

ROOT = Path(__file__).resolve().parent


def contrastive_from_sim(sim, temperature, mask_diag=True):
    n = sim.shape[0]
    b = n // 2
    logits = sim / temperature
    if mask_diag:
        logits = logits.masked_fill(torch.eye(n, device=sim.device, dtype=torch.bool), float("-inf"))
    labels = torch.cat([torch.arange(b, n), torch.arange(0, b)]).to(sim.device)
    return F.cross_entropy(logits, labels)


@torch.no_grad()
def late_pair_similarities(tok, chunk=64):
    """all-pairs MaxSim for [N,M,D] normalized tokens -> [N,N]."""
    n, m, d = tok.shape
    flat = tok.reshape(n * m, d)
    outs = []
    for s in range(0, n, chunk):
        q = tok[s:s + chunk]
        c = q.shape[0]
        sim = (q.reshape(c * m, d) @ flat.T).reshape(c, m, n, m)
        outs.append(sim.max(dim=-1).values.mean(dim=1))
    return torch.cat(outs, 0)


def token_correspondence_loss(tok0, tok1, geoms, temperature=0.1):
    """Token-level contrastive loss using exact synthetic correspondences.

    For each 4x4 token center in view0, map it through the known transforms into
    view1 and take the view1 token whose grid cell contains the mapped point as
    the positive key (no differentiable grid_sample needed, so it runs natively
    on MPS).  Other icons' tokens are negatives; same-icon non-positive tokens
    are also masked.
    """
    b, m, d = tok0.shape
    side = int(round(m ** 0.5))
    assert side * side == m, f"expected square token grid, got M={m}"
    device = tok0.device
    coords = torch.linspace(-1 + 1 / side, 1 - 1 / side, side, device=device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx = gx.reshape(1, m)
    gy = gy.reshape(1, m)

    c0, s0, sc0, tx0, ty0 = geoms[0]
    dx = gx - tx0[:, None]
    dy = gy - ty0[:, None]
    qx = (c0[:, None] * dx + s0[:, None] * dy) / sc0[:, None]
    qy = (-s0[:, None] * dx + c0[:, None] * dy) / sc0[:, None]
    c1, s1, sc1, tx1, ty1 = geoms[1]
    p1x = sc1[:, None] * (c1[:, None] * qx - s1[:, None] * qy) + tx1[:, None]
    p1y = sc1[:, None] * (s1[:, None] * qx + c1[:, None] * qy) + ty1[:, None]

    valid = (p1x >= -1.0) & (p1x <= 1.0) & (p1y >= -1.0) & (p1y <= 1.0)
    ix = torch.floor((p1x.clamp(-1, 1 - 1e-5) + 1.0) * side / 2.0).clamp(0, side - 1).long()
    iy = torch.floor((p1y.clamp(-1, 1 - 1e-5) + 1.0) * side / 2.0).clamp(0, side - 1).long()
    target = iy * side + ix  # [B,M] token index in view1

    q = tok0.reshape(b * m, d)
    k = tok1.reshape(b * m, d)
    logits = (q @ k.T) / temperature
    icon_ids = torch.arange(b, device=device).repeat_interleave(m)
    target_flat = target.reshape(-1)
    query_icon = icon_ids
    key_icon = icon_ids  # keys ordered the same way as view1 icons
    same_icon = query_icon[:, None] == key_icon[None, :]
    allowed = torch.zeros(b * m, b * m, dtype=torch.bool, device=device)
    allowed[torch.arange(b * m, device=device), icon_ids * m + target_flat] = True
    logits = logits.masked_fill(same_icon & ~allowed, float("-inf"))
    valid_flat = valid.reshape(-1)
    if valid_flat.sum() == 0:
        return tok0.sum() * 0.0
    labels = icon_ids * m + target_flat
    return F.cross_entropy(logits[valid_flat], labels[valid_flat])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--late-temp", type=float, default=0.07)
    parser.add_argument("--late-weight", type=float, default=1.0)
    parser.add_argument("--corr-weight", type=float, default=1.0)
    parser.add_argument("--corr-temp", type=float, default=0.1)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--distractor-prob", type=float, default=0.4)
    parser.add_argument("--color-mode", type=str, default="palette",
                        choices=["palette", "broad"],
                        help="palette = original 8x8 light/dark palette; broad = arbitrary/dark/light/gray colors")
    parser.add_argument("--no-late", action="store_true", help="global-only ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--init-ckpt", type=str, default=None,
                        help="optional checkpoint to initialize the model weights from")
    parser.add_argument("--out-dir", type=str, default="runs/late_cnn")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    train_masks = load_masks(splits["train"])
    val_masks = load_masks(splits["val"])
    n_train = train_masks.shape[0]
    use_late = not args.no_late

    model = SmallIconCNN(token_dim=args.token_dim if use_late else None).to(device)
    if args.init_ckpt:
        init = torch.load(ROOT / args.init_ckpt, map_location=device)
        model.load_state_dict(init["model"])
        print(f"initialized from {args.init_ckpt} (epoch {init.get('epoch')})", flush=True)
    print(f"device={device} mode={'late' if use_late else 'global'} train={n_train} "
          f"val={val_masks.shape[0]} params={count_params(model):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    batches_per_epoch = n_train // args.batch
    total_steps = max(1, args.epochs * batches_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    gen = torch.Generator().manual_seed(args.seed)
    history = []
    best_score = -1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        losses, gl, ll, cl = [], [], [], []
        t_epoch = time.time()
        for step in range(batches_per_epoch):
            idx = perm[step * args.batch:(step + 1) * args.batch]
            views, geoms = make_views(
                train_masks, idx, gen, device, clean_prob=0.25, return_geom=True,
                color_mode=args.color_mode,
            )
            if args.distractor_prob > 0:
                views = add_random_distractor(
                    views, train_masks, gen, device, prob=args.distractor_prob,
                    color_mode=args.color_mode,
                )
            if use_late:
                z, tok = model.encode(views)
                lg = contrastive_from_sim(z @ z.T, args.temp)
                lsim = late_pair_similarities(tok)
                lloss = contrastive_from_sim(lsim, args.late_temp)
                loss = lg + args.late_weight * lloss
                gl.append(float(lg.detach().cpu()))
                ll.append(float(lloss.detach().cpu()))
                if args.corr_weight > 0:
                    b = views.shape[0] // 2
                    corr = token_correspondence_loss(tok[:b], tok[b:], geoms, args.corr_temp)
                    loss = loss + args.corr_weight * corr
                    cl.append(float(corr.detach().cpu()))
            else:
                z = model(views)
                loss = contrastive_from_sim(z @ z.T, args.temp)
                lg = loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(sum(losses) / len(losses))
        elapsed = time.time() - t_epoch
        entry = {"epoch": epoch, "loss": mean_loss, "seconds": elapsed}
        msg = f"epoch {epoch:3d}/{args.epochs} loss {mean_loss:.4f}"
        if use_late:
            msg += f" (g {sum(gl)/len(gl):.4f} l {sum(ll)/len(ll):.4f}"
            if cl:
                msg += f" c {sum(cl)/len(cl):.4f}"
            msg += ")"
        msg += f" {elapsed:.1f}s"

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, val_masks, None, device, conds=("sim",), topk=50)
            # val here has no distractors (faster); model selection on sim R@1, late/hybrid
            key = "late" if use_late else "global"
            r1 = metrics[key]["sim"]["recall@1"]
            hkey = "hybrid_top50"
            h1 = metrics[hkey]["sim"]["recall@1"] if use_late else r1
            score = 0.5 * r1 + 0.5 * h1
            entry["val"] = metrics
            msg += f" | val {key} R@1 {r1:.3f} hybrid R@1 {h1:.3f}"
            if score > best_score:
                best_score = score
                torch.save({
                    "model": model.state_dict(), "epoch": epoch,
                    "val_metrics": metrics, "args": vars(args),
                }, out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        history.append(entry)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    torch.save({"model": model.state_dict(), "epoch": args.epochs, "args": vars(args)}, out_dir / "last.pt")
    print(f"done in {time.time() - t0:.1f}s best_avg={best_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
