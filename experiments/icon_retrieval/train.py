"""Train the small icon CNN with synthetic-view InfoNCE contrastive learning."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from augment import make_views
from evaluate import evaluate_model, load_masks
from model import SmallIconCNN, count_params

ROOT = Path(__file__).resolve().parent


def info_nce(z, temperature=0.1):
    n = z.shape[0]
    b = n // 2
    sim = z @ z.T / temperature
    sim = sim.masked_fill(torch.eye(n, device=z.device, dtype=torch.bool), float("-inf"))
    labels = torch.cat([torch.arange(b, n), torch.arange(0, b)]).to(z.device)
    return F.cross_entropy(sim, labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default="runs/small_cnn")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    train_masks = load_masks(splits["train"])
    val_masks = load_masks(splits["val"])
    n_train = train_masks.shape[0]

    model = SmallIconCNN().to(device)
    print(f"device={device} train={n_train} val={val_masks.shape[0]} params={count_params(model):,}")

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
        losses = []
        t_epoch = time.time()
        for step in range(batches_per_epoch):
            idx = perm[step * args.batch:(step + 1) * args.batch]
            views = make_views(train_masks, idx, gen, device, clean_prob=0.25)
            z = model(views)
            loss = info_nce(z, temperature=args.temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(sum(losses) / len(losses))
        elapsed = time.time() - t_epoch
        msg = f"epoch {epoch:3d}/{args.epochs} loss {mean_loss:.4f} time {elapsed:.1f}s"
        entry = {"epoch": epoch, "loss": mean_loss, "seconds": elapsed}

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate_model(model, val_masks, device, seed=123, conds=("rot", "sim"))
            proj = metrics["proj"]
            score = proj["sim"]["recall@1"]
            entry["val"] = metrics
            msg += (f" | val rot R@1 {proj['rot']['recall@1']:.3f}"
                    f" sim R@1 {proj['sim']['recall@1']:.3f}"
                    f" sim R@5 {proj['sim']['recall@5']:.3f}"
                    f" sim MRR {proj['sim']['mrr']:.3f}")
            if score > best_score:
                best_score = score
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": metrics,
                    "args": vars(args),
                }, out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        history.append(entry)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    torch.save({"model": model.state_dict(), "epoch": args.epochs, "args": vars(args)},
               out_dir / "last.pt")
    print(f"done in {time.time() - t0:.1f}s best_val_sim_recall@1={best_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
