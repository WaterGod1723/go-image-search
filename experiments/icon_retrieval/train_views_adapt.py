"""Continue the view model with encoder adaptation and part-to-full retrieval.

Starts from an existing frozen-encoder view checkpoint and tests whether
unfreezing the shared icon encoder, plus a partial-to-full contrastive target,
fixes the local-query bottleneck.  Full gallery icons are encoded by the same
encoder inside each training step, so no stale frozen gallery cache is used.

Variants are selected on validation only; test is evaluated once at the end.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from evaluate import load_masks
from evaluate_color import load_color_icons
from query_pipeline import gallery_images
from train_views import load_split
from train_views_maxsim import eval_model, fmt, maxsim_pair
from view_arch import ViewLocalModel, diversity_penalty

ROOT = Path(__file__).resolve().parent


def load_gallery_images(split):
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    return gallery_images(load_masks(mono[split]),
                          *load_color_icons(color[split]))


@torch.no_grad()
def encode_gallery(encoder, images, device, chunk=128):
    encoder.eval()
    zs, toks = [], []
    for s in range(0, images.shape[0], chunk):
        x = images[s:s + chunk].to(device)
        z, tok = encoder.encode(x)
        zs.append(F.normalize(z, dim=-1).cpu())
        toks.append(tok.cpu())
    return torch.cat(zs, 0), torch.cat(toks, 0)


def set_encoder_trainable(encoder, mode):
    for p in encoder.parameters():
        p.requires_grad_(False)
    if mode == "none":
        return 0
    prefixes = ("stage4.", "projector.", "token_proj.", "pool.")
    n = 0
    for name, p in encoder.named_parameters():
        if mode == "all" or name.startswith(prefixes):
            p.requires_grad_(True)
            n += p.numel()
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unfreeze", choices=["none", "last", "all"], default="last")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4,
                        help="learning rate for proposer/set encoder")
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--temp", type=float, default=0.10)
    parser.add_argument("--tau-view", type=float, default=0.10)
    parser.add_argument("--div-weight", type=float, default=0.5)
    parser.add_argument("--global-weight", type=float, default=0.5)
    parser.add_argument("--part-weight", type=float, default=1.0)
    parser.add_argument("--full2part-weight", type=float, default=0.5)
    parser.add_argument("--local-prob", type=float, default=1.0 / 3.0,
                        help="sampling probability of the local variant")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--init",
                        default="runs/view_arch2/learned_maxsim/best.pt")
    parser.add_argument("--encoder-ckpt",
                        default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()
    if not args.out_dir:
        args.out_dir = f"runs/view_arch3/adapt_{args.unfreeze}"
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    train_gal = load_gallery_images("train")
    val_gal = load_gallery_images("val")
    test_gal = load_gallery_images("test")
    print(f"galleries train={train_gal.shape} val={val_gal.shape} "
          f"test={test_gal.shape}", flush=True)

    model = ViewLocalModel(encoder, k=4, use_proposer=True,
                           use_attention=True).to(device)
    ckpt = torch.load(ROOT / args.init, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"init {args.init}: epoch={ckpt.get('epoch')} missing={len(missing)} "
          f"unexpected={len(unexpected)}", flush=True)
    n_enc = set_encoder_trainable(model.encoder, args.unfreeze)
    print(f"unfreeze={args.unfreeze} encoder_trainable={n_enc:,}", flush=True)

    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith("encoder.")]
    enc_params = [p for n, p in model.named_parameters()
                  if p.requires_grad and n.startswith("encoder.")]
    groups = [{"params": head_params, "lr": args.lr}]
    if enc_params:
        groups.append({"params": enc_params, "lr": args.encoder_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    n_icons = int(train["meta"]["mono"] + train["meta"]["color"])
    n_variants = int(train["meta"]["variants"])
    steps = (n_icons + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * steps, eta_min=1e-5)

    # Variant probabilities: clean, occluded, local.
    probs = torch.tensor([(1.0 - args.local_prob) / 2.0,
                          (1.0 - args.local_prob) / 2.0,
                          args.local_prob], dtype=torch.float32)
    best = -1.0
    results = {"args": vars(args), "n_train_icons": n_icons,
               "encoder_trainable_params": int(n_enc),
               "head_trainable_params": int(sum(p.numel() for p in head_params))}

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_icons)
        total, total_pf, total_fp, total_g, n = 0.0, 0.0, 0.0, 0.0, 0
        t0 = time.time()
        for s in range(0, n_icons, args.batch):
            labels = order[s:s + args.batch]
            variants = torch.multinomial(probs, len(labels), replacement=True)
            idx = labels * n_variants + variants
            x = train["shots"][idx].float().div(255).to(device)
            full = train_gal[labels].to(device)
            pooled, _, qtok, boxes = model.encode(x)
            fz, ftok = model.encoder.encode(full)
            fz = F.normalize(fz, dim=-1)
            score = maxsim_pair(qtok, ftok, args.temp, args.tau_view)
            target = torch.arange(len(labels), device=device)
            loss_pf = F.cross_entropy(score / args.temp, target)
            loss = args.part_weight * loss_pf
            loss_fp = torch.tensor(0.0, device=device)
            if args.full2part_weight > 0:
                loss_fp = F.cross_entropy(score.T / args.temp, target)
                loss = loss + args.full2part_weight * loss_fp
            loss_g = torch.tensor(0.0, device=device)
            if args.global_weight > 0:
                glogits = pooled @ fz.T / args.temp
                loss_g = F.cross_entropy(glogits, target)
                loss = loss + args.global_weight * loss_g
            loss = loss + args.div_weight * diversity_penalty(boxes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if device.type == "mps":
                torch.mps.empty_cache()
            total += float(loss.detach().cpu())
            total_pf += float(loss_pf.detach().cpu())
            total_fp += float(loss_fp.detach().cpu())
            total_g += float(loss_g.detach().cpu())
            n += 1

        msg = (f"epoch {epoch:2d}/{args.epochs} loss {total/max(1,n):.4f} "
               f"(pf {total_pf/max(1,n):.4f} fp {total_fp/max(1,n):.4f} "
               f"g {total_g/max(1,n):.4f}) {time.time()-t0:.1f}s")
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            val_gz, val_gtok = encode_gallery(model.encoder, val_gal, device)
            rp, rm, _ = eval_model(model, val, val_gz, val_gtok, None, device,
                                   tau=args.temp, tau_view=args.tau_view)
            msg += " | pool " + fmt(rp) + " | maxsim " + fmt(rm)
            score = rm["all"]["top1"] + 0.2 * rm["all"]["top5"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "metrics": {"pool": rp, "maxsim": rm},
                            "args": vars(args)}, out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

    best_ckpt = torch.load(out_dir / "best.pt", map_location=device,
                           weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    results["best_epoch"] = best_ckpt["epoch"]
    results["val"] = best_ckpt["metrics"]
    test_gz, test_gtok = encode_gallery(model.encoder, test_gal, device)
    rp, rm, _ = eval_model(model, test, test_gz, test_gtok, None, device,
                           tau=args.temp, tau_view=args.tau_view)
    results["test"] = {"pool": rp, "maxsim": rm}
    print("test pool", fmt(rp), "maxsim", fmt(rm), flush=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", out_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
