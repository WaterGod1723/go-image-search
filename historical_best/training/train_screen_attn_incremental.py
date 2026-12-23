"""Memory-efficient incremental Stage-1 training.

This script deliberately does NOT materialize the full stage-3 feature cache.
It reads screenshots/masks from existing raw datasets with ``mmap=True`` and
extracts features one mini-batch at a time.  Only the attention head (or its
checkpoint, ~1-2 MB) is written to disk.

Two incremental variants can be selected:
  * ``loss_mode=inbatch``: keep the original in-batch InfoNCE objective;
  * ``loss_mode=full``: contrast each query against the whole clean gallery,
    which adds hard negatives from the full training gallery.

``--ui-prob`` additionally mixes views from ``data_ui_4v`` (dense UI screenshots
with distractor icons) into the streaming batches.  ``--diverse-prob`` mixes
on-the-fly screenshots with partial out-of-frame icons, occlusion and varied
layout/scale; these views are rendered per batch and never written to disk.
The encoder stays frozen.
"""

import argparse
import json
import random
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from rl_active import encode_gallery
from diverse_screen_data import IconBank, make_batch
from screen_attn import SpatialAttentionHead
from stage1_utils import load_head, forward_head, evaluate_head
from train_screen_attn import mask_cells
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


def load_mmap(path):
    """Load a raw dataset lazily and verify the (label, variant) layout."""
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    variants = int(d["meta"]["variants"])
    labels = d["labels"].long()
    n_icons = labels.numel() // variants
    expected = torch.arange(n_icons).repeat_interleave(variants)
    if not torch.equal(labels, expected):
        raise ValueError(f"{path}: labels are not in (icon, variant) order")
    return d, variants, n_icons


@torch.no_grad()
def extract_batch(encoder, shots, masks, device, with_stage2=False):
    x = shots.float().div(255.0).to(device)
    f2 = encoder.stage2(encoder.stage1(encoder.stem(x)))
    f3 = encoder.stage3(f2)
    mc = mask_cells(masks).float().to(device)
    if with_stage2:
        return f2.detach(), f3.detach(), mc
    return f3.detach(), mc


@torch.no_grad()
def load_eval_features(encoder, path, device, batch=128, with_stage2=False):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    shots, masks = d["shots"], d["masks"]
    labels = d["labels"].long()
    n = len(labels)
    feats = torch.empty(n, 128, 16, 16, dtype=torch.float16)
    stage2 = (torch.empty(n, 64, 32, 32, dtype=torch.float16)
              if with_stage2 else None)
    mcs = torch.empty(n, 256, dtype=torch.float16)
    for s in range(0, n, batch):
        e = min(n, s + batch)
        x = shots[s:e].float().div(255.0).to(device)
        f2 = encoder.stage2(encoder.stage1(encoder.stem(x)))
        f3 = encoder.stage3(f2)
        feats[s:e] = f3.detach().float().cpu().half()
        if with_stage2:
            stage2[s:e] = f2.detach().float().cpu().half()
        mcs[s:e] = mask_cells(masks[s:e]).float()
    if with_stage2:
        return feats, stage2, mcs, labels
    return feats, mcs, labels


def sample_views(enc, orig, source_prob, icons, gen, device, ui=None,
                 diverse=None, diverse_prob=0.0, rng=None, with_stage2=False):
    """Build one random view per icon from orig/UI/on-the-fly diverse sources."""
    b = len(icons)
    if diverse is not None and diverse_prob > 0:
        use_div = torch.rand(b, generator=gen) < diverse_prob
    else:
        use_div = torch.zeros(b, dtype=torch.bool)
    if ui is not None and source_prob > 0:
        use_ui = (torch.rand(b, generator=gen) < source_prob) & ~use_div
    else:
        use_ui = torch.zeros(b, dtype=torch.bool)
    use_orig = ~(use_div | use_ui)
    f2s, feats, mcs, labels = [], [], [], []
    for name, choose in (("orig", use_orig), ("ui", use_ui),
                         ("diverse", use_div)):
        if not choose.any():
            continue
        sub = icons[choose]
        if name == "diverse":
            if rng is None:
                raise ValueError("diverse source requires a Python RNG")
            images, masks = make_batch(diverse, sub.tolist(), rng)
            extracted = extract_batch(
                enc, images, masks, device, with_stage2=with_stage2)
        else:
            d, variants = orig if name == "orig" else ui
            vi = torch.randint(0, variants, (len(sub),), generator=gen)
            idx = sub * variants + vi
            extracted = extract_batch(
                enc, d["shots"][idx], d["masks"][idx], device,
                with_stage2=with_stage2)
        if with_stage2:
            f2, f, mc = extracted
            f2s.append(f2)
        else:
            f, mc = extracted
        feats.append(f)
        mcs.append(mc)
        labels.append(sub)
    if with_stage2:
        return (torch.cat(f2s), torch.cat(feats), torch.cat(mcs),
                torch.cat(labels))
    return torch.cat(feats), torch.cat(mcs), torch.cat(labels)


def make_views(enc, orig, source_prob, icons, views, gen, device, ui=None,
               diverse=None, diverse_prob=0.0, rng=None, with_stage2=False):
    if views == 1:
        return sample_views(
            enc, orig, source_prob, icons, gen, device, ui,
            diverse=diverse, diverse_prob=diverse_prob, rng=rng,
            with_stage2=with_stage2)
    f2s, fs, ms, ls = [], [], [], []
    for _ in range(views):
        if with_stage2:
            f2, f, mc, l = sample_views(
                enc, orig, source_prob, icons, gen, device, ui,
                diverse=diverse, diverse_prob=diverse_prob, rng=rng,
                with_stage2=True)
            f2s.append(f2)
        else:
            f, mc, l = sample_views(
                enc, orig, source_prob, icons, gen, device, ui,
                diverse=diverse, diverse_prob=diverse_prob, rng=rng)
        fs.append(f)
        ms.append(mc)
        ls.append(l)
    if with_stage2:
        return (torch.cat(f2s), torch.cat(fs), torch.cat(ms),
                torch.cat(ls))
    return torch.cat(fs), torch.cat(ms), torch.cat(ls)


def evaluate_split(head, feats, mcs, labels, gallery, device, stage2=None):
    return evaluate_head(head, feats, mcs, labels, gallery, device,
                         stage2=stage2)


def evaluate_pack(head, data, gallery, device):
    if len(data) == 4:
        feats, stage2, mcs, labels = data
        return evaluate_head(head, feats, mcs, labels, gallery, device,
                             stage2=stage2)
    feats, mcs, labels = data
    return evaluate_head(head, feats, mcs, labels, gallery, device)


def selection_score(orig_v, ui_v, stress_v=None):
    if stress_v is None:
        return (0.5 * (orig_v["top1"] + ui_v["top1"])
                + 0.1 * (orig_v["top5"] + ui_v["top5"]))
    return ((orig_v["top1"] + ui_v["top1"] + stress_v["top1"]) / 3.0
            + 0.2 * (orig_v["top5"] + ui_v["top5"]
                     + stress_v["top5"]) / 3.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orig-data", default="data_rl_pos_8v")
    p.add_argument("--ui-data", default="data_ui_4v")
    p.add_argument("--encoder-ckpt",
                   default="runs/screen_attn_finetune_pos_8v/encoder_best.pt")
    p.add_argument("--init-head",
                   default="runs/screen_attn_multihead/heads4_best.pt")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--loss-mode", choices=["inbatch", "full"], default="full")
    p.add_argument("--ui-prob", type=float, default=0.0)
    p.add_argument("--diverse-prob", type=float, default=0.0,
                   help="fraction of views rendered on the fly with diverse "
                        "edge/occlusion/layout transformations")
    p.add_argument("--stress-data", default="data_diverse_stress")
    p.add_argument("--multiscale", action="store_true",
                   help="add a stage-2 (32x32) attention/feature branch")
    p.add_argument("--views-per-icon", type=int, default=1)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=0.1)
    p.add_argument("--mask-weight", type=float, default=0.1)
    p.add_argument("--div-weight", type=float, default=0.01)
    p.add_argument("--aux-lr-scale", type=float, default=1.0,
                   help="LR multiplier for new multi-scale branch parameters")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--max-batches", type=int, default=0,
                   help="Smoke-test limit; 0 means full epoch")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} out={out_dir} loss={args.loss_mode} "
          f"ui_prob={args.ui_prob} diverse_prob={args.diverse_prob} "
          f"lr={args.lr} epochs={args.epochs}", flush=True)

    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    enc.eval()
    for q in enc.parameters():
        q.requires_grad_(False)
    print("device", device, "encoder frozen", flush=True)

    head, st = load_head(
        ROOT / args.init_head, device, multiscale=args.multiscale)
    num_heads = int(st.get("num_heads", 4))
    use_ms = getattr(head, "needs_stage2", False)
    print(f"init head={args.init_head} heads={num_heads} "
          f"multiscale={use_ms}", flush=True)

    # Small gallery vectors only; no large feature caches.
    gals = {}
    for split in ("train", "val", "test"):
        gals[split] = encode_gallery(enc, load_gallery_images(split), device)
    print("gallery sizes", tuple(gals["train"].shape),
          tuple(gals["val"].shape), tuple(gals["test"].shape), flush=True)

    val_orig = load_eval_features(enc, ROOT / args.orig_data / "val.pt", device, with_stage2=use_ms)
    val_ui = load_eval_features(enc, ROOT / args.ui_data / "val.pt", device, with_stage2=use_ms)
    base_vo = evaluate_pack(head, val_orig, gals["val"], device)
    base_vu = evaluate_pack(head, val_ui, gals["val"], device)
    print("baseline val orig", base_vo, flush=True)
    print("baseline val ui", base_vu, flush=True)
    base = {"val_orig": base_vo, "val_ui": base_vu}

    stress_val = None
    if (ROOT / args.stress_data / "val.pt").exists():
        stress_val = load_eval_features(
            enc, ROOT / args.stress_data / "val.pt", device,
            with_stage2=use_ms)
        base_vs = evaluate_pack(head, stress_val, gals["val"], device)
        print("baseline val diverse-stress", base_vs, flush=True)
        base["val_stress"] = base_vs

    if args.eval_only:
        test_orig = load_eval_features(enc, ROOT / args.orig_data / "test.pt", device, with_stage2=use_ms)
        test_ui = load_eval_features(enc, ROOT / args.ui_data / "test.pt", device, with_stage2=use_ms)
        base["test_orig"] = evaluate_pack(head, test_orig, gals["test"], device)
        base["test_ui"] = evaluate_pack(head, test_ui, gals["test"], device)
        print("baseline test orig", base["test_orig"], flush=True)
        print("baseline test ui", base["test_ui"], flush=True)
        if (ROOT / args.stress_data / "test.pt").exists():
            test_stress = load_eval_features(
                enc, ROOT / args.stress_data / "test.pt", device,
                with_stage2=use_ms)
            base["test_stress"] = evaluate_pack(
                head, test_stress, gals["test"], device)
            print("baseline test diverse-stress", base["test_stress"], flush=True)
        (out_dir / "eval.json").write_text(
            json.dumps({"args": vars(args), "baseline": base},
                       ensure_ascii=False, indent=2))
        print("saved", out_dir / "eval.json", flush=True)
        return

    orig_train, orig_variants, n_icons = load_mmap(
        ROOT / args.orig_data / "train.pt")
    ui_train = None
    if args.ui_prob > 0:
        ui_train, ui_variants, n_ui = load_mmap(
            ROOT / args.ui_data / "train.pt")
        if n_ui != n_icons:
            raise ValueError(f"icon count mismatch: {n_ui} vs {n_icons}")
        ui_train = (ui_train, ui_variants)
    else:
        ui_variants = 0
    orig = (orig_train, orig_variants)
    diverse_bank, diverse_rng = None, None
    if args.diverse_prob > 0:
        diverse_bank = IconBank("train")
        if len(diverse_bank) != n_icons:
            raise ValueError(f"icon count mismatch: {len(diverse_bank)} vs {n_icons}")
        diverse_rng = random.Random(args.seed + 12345)
    print(f"train icons={n_icons} orig_variants={orig_variants} "
          f"ui_variants={ui_variants} diverse={diverse_bank is not None}",
          flush=True)

    if use_ms and args.aux_lr_scale != 1.0:
        base_params = [p for n, p in head.named_parameters()
                       if n.startswith("base.")]
        aux_params = [p for n, p in head.named_parameters()
                      if not n.startswith("base.")]
        optim = torch.optim.AdamW(
            [{"params": base_params, "lr": args.lr},
             {"params": aux_params, "lr": args.lr * args.aux_lr_scale}],
            weight_decay=args.wd)
    else:
        optim = torch.optim.AdamW(head.parameters(), lr=args.lr,
                                  weight_decay=args.wd)
    steps = (n_icons + args.batch - 1) // args.batch
    if args.max_batches:
        steps = min(steps, args.max_batches)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=max(1, args.epochs * steps), eta_min=1e-5)
    gen = torch.Generator().manual_seed(args.seed)
    best = -1.0
    best_epoch = -1
    best_val = None
    best_state = None
    history = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(n_icons, generator=gen)
        total, cnt = 0.0, 0
        t0 = time.time()
        for bi, s in enumerate(range(0, n_icons, args.batch)):
            if args.max_batches and bi >= args.max_batches:
                break
            icons = perm[s:s + args.batch]
            if use_ms:
                f2, f3, mc, labels = make_views(
                    enc, orig, args.ui_prob, icons, args.views_per_icon,
                    gen, device, ui=ui_train, diverse=diverse_bank,
                    diverse_prob=args.diverse_prob, rng=diverse_rng,
                    with_stage2=True)
                z, attn, heads = forward_head(
                    head, f2, f3, return_heads=True)
            else:
                f3, mc, labels = make_views(
                    enc, orig, args.ui_prob, icons, args.views_per_icon,
                    gen, device, ui=ui_train, diverse=diverse_bank,
                    diverse_prob=args.diverse_prob, rng=diverse_rng)
                z, attn, heads = forward_head(
                    head, None, f3, return_heads=True)
            labels_dev = labels.to(device)
            if args.loss_mode == "full":
                logits = z @ gals["train"].to(device).T / args.temp
                target = labels_dev
            else:
                # In-batch objective: each unique icon is a class.
                logits = z @ gals["train"][icons].to(device).T / args.temp
                pos = {int(v): i for i, v in enumerate(icons.tolist())}
                target = torch.tensor(
                    [pos[int(v)] for v in labels.tolist()], device=device)
            ce = F.cross_entropy(logits, target)
            mt = mc / mc.sum(dim=1, keepdim=True).clamp_min(1e-6)
            at_loss = -(mt[:, None, :] *
                        heads.clamp_min(1e-8).log()).sum(-1).mean()
            gram = torch.bmm(heads, heads.transpose(1, 2))
            off = 1.0 - torch.eye(num_heads, device=device,
                                  dtype=heads.dtype)[None]
            div = ((gram * off) ** 2).sum(dim=(1, 2)).mean() / max(
                num_heads * (num_heads - 1), 1)
            loss = ce + args.mask_weight * at_loss + args.div_weight * div
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optim.step()
            sched.step()
            total += float(loss.detach().cpu()) * len(labels)
            cnt += len(labels)
            if device.type == "mps" and (bi + 1) % 8 == 0:
                torch.mps.empty_cache()
        vo = evaluate_pack(head, val_orig, gals["val"], device)
        vu = evaluate_pack(head, val_ui, gals["val"], device)
        vs = (evaluate_pack(head, stress_val, gals["val"], device)
              if stress_val is not None else None)
        score = selection_score(vo, vu, vs)
        msg = (f"ep {ep:2d}/{args.epochs} loss={total / max(cnt, 1):.4f} "
               f"orig_val={vo['top1']:.4f}/{vo['top5']:.4f} "
               f"ui_val={vu['top1']:.4f}/{vu['top5']:.4f} ")
        if vs is not None:
            msg += f"stress_val={vs['top1']:.4f}/{vs['top5']:.4f} "
        if use_ms:
            msg += (f"zg={float(head.z_gate.detach().cpu()):.3f} "
                    f"ag={float(head.attn_gate.detach().cpu()):.3f} ")
        msg += (f"orig_mask={vo['att_in_mask']:.4f} "
                f"ui_mask={vu['att_in_mask']:.4f} "
                f"score={score:.4f} time={time.time() - t0:.1f}s")
        if score > best:
            best, best_epoch = score, ep
            best_val = {"orig": vo, "ui": vu, "stress": vs}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in head.state_dict().items()}
            msg += " *"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": total / max(cnt, 1),
                        "orig_val": vo, "ui_val": vu, "stress_val": vs})
        if device.type == "mps":
            torch.mps.empty_cache()

    assert best_state is not None
    head.load_state_dict(best_state)
    test_orig = load_eval_features(enc, ROOT / args.orig_data / "test.pt", device, with_stage2=use_ms)
    test_ui = load_eval_features(enc, ROOT / args.ui_data / "test.pt", device, with_stage2=use_ms)
    to = evaluate_pack(head, test_orig, gals["test"], device)
    tu = evaluate_pack(head, test_ui, gals["test"], device)
    ts = None
    if (ROOT / args.stress_data / "test.pt").exists():
        test_stress = load_eval_features(
            enc, ROOT / args.stress_data / "test.pt", device,
            with_stage2=use_ms)
        ts = evaluate_pack(head, test_stress, gals["test"], device)
    torch.save({
        "model": best_state, "pool": "attn", "num_heads": num_heads,
        "multiscale": use_ms,
        "moe_experts": st.get("moe_experts", 0),
        "moe_topk": st.get("moe_topk", 2),
        "moe_hidden": st.get("moe_hidden", 64),
        "best_epoch": best_epoch, "val": best_val,
        "args": vars(args),
    }, out_dir / "heads_best.pt")
    disk_mb = sum(p.stat().st_size for p in out_dir.glob("*")
                  if p.is_file()) / 1024 / 1024
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    out = {
        "args": vars(args), "baseline": base, "best_epoch": best_epoch,
        "val": best_val, "test_orig": to, "test_ui": tu,
        "test_stress": ts,
        "history": history,
        "resource": {"peak_rss_mb": rss_mb,
                     "elapsed_s": time.time() - t_start,
                     "output_disk_mb": disk_mb,
                     "feature_cache_written": False},
    }
    (out_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False,
                                                 indent=2))
    print(f"best epoch={best_epoch} orig_test={to}", flush=True)
    print(f"best epoch={best_epoch} ui_test={tu}", flush=True)
    if ts is not None:
        print(f"best epoch={best_epoch} stress_test={ts}", flush=True)
    print(f"peak_rss_mb={rss_mb:.0f} elapsed={time.time() - t_start:.1f}s "
          f"output_disk_mb={disk_mb:.1f}", flush=True)
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
