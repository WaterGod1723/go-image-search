"""Train/evaluate the learned local-view architecture.

Variants:
  whole          : whole screenshot resized to 64x64 -> frozen encoder
  fixed_mean     : fixed 2x2 crops -> frozen encoder -> mean of view embeddings
  fixed_attn     : fixed 2x2 crops -> frozen encoder -> tiny set transformer
  learned_mean   : learned K crops -> frozen encoder -> mean
  learned_attn   : learned K crops -> frozen encoder -> tiny set transformer

The encoder is always frozen; only the view proposer and the tiny set
transformer are trained.  Checkpoint selection uses validation only; test is
evaluated once at the end.  Data comes from the public train/val/test icon
splits (never the user's screenshots).
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from arch_common import encode_images, load_encoder, topk_metrics
from evaluate import load_masks
from evaluate_color import load_color_icons
from query_pipeline import gallery_images
from view_arch import SetEncoder, ViewSetModel, _default_boxes, diversity_penalty

ROOT = Path(__file__).resolve().parent


def load_split(name):
    d = torch.load(ROOT / "data_views" / f"{name}.pt", map_location="cpu",
                   weights_only=False)
    return d


def build_gallery(split, encoder, device):
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    g = gallery_images(load_masks(mono[split]),
                       *load_color_icons(color[split]))
    gz, gtok = encode_images(encoder, g, device)
    return gz, gtok, len(mono[split])


@torch.no_grad()
def encode_whole(encoder, shots, device, chunk=256):
    outs = []
    for s in range(0, shots.shape[0], chunk):
        x = shots[s:s + chunk].float().div(255).to(device)
        x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
        z, _ = encoder.encode(x)
        outs.append(z.cpu())
    return torch.cat(outs, 0)


@torch.no_grad()
def precompute_fixed_views(encoder, shots, device, k=4, chunk=256):
    boxes = torch.tensor(_default_boxes(k), dtype=torch.float32)[None]
    outs = []
    for s in range(0, shots.shape[0], chunk):
        x = shots[s:s + chunk].float().div(255).to(device)
        b = x.shape[0]
        boxes_b = boxes.expand(b, -1, -1).to(device)
        from view_arch import render_views
        views = render_views(x, boxes_b, 64)
        z, _ = encoder.encode(views.reshape(b * k, 3, 64, 64))
        outs.append(z.view(b, k, -1).cpu())
    return torch.cat(outs, 0)


def eval_pooled(pooled, labels, gallery_z, variants, domains, n_mono):
    sim = pooled @ gallery_z.T
    orders = sim.argsort(dim=1, descending=True)
    res = {"all": topk_metrics(orders, labels)}
    for name, val in (("mono", 0), ("color", 1)):
        m = domains == val
        if m.any():
            res[name] = topk_metrics(orders[m], labels[m])
    for name, val in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = variants == val
        if m.any():
            res[name] = topk_metrics(orders[m], labels[m])
    return res


def metrics_text(res):
    parts = [f"all {res['all']['top1']:.3f}/{res['all']['top5']:.3f}"]
    for k in ("clean", "occluded", "local"):
        if k in res:
            parts.append(f"{k} {res[k]['top1']:.3f}/{res[k]['top5']:.3f}")
    return " | ".join(parts)


def train_set_encoder(model, train_views, train_labels, gallery_z, val_data,
                      val_gallery, device, args):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * max(1, (len(train_views) + args.batch - 1) // args.batch),
        eta_min=1e-5)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(train_views))
        total, n = 0.0, 0
        t0 = time.time()
        for s in range(0, len(train_views), args.batch):
            idx = perm[s:s + args.batch]
            z = train_views[idx].to(device)
            y = train_labels[idx].to(device)
            cls, _ = model(z)
            pooled = F.normalize(cls, dim=-1)
            logits = pooled @ gallery_z.to(device).T / args.temp
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach().cpu())
            n += 1
        msg = f"epoch {epoch:2d}/{args.epochs} loss {total/max(1,n):.4f} {time.time()-t0:.1f}s"
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                pooled = []
                for s in range(0, val_data["views"].shape[0], 512):
                    z = val_data["views"][s:s + 512].to(device)
                    cls, _ = model(z)
                    pooled.append(F.normalize(cls, dim=-1).cpu())
                pooled = torch.cat(pooled, 0)
            res = eval_pooled(pooled, val_data["labels"], val_gallery,
                              val_data["variants"], val_data["domains"],
                              val_data["n_mono"])
            msg += " | " + metrics_text(res)
            score = res["all"]["top1"] + 0.2 * res["all"]["top5"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "metrics": res, "args": vars(args)},
                           ROOT / args.out_dir / "best.pt")
                msg += " *saved*"
        print(msg, flush=True)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True,
                        choices=["whole", "fixed_mean", "fixed_attn",
                                 "learned_mean", "learned_attn"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=0.07)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--div-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--out-dir", default="runs/view_arch")
    parser.add_argument("--partition", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = str(Path(args.out_dir) / args.variant)

    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    train_gz, _, _ = build_gallery("train", encoder, device)
    val_gz, _, val_n_mono = build_gallery("val", encoder, device)
    test_gz, _, test_n_mono = build_gallery("test", encoder, device)

    results = {"variant": args.variant, "train_queries": int(train["shots"].shape[0]),
               "val_queries": int(val["shots"].shape[0]),
               "test_queries": int(test["shots"].shape[0]),
               "train_icons": int(train_gz.shape[0]), "val_icons": int(val_gz.shape[0]),
               "test_icons": int(test_gz.shape[0])}

    if args.variant == "whole":
        for name, d, gz, nm in (("val", val, val_gz, val_n_mono),
                                ("test", test, test_gz, test_n_mono)):
            p = encode_whole(encoder, d["shots"], device)
            res = eval_pooled(p, d["labels"], gz, d["variants"], d["domains"], nm)
            results[name] = res
            print(name, metrics_text(res), flush=True)
    elif args.variant in ("fixed_mean", "fixed_attn"):
        cache = ROOT / "runs" / "view_arch" / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        views = {}
        for name, d in (("train", train), ("val", val), ("test", test)):
            p = cache / f"fixed_{name}.pt"
            if p.exists():
                v = torch.load(p, map_location="cpu", weights_only=True)
            else:
                v = precompute_fixed_views(encoder, d["shots"], device)
                torch.save(v, p)
            views[name] = v
        if args.variant == "fixed_mean":
            for name, d, gz, nm in (("val", val, val_gz, val_n_mono),
                                    ("test", test, test_gz, test_n_mono)):
                p = F.normalize(views[name].mean(dim=1), dim=-1)
                res = eval_pooled(p, d["labels"], gz, d["variants"], d["domains"], nm)
                results[name] = res
                print(name, metrics_text(res), flush=True)
        else:
            model = SetEncoder(dim=128, k=4).to(device)
            val_data = {"views": views["val"], "labels": val["labels"],
                        "variants": val["variants"], "domains": val["domains"],
                        "n_mono": val_n_mono}
            train_set_encoder(model, views["train"], train["labels"], train_gz,
                              val_data, val_gz, device, args)
            ckpt = torch.load(out_dir / "best.pt", map_location=device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            results["best_epoch"] = ckpt["epoch"]
            results["val"] = ckpt["metrics"]
            for name, d, gz, nm in (("test", test, test_gz, test_n_mono),):
                pooled = []
                with torch.no_grad():
                    for s in range(0, views[name].shape[0], 512):
                        cls, _ = model(views[name][s:s + 512].to(device))
                        pooled.append(F.normalize(cls, dim=-1).cpu())
                p = torch.cat(pooled, 0)
                res = eval_pooled(p, d["labels"], gz, d["variants"], d["domains"], nm)
                results[name] = res
                print(name, metrics_text(res), flush=True)
    else:
        use_attn = args.variant == "learned_attn"
        model = ViewSetModel(encoder, k=4, use_proposer=True,
                             use_attention=use_attn, partition=args.partition).to(device)
        results["trainable_params"] = int(sum(
            p.numel() for p in model.parameters() if p.requires_grad))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr, weight_decay=1e-4)
        steps = (train["shots"].shape[0] + args.batch - 1) // args.batch
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs * steps, eta_min=1e-5)
        best = -1.0

        @torch.no_grad()
        def eval_split(d, gz, nm):
            model.eval()
            pooled = []
            boxes_all = []
            for s in range(0, d["shots"].shape[0], 256):
                x = d["shots"][s:s + 256].float().div(255).to(device)
                p, _, _, b = model.encode(x)
                pooled.append(p.cpu())
                boxes_all.append(b.cpu())
            p = torch.cat(pooled, 0)
            b = torch.cat(boxes_all, 0)
            res = eval_pooled(p, d["labels"], gz, d["variants"], d["domains"], nm)
            return res, b

        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(train["shots"].shape[0])
            total, n = 0.0, 0
            t0 = time.time()
            for s in range(0, len(perm), args.batch):
                idx = perm[s:s + args.batch]
                x = train["shots"][idx].float().div(255).to(device)
                y = train["labels"][idx].to(device)
                pooled, _, _, boxes = model.encode(x)
                logits = pooled @ train_gz.to(device).T / args.temp
                loss = F.cross_entropy(logits, y) + args.div_weight * diversity_penalty(boxes)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                total += float(loss.detach().cpu())
                n += 1
            msg = f"epoch {epoch:2d}/{args.epochs} loss {total/max(1,n):.4f} {time.time()-t0:.1f}s"
            if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
                res, _ = eval_split(val, val_gz, val_n_mono)
                msg += " | " + metrics_text(res)
                score = res["all"]["top1"] + 0.2 * res["all"]["top5"]
                if score > best:
                    best = score
                    torch.save({"model": model.state_dict(), "epoch": epoch,
                                "metrics": res, "args": vars(args)},
                               out_dir / "best.pt")
                    msg += " *saved*"
            print(msg, flush=True)

        ckpt = torch.load(out_dir / "best.pt", map_location=device)
        model.load_state_dict(ckpt["model"])
        results["best_epoch"] = ckpt["epoch"]
        results["val"] = ckpt["metrics"]
        res, boxes = eval_split(test, test_gz, test_n_mono)
        results["test"] = res
        results["test_mean_box"] = boxes.mean(dim=0).tolist()
        results["test_std_box"] = boxes.std(dim=0).tolist()
        print("test", metrics_text(res), flush=True)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", out_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
