"""Evaluate M3 and full-image query encoders on val and the 15 user holdout."""

import argparse
import copy
import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import (
    encode_images, load_adapter, load_encoder, make_query_batches,
    retrieve_hybrid, topk_metrics,
)
from evaluate import load_masks
from evaluate_color import load_color_icons
from evaluate_user import (
    gallery_files, load_saliency, target_files, target_gt_name,
)
from front_net import (
    build_query_tensor, screenshot_to_letterbox_tensor,
)
from full_query import FullImageQueryEncoder
from query_adapter import make_cond
from query_pipeline import (
    build_query_batch, gallery_images, predict_region_pil,
)
from saliency import mask_to_clean_crop, predict_mask, screenshot_to_tensor
from web_app import preprocess_file

ROOT = Path(__file__).resolve().parent


def split_metrics(orders, labels, n_mono):
    out = topk_metrics(orders, labels)
    mono = labels < n_mono
    color = labels >= n_mono
    if mono.any():
        out["mono"] = topk_metrics(orders[mono], labels[mono])
    if color.any():
        out["color"] = topk_metrics(orders[color], labels[color])
    return out


def orders_global_hybrid(z, local, gallery_z, gallery_tok, topk=50):
    sim = z @ gallery_z.T
    global_order = sim.argsort(dim=1, descending=True)[:, :topk]
    if gallery_tok is None or local is None:
        return global_order, global_order
    k = min(topk, gallery_z.shape[0])
    top = global_order[:, :k]
    cand = gallery_tok[top]
    tok_sim = torch.einsum("qmd,qkgd->qkmg", local, cand)
    tok_sim = tok_sim.max(dim=-1).values.mean(dim=-1)
    local_order = tok_sim.argsort(dim=1, descending=True)
    hybrid = top.gather(1, local_order)
    return global_order, hybrid


@torch.no_grad()
def full_val_orders(model, va, preds, device, chunk=256):
    zs, ls = [], []
    for s in range(0, va["shots"].shape[0], chunk):
        sl = slice(s, min(va["shots"].shape[0], s + chunk))
        shots = va["shots"][sl].float().div(255).to(device)
        box = preds["box"][sl].to(device)
        bg = preds["bg"][sl].to(device)
        inv = torch.sigmoid(preds["invert_logit"][sl].to(device))
        cond = make_cond(
            box, bg,
            torch.sigmoid(preds["domain_logit"][sl].to(device)),
            inv,
            torch.sigmoid(preds["presence_logit"][sl].to(device)),
        )
        z, local = model.encode(
            shots,
            box if model.use_geom else None,
            cond if model.use_cond else None,
        )
        zs.append(z.cpu())
        ls.append(local.cpu())
    return torch.cat(zs, 0), torch.cat(ls, 0)


def load_full(path, device, encoder):
    st = torch.load(path, map_location=device)
    mode = st.get("args", {}).get("mode", "geo")
    model = FullImageQueryEncoder(mode=mode, encoder=copy.deepcopy(encoder)).to(device)
    model.load_state_dict(st["model"], strict=False)
    model.eval()
    return model, st


def load_gallery_user(encoder, device):
    gfiles = gallery_files()
    names, tensors = [], []
    for p in gfiles:
        try:
            tensors.append(preprocess_file(p))
            names.append(p.name)
        except Exception:
            pass
    gallery = torch.stack(tensors, 0)
    gz, gtok = encode_images(encoder, gallery, device)
    return names, gallery, gz, gtok


def encode_pil_query(encoder, tensor, device):
    z, tok = encoder.encode(tensor.unsqueeze(0).to(device))
    return z.cpu(), tok.cpu() if tok is not None else None


def rank_list(order, gt):
    order = [int(v) for v in order]
    return order.index(gt) + 1 if gt in order else None


def user_metrics(orders, gts):
    ranks = [rank_list(order, gt) for order, gt in zip(orders, gts)]
    n = len(ranks)
    return {
        "n": n,
        "top1": sum(r == 1 for r in ranks),
        "top5": sum(r is not None and r <= 5 for r in ranks),
        "top10": sum(r is not None and r <= 10 for r in ranks),
        "mrr": sum((1.0 / r) if r else 0.0 for r in ranks) / n,
        "ranks": ranks,
    }


@torch.no_grad()
def eval_val(args, device):
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    va_pred = torch.load(ROOT / args.front_dir / "preds_val.pt", map_location="cpu")
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    va_gallery = gallery_images(load_masks(mono["val"]),
                                *load_color_icons(color["val"]))
    n_mono_va, n_color_va = len(mono["val"]), len(color["val"])
    va_variants = int(va.get("meta", {}).get("variants", 2))
    labels = torch.cat([
        torch.arange(n_mono_va).repeat_interleave(va_variants),
        n_mono_va + torch.arange(n_color_va).repeat_interleave(va_variants),
    ])
    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    gz, gtok = encode_images(encoder, va_gallery, device)
    res = {"n_val_queries": int(va["shots"].shape[0]),
           "n_gallery": int(va_gallery.shape[0])}

    adapter = load_adapter(ROOT / args.m3_ckpt, device)
    _, qa, _ = make_query_batches(va["shots"], va_pred, adapter, device)
    qz, qtok = encode_images(encoder, qa, device)
    g_order, h_order = orders_global_hybrid(qz, qtok, gz, gtok)
    res["M3"] = {
        "global": split_metrics(g_order, labels, n_mono_va),
        "hybrid": split_metrics(h_order, labels, n_mono_va),
    }

    for tag in ("f1", "f2", "f3", "f3u"):
        path = Path(getattr(args, f"{tag}_ckpt"))
        if not path.exists():
            continue
        model, _ = load_full(path, device, encoder)
        z, local = full_val_orders(model, va, va_pred, device)
        go, ho = orders_global_hybrid(z, local, gz, gtok)
        res[tag.upper()] = {
            "mode": model.mode,
            "global": split_metrics(go, labels, n_mono_va),
            "hybrid": split_metrics(ho, labels, n_mono_va),
        }
        print(f"val {tag}: global top1 {res[tag.upper()]['global']['top1']:.3f} "
              f"top5 {res[tag.upper()]['global']['top5']:.3f} | hybrid top1 "
              f"{res[tag.upper()]['hybrid']['top1']:.3f} top5 "
              f"{res[tag.upper()]['hybrid']['top5']:.3f}", flush=True)
    print(f"val M3: global top1 {res['M3']['global']['top1']:.3f} "
          f"top5 {res['M3']['global']['top5']:.3f} | hybrid top1 "
          f"{res['M3']['hybrid']['top1']:.3f} top5 {res['M3']['hybrid']['top5']:.3f}",
          flush=True)
    return res


@torch.no_grad()
def eval_user(args, device):
    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    adapter = load_adapter(ROOT / args.m3_ckpt, device)
    from arch_common import load_region_front
    front = load_region_front(ROOT / args.front_ckpt, device)
    sal = load_saliency(ROOT / args.saliency_ckpt, device)
    names, gallery, gz, gtok = load_gallery_user(encoder, device)
    name_to_idx = {n: i for i, n in enumerate(names)}
    models = {}
    for tag in ("f1", "f2", "f3", "f3u"):
        path = Path(getattr(args, f"{tag}_ckpt"))
        if path.exists():
            models[tag] = load_full(path, device, encoder)[0]

    qpaths = target_files()
    rows = []
    method_names = ["M3", "saliency"] + [k.upper() for k in models]
    orders = {name: {"global": [], "hybrid": []} for name in method_names}
    gts = []
    for p in qpaths:
        im = Image.open(p)
        im.load()
        gt = target_gt_name(p)
        if gt not in name_to_idx:
            continue
        gt_idx = name_to_idx[gt]
        gts.append(gt_idx)
        row = {"query": p.name, "gt": gt}
        # M3: existing crop + adapter path.
        p2 = predict_region_pil(front, im, device)
        q2 = build_query_tensor(im, p2["box"].numpy(), bg=p2["bg"].numpy(),
                                use_bg=True, invert=bool(p2["invert_prob"] > 0.5))
        cond3 = make_cond(p2["box"][None], p2["bg"][None], p2["domain_prob"][None],
                          p2["invert_prob"][None], p2["presence_prob"][None])
        q3 = adapter(q2[None].to(device), cond3.to(device))[0].cpu()
        qz, qtok = encode_images(encoder, q3[None], device)
        g_order, h_order = orders_global_hybrid(qz, qtok, gz, gtok, topk=50)
        orders["M3"]["global"].append(g_order[0].tolist())
        orders["M3"]["hybrid"].append(h_order[0].tolist())
        row["M3_global"] = rank_list(g_order[0], gt_idx)
        row["M3"] = rank_list(h_order[0], gt_idx)

        # Full-image models see the whole letterboxed screenshot + front outputs.
        t, meta = screenshot_to_letterbox_tensor(im)
        fo = front.predict_best(t.unsqueeze(0).to(device))
        box_c = fo["box"][0].cpu()
        bg = fo["bg"][0].cpu()
        dom = torch.sigmoid(fo["domain_logit"][0]).cpu()
        inv = torch.sigmoid(fo["invert_logit"][0]).cpu()
        pres = torch.sigmoid(fo["presence_logit"][0]).cpu()
        cond = make_cond(box_c[None], bg[None], dom[None], inv[None], pres[None])
        for tag, model in models.items():
            z, local = model.encode(
                t.unsqueeze(0).to(device),
                box_c[None].to(device) if model.use_geom else None,
                cond.to(device) if model.use_cond else None,
            )
            go, ho = orders_global_hybrid(z.cpu(), local.cpu(), gz, gtok, topk=50)
            orders[tag.upper()]["global"].append(go[0].tolist())
            orders[tag.upper()]["hybrid"].append(ho[0].tolist())
            row[tag.upper() + "_global"] = rank_list(go[0], gt_idx)
            row[tag.upper()] = rank_list(ho[0], gt_idx)

        # Existing saliency reference.
        ts = screenshot_to_tensor(im)
        mask = predict_mask(sal, ts, device)
        qsal = mask_to_clean_crop(im, mask)
        zsal, tsal = encode_pil_query(encoder, qsal, device)
        gsal, hsal = orders_global_hybrid(zsal, tsal, gz, gtok, topk=50)
        orders["saliency"]["global"].append(gsal[0].tolist())
        orders["saliency"]["hybrid"].append(hsal[0].tolist())
        row["saliency_global"] = rank_list(gsal[0], gt_idx)
        row["saliency_rank"] = rank_list(hsal[0], gt_idx)
        rows.append(row)

    res = {}
    for name, ords in orders.items():
        if ords["global"]:
            res[name] = {
                "global": user_metrics(ords["global"], gts),
                "hybrid": user_metrics(ords["hybrid"], gts),
            }
    return {"n_queries": len(gts), "n_gallery": len(gz), "methods": res, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--front-dir", default="runs/region_front")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--m3-ckpt", default="runs/m3_adapter/best.pt")
    parser.add_argument("--saliency-ckpt", default="runs/saliency_v2/best.pt")
    parser.add_argument("--f1-ckpt", default="runs/full_none/best.pt")
    parser.add_argument("--f2-ckpt", default="runs/full_cond/best.pt")
    parser.add_argument("--f3-ckpt", default="runs/full_geo/best.pt")
    parser.add_argument("--f3u-ckpt", default="runs/full_geo_unfreeze_50/best.pt")
    parser.add_argument("--out", default="runs/full_eval/results.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = {"val": eval_val(args, device), "user": eval_user(args, device)}
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({
        "val": {k: v.get("global", v) if isinstance(v, dict) else v
                for k, v in out["val"].items() if k not in ("n_val_queries", "n_gallery")},
        "user": out["user"]["methods"],
    }, ensure_ascii=False, indent=2)[:4000])
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
