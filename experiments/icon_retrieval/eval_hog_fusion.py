"""Evaluate pre-compression HOG fusion with the frozen M3 pipeline."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import (
    encode_images, load_adapter, load_encoder, load_region_front,
    make_query_batches,
)
from eval_full_query import (
    load_gallery_user, orders_global_hybrid, rank_list, split_metrics,
    user_metrics,
)
from evaluate import load_masks
from evaluate_color import load_color_icons
from evaluate_user import target_files, target_gt_name
from front_net import build_query_tensor
from hog_fusion import fuse_rankings
from query_adapter import make_cond
from query_pipeline import (
    build_query_batch, gallery_images, predict_region_pil,
)
from shape_features import hog_descriptor

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def eval_val(args, encoder, device):
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    vp = torch.load(ROOT / "runs" / "region_front" / "preds_val.pt",
                    map_location="cpu")
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    gallery = gallery_images(load_masks(mono["val"]),
                             *load_color_icons(color["val"]))
    n_mono = len(mono["val"])
    variants = int(va.get("meta", {}).get("variants", 2))
    labels = torch.cat([
        torch.arange(n_mono).repeat_interleave(variants),
        n_mono + torch.arange(len(color["val"])).repeat_interleave(variants),
    ])
    adapter = load_adapter(ROOT / args.m3_ckpt, device)
    gz, gtok = encode_images(encoder, gallery, device)
    hog_g = hog_descriptor(gallery.to(device)).cpu()

    qz_list, qa_list, hog_list = [], [], []
    shots_u8 = va["shots"]
    shots = shots_u8.float().div(255)
    for s in range(0, shots.shape[0], 256):
        sh = shots_u8[s:s + 256]
        pred = {k: v[s:s + 256] for k, v in vp.items()}
        q_raw, q_ad, _ = make_query_batches(sh, pred, adapter, device, chunk=256)
        qz_list.append(q_ad)
        box = pred["box"].to(device)
        bg = pred["bg"].to(device)
        inv = torch.sigmoid(pred["invert_logit"].to(device))
        q_hr = build_query_batch(shots[s:s + 256].to(device), box, bg, inv,
                                 use_bg=True, canvas=128, icon_size=88)
        hog_list.append(hog_descriptor(q_hr).cpu())
    qa = torch.cat(qz_list, 0)
    qz, qtok = encode_images(encoder, qa, device)
    hog_q = torch.cat(hog_list, 0)

    go, ho = orders_global_hybrid(qz, qtok, gz, gtok)
    fg, fh = fuse_rankings(qz, qtok, gz, gtok, hog_q, hog_g)
    res = {
        "global": split_metrics(fg, labels, n_mono),
        "hybrid": split_metrics(fh, labels, n_mono),
        "m3_global": split_metrics(go, labels, n_mono),
        "m3_hybrid": split_metrics(ho, labels, n_mono),
    }
    print(f"val M3 global {res['m3_global']['top1']:.3f}/"
          f"{res['m3_global']['top5']:.3f} hybrid "
          f"{res['m3_hybrid']['top1']:.3f}/{res['m3_hybrid']['top5']:.3f} | "
          f"HOG fused global {res['global']['top1']:.3f}/"
          f"{res['global']['top5']:.3f} hybrid "
          f"{res['hybrid']['top1']:.3f}/{res['hybrid']['top5']:.3f}",
          flush=True)
    return res, gallery


@torch.no_grad()
def eval_user(args, encoder, device):
    adapter = load_adapter(ROOT / args.m3_ckpt, device)
    front = load_region_front(ROOT / args.front_ckpt, device)
    names, gallery, gz, gtok = load_gallery_user(encoder, device)
    name_to_idx = {n: i for i, n in enumerate(names)}
    hog_g = hog_descriptor(gallery.to(device)).cpu()
    qpaths = target_files()
    orders = {k: {"global": [], "hybrid": []}
              for k in ("M3", "HOG_fusion")}
    gts, rows = [], []
    for p in qpaths:
        im = Image.open(p)
        im.load()
        gt = target_gt_name(p)
        if gt not in name_to_idx:
            continue
        gt_idx = name_to_idx[gt]
        gts.append(gt_idx)
        row = {"query": p.name, "gt": gt}

        out = predict_region_pil(front, im, device)
        box = out["box"]
        q = build_query_tensor(
            im, box.numpy(), bg=out["bg"].numpy(), use_bg=True,
            invert=bool(out["invert_prob"] > 0.5),
        )
        cond = make_cond(
            box[None].to(device), out["bg"][None].to(device),
            out["domain_prob"][None].to(device),
            out["invert_prob"][None].to(device),
            out["presence_prob"][None].to(device),
        )
        q = adapter(q[None].to(device), cond)[0]
        qz, qtok = encode_images(encoder, q[None], device)

        hog_q = build_query_tensor(
            im, box.numpy(), bg=out["bg"].numpy(), use_bg=True,
            invert=bool(out["invert_prob"] > 0.5),
            canvas=128, icon_size=88,
        )
        hog_q = hog_descriptor(hog_q[None].to(device)).cpu()

        go, ho = orders_global_hybrid(qz, qtok, gz, gtok)
        fg, fh = fuse_rankings(qz, qtok, gz, gtok, hog_q, hog_g)
        for tag, g_order, h_order in (("M3", go, ho),
                                      ("HOG_fusion", fg, fh)):
            orders[tag]["global"].append(g_order[0].tolist())
            orders[tag]["hybrid"].append(h_order[0].tolist())
            row[tag + "_global"] = rank_list(g_order[0], gt_idx)
            row[tag] = rank_list(h_order[0], gt_idx)
        rows.append(row)

    res = {}
    for name, ords in orders.items():
        res[name] = {
            "global": user_metrics(ords["global"], gts),
            "hybrid": user_metrics(ords["hybrid"], gts),
        }
    return {"n_queries": len(gts), "n_gallery": len(gz),
            "methods": res, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--m3-ckpt", default="runs/m3_adapter_50/best.pt")
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--out", default="runs/hog_fusion_eval/results.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    val_res, _ = eval_val(args, encoder, device)
    user_res = eval_user(args, encoder, device)
    out = {"val": val_res, "user": user_res}
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({
        "user": {k: {"global": {kk: v["global"][kk]
                                for kk in ("top1", "top5", "top10", "mrr")},
                     "hybrid": {kk: v["hybrid"][kk]
                                for kk in ("top1", "top5", "top10", "mrr")}}
                 for k, v in user_res["methods"].items()}
    }, ensure_ascii=False, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
