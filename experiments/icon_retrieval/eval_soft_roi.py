"""Evaluate the soft-ROI query encoder on public val and the 15 user holdout."""

import argparse
import copy
import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import encode_images, load_region_front
from eval_full_query import (
    orders_global_hybrid, rank_list, split_metrics, user_metrics,
)
from evaluate import load_masks
from evaluate_color import load_color_icons
from evaluate_user import load_icon_model, target_files, target_gt_name
from eval_full_query import load_gallery_user
from front_net import (
    box_iou, build_query_tensor, map_letterbox_box,
    screenshot_to_letterbox_tensor,
)
from query_adapter import QueryAdapter, make_cond
from query_pipeline import gallery_images
from soft_roi import SoftROIQueryEncoder

ROOT = Path(__file__).resolve().parent


def load_soft_roi(path, encoder, front_path, device):
    st = torch.load(path, map_location="cpu")
    front = load_region_front(front_path, device)
    model = SoftROIQueryEncoder(
        front=front,
        encoder=copy.deepcopy(encoder),
        adapter=QueryAdapter(),
    ).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    return model, st


@torch.no_grad()
def encode_val(model, va, device, chunk=256):
    model.eval()
    zs, ls, boxes = [], [], []
    shots = va["shots"]
    for s in range(0, shots.shape[0], chunk):
        xb = shots[s:s + chunk].float().div(255).to(device)
        z, local = model.encode(xb)
        zs.append(z.cpu())
        ls.append(local.cpu())
        boxes.append(model.predict_soft(xb)["box"].cpu())
    return torch.cat(zs, 0), torch.cat(ls, 0), torch.cat(boxes, 0)


@torch.no_grad()
def eval_val(args, device):
    va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    va_gallery = gallery_images(load_masks(mono["val"]),
                                *load_color_icons(color["val"]))
    n_mono = len(mono["val"])
    va_variants = int(va.get("meta", {}).get("variants", 2))
    labels = torch.cat([
        torch.arange(n_mono).repeat_interleave(va_variants),
        n_mono + torch.arange(len(color["val"])).repeat_interleave(va_variants),
    ])
    encoder, _ = load_icon_model(ROOT / args.encoder_ckpt, device)
    encoder.eval()
    gz, gtok = encode_images(encoder, va_gallery, device)
    model, st = load_soft_roi(ROOT / args.soft_ckpt, encoder,
                              ROOT / args.front_ckpt, device)
    z, local, boxes = encode_val(model, va, device)
    go, ho = orders_global_hybrid(z, local, gz, gtok)
    res = {
        "global": split_metrics(go, labels, n_mono),
        "hybrid": split_metrics(ho, labels, n_mono),
    }
    targets = torch.load(ROOT / "runs" / "region_front" / "targets_val.pt",
                         map_location="cpu")
    res["box_iou"] = float(box_iou(boxes, targets["boxes"]).mean())
    print(f"val SoftROI global top1 {res['global']['top1']:.3f} "
          f"top5 {res['global']['top5']:.3f} | hybrid top1 "
          f"{res['hybrid']['top1']:.3f} top5 {res['hybrid']['top5']:.3f} "
          f"| box_iou {res['box_iou']:.3f}", flush=True)
    return res, st


def eval_user(args, device, encoder):
    model, _ = load_soft_roi(ROOT / args.soft_ckpt, encoder,
                             ROOT / args.front_ckpt, device)
    names, gallery, gz, gtok = load_gallery_user(encoder, device)
    name_to_idx = {n: i for i, n in enumerate(names)}
    qpaths = target_files()
    orders = {k: {"global": [], "hybrid": []} for k in ("SoftROI", "SoftROI64")}
    gts, rows = [], []
    with torch.no_grad():
        for p in qpaths:
            im = Image.open(p)
            im.load()
            gt = target_gt_name(p)
            if gt not in name_to_idx:
                continue
            gt_idx = name_to_idx[gt]
            gts.append(gt_idx)
            row = {"query": p.name, "gt": gt}

            # Main inference path: predict the soft box on the letterboxed 64x64
            # input, map it back to the original image, and crop there so the
            # original resolution is preserved (same protocol as M3/saliency).
            t, meta = screenshot_to_letterbox_tensor(im)
            out = model.predict_soft(t.unsqueeze(0).to(device))
            box_orig = map_letterbox_box(out["box"][0].cpu(), meta)
            q = build_query_tensor(
                im, box_orig.numpy(),
                bg=out["bg"][0].cpu().numpy(),
                use_bg=True,
                invert=bool(out["invert_prob"][0] > 0.5),
            )
            cond = make_cond(
                box_orig[None].to(device),
                out["bg"].to(device),
                out["domain_prob"].to(device),
                out["invert_prob"].to(device),
                out["presence_prob"].to(device),
            )
            q = model.adapter(q[None].to(device), cond)[0]
            qz, qtok = model.encoder.encode(q[None].to(device))
            go, ho = orders_global_hybrid(qz.cpu(), qtok.cpu(), gz, gtok, topk=50)
            orders["SoftROI"]["global"].append(go[0].tolist())
            orders["SoftROI"]["hybrid"].append(ho[0].tolist())
            row["SoftROI_global"] = rank_list(go[0], gt_idx)
            row["SoftROI"] = rank_list(ho[0], gt_idx)

            # Diagnostic: the exact 64x64 letterbox + soft-crop path used during
            # training.  It loses original-image resolution but is faithful to
            # the training contract.
            z64, l64 = model.encode(t.unsqueeze(0).to(device))
            go64, ho64 = orders_global_hybrid(z64.cpu(), l64.cpu(), gz, gtok, topk=50)
            orders["SoftROI64"]["global"].append(go64[0].tolist())
            orders["SoftROI64"]["hybrid"].append(ho64[0].tolist())
            row["SoftROI64_global"] = rank_list(go64[0], gt_idx)
            row["SoftROI64"] = rank_list(ho64[0], gt_idx)
            rows.append(row)

    res = {}
    for name, ords in orders.items():
        if ords["global"]:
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
    parser.add_argument("--front-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--soft-ckpt", default="runs/soft_roi/best.pt")
    parser.add_argument("--out", default="runs/soft_roi_eval/results.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder, _ = load_icon_model(ROOT / args.encoder_ckpt, device)
    encoder.eval()
    val_res, st = eval_val(args, device)
    user_res = eval_user(args, device, encoder)
    out = {"val": val_res, "user": user_res,
           "checkpoint_epoch": st.get("epoch")}
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({
        "val": {"global_top1": val_res["global"]["top1"],
                "global_top5": val_res["global"]["top5"],
                "hybrid_top1": val_res["hybrid"]["top1"],
                "hybrid_top5": val_res["hybrid"]["top5"],
                "box_iou": val_res["box_iou"]},
        "user": {k: {"global": v["global"], "hybrid": v["hybrid"]}
                 for k, v in user_res["methods"].items()},
    }, ensure_ascii=False, indent=2)[:4000])
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
