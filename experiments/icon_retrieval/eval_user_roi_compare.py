"""Final-only comparison on the 15 user screenshots with a shared ROI front.

Methods:
  HOG(ROI)                - handcrafted shape baseline on the same ROI crops
  adapted_encoder(ROI)    - old encoder after encoder adaptation, no multi-scale tokens
  part_aware(ROI)         - new multi-scale encoder
All methods use the same RegionFront ROI crop and full-image gallery.
"""

import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import load_encoder, load_region_front, topk_metrics
from eval_full_query import orders_global_hybrid
from evaluate_user import gallery_files, target_files, target_gt_name
from front_net import build_query_tensor
from part_aware import PartAwareIconNet
from query_pipeline import predict_region_pil
from shape_features import hog_descriptor
from view_arch import ViewLocalModel
from web_app import preprocess_file

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_encoder(encoder, images, device, chunk=128):
    zs, ts = [], []
    for s in range(0, images.shape[0], chunk):
        z, t = encoder.encode(images[s:s + chunk].to(device))
        zs.append(z.cpu())
        ts.append(t.cpu())
    return torch.cat(zs), torch.cat(ts)


@torch.no_grad()
def encode_part(model, images, device, chunk=128):
    zs, ts = [], []
    for s in range(0, images.shape[0], chunk):
        z, t = model.encode(images[s:s + chunk].to(device))
        zs.append(z.cpu())
        ts.append(t.cpu())
    return torch.cat(zs), torch.cat(ts)


def ranks_for(orders, names, paths):
    gts = [names.index(target_gt_name(p)) if target_gt_name(p) in names else None
           for p in paths]
    ranks = []
    for i, gt in enumerate(gts):
        ranks.append(int((orders[i] == gt).nonzero()[0].item()) + 1
                     if gt is not None and (orders[i] == gt).any() else None)
    return gts, ranks


def summarize(ranks):
    return {
        "top1": sum(r == 1 for r in ranks),
        "top5": sum(r is not None and r <= 5 for r in ranks),
        "top10": sum(r is not None and r <= 10 for r in ranks),
        "mrr": sum((1.0 / r) if r else 0.0 for r in ranks) / len(ranks),
        "ranks": ranks,
    }


@torch.no_grad()
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    front = load_region_front(ROOT / "runs/region_front/best.pt", device)

    names, galleries = [], []
    for p in gallery_files():
        try:
            galleries.append(preprocess_file(p))
            names.append(p.name)
        except Exception:
            galleries.pop()
    gallery = torch.stack(galleries, 0)
    qshots, qpaths = [], []
    for p in target_files():
        im = Image.open(p)
        im.load()
        out = predict_region_pil(front, im, device)
        qshots.append(build_query_tensor(
            im, out["box"].numpy(), bg=out["bg"].numpy(), use_bg=True,
            invert=bool(out["invert_prob"] > 0.5),
        ))
        qpaths.append(p)
    q = torch.stack(qshots, 0)

    out = {"n": len(qpaths), "n_gallery": len(names), "methods": {}}

    # HOG baseline.
    hog_q = hog_descriptor(q)
    hog_g = hog_descriptor(gallery)
    hog_orders = (hog_q @ hog_g.T).argsort(dim=1, descending=True)
    _, ranks = ranks_for(hog_orders, names, qpaths)
    out["methods"]["HOG_ROI"] = summarize(ranks)

    # Adapted old encoder.
    base = load_encoder(ROOT / "runs/color_mix_ft_balanced/best.pt", device)
    view_model = ViewLocalModel(base, k=4, use_proposer=True,
                                use_attention=True).to(device)
    st = torch.load(ROOT / "runs/view_arch3/adapt_all/best.pt",
                    map_location=device, weights_only=False)
    view_model.load_state_dict(st["model"], strict=False)
    view_model.eval()
    gz, gtok = encode_encoder(view_model.encoder, gallery, device)
    qz, qtok = encode_encoder(view_model.encoder, q, device)
    go, ho = orders_global_hybrid(qz, qtok, gz, gtok, topk=50)
    _, ranks = ranks_for(go, names, qpaths)
    out["methods"]["adapted_encoder_ROI_global"] = summarize(ranks)
    _, ranks = ranks_for(ho, names, qpaths)
    out["methods"]["adapted_encoder_ROI_hybrid"] = summarize(ranks)

    # Part-aware encoder.
    part = PartAwareIconNet(token_dim=128).to(device)
    st = torch.load(ROOT / "runs/part_aware/unfrozen/best.pt",
                    map_location=device, weights_only=False)
    part.load_state_dict(st["model"])
    part.eval()
    gz, gtok = encode_part(part, gallery, device)
    qz, qtok = encode_part(part, q, device)
    go, ho = orders_global_hybrid(qz, qtok, gz, gtok, topk=50)
    _, ranks = ranks_for(go, names, qpaths)
    out["methods"]["part_aware_ROI_global"] = summarize(ranks)
    _, ranks = ranks_for(ho, names, qpaths)
    out["methods"]["part_aware_ROI_hybrid"] = summarize(ranks)

    (ROOT / "runs/part_aware/user15_compare.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "ranks"}
                      for k, v in out["methods"].items()}, ensure_ascii=False,
                     indent=2))


if __name__ == "__main__":
    main()
