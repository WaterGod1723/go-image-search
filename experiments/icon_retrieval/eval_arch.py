"""Architecture comparison M1-M4 on layout-diverse val and the 15 user images.

M1: global single-box front + frozen retrieval encoder
M2: dense proposals + ROI-conditioned attributes + frozen encoder
M3: M2 + residual query adapter trained on actual M2 outputs
M4: M3 + candidate-conditioned verifier reranking top-K

The user's screenshots are evaluated once at the end and never used for training
or model selection.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from arch_common import (
    encode_images, load_adapter, load_encoder, load_region_front,
    make_query_batches, retrieve_hybrid, topk_metrics,
)
from evaluate import load_masks
from evaluate_color import load_color_icons
from evaluate_user import (
    gallery_files, target_files, target_gt_name, load_saliency,
)
from front_net import (
    QueryFrontNet, box_iou, build_query_tensor, compute_front_targets,
    erase_icon, predict_front_letterboxed,
)
from query_adapter import QueryAdapter, make_cond
from query_pipeline import (
    build_query_batch, gallery_images, predict_region_pil,
)
from saliency import mask_to_clean_crop, predict_mask, screenshot_to_tensor
from train_front import roc_auc
from train_verifier import verifier_scores
from verifier import CandidateVerifier
from web_app import preprocess_file

ROOT = Path(__file__).resolve().parent


def diag(boxes, bg, dom_logit, inv_logit, targets):
    box_iou_v = box_iou(boxes, targets["boxes"]).mean().item()
    c_err = (torch.linalg.norm(boxes[:, :2] - targets["boxes"][:, :2], dim=1) * 64).mean().item()
    s_err = ((boxes[:, 2:] - targets["boxes"][:, 2:]).abs() * 64).mean().item()
    dom_acc = ((torch.sigmoid(dom_logit) > 0.5).float() == targets["domain"]).float().mean().item()
    inv_acc = ((torch.sigmoid(inv_logit) > 0.5).float() == targets["invert"]).float().mean().item()
    bg_mae = (bg - targets["bg"]).abs().mean().item()
    return {"box_iou": box_iou_v, "center_err_px": c_err, "size_err_px": s_err,
            "domain_acc": dom_acc, "invert_acc": inv_acc, "bg_mae": bg_mae}


def split_metrics(orders, labels, n_mono):
    out = topk_metrics(orders, labels)
    mono = labels < n_mono
    color = labels >= n_mono
    if mono.any():
        out["mono"] = topk_metrics(orders[mono], labels[mono])
    if color.any():
        out["color"] = topk_metrics(orders[color], labels[color])
    return out


@torch.no_grad()
def m1_predict_dataset(model, shots, device, chunk=256):
    boxes, bgs, doms, invs, pres = [], [], [], [], []
    for s in range(0, shots.shape[0], chunk):
        xb = shots[s:s + chunk].float().div(255).to(device)
        out = model(xb)
        boxes.append(torch.cat([out["center"], out["size"]], 1).cpu())
        bgs.append(out["bg"].cpu())
        doms.append(out["domain_logit"].cpu())
        invs.append(out["invert_logit"].cpu())
        pres.append(out["presence_logit"].cpu())
    return {"box": torch.cat(boxes), "bg": torch.cat(bgs),
            "domain_logit": torch.cat(doms), "invert_logit": torch.cat(invs),
            "presence_logit": torch.cat(pres)}


@torch.no_grad()
def m1_m2_presence_auc(m1, m2, data, targets, device, n_neg=300):
    n = min(n_neg, data["shots"].shape[0])
    x_pos = data["shots"][:n].float().div(255).to(device)
    m = data["masks"][:n].float().div(255).to(device)
    bg = targets["bg"][:n].to(device)
    x_neg = erase_icon(x_pos, m, bg)
    p1_pos = torch.sigmoid(m1(x_pos)["presence_logit"]).cpu().numpy()
    p1_neg = torch.sigmoid(m1(x_neg)["presence_logit"]).cpu().numpy()
    p2_pos = torch.sigmoid(m2.predict_best(x_pos)["presence_logit"]).cpu().numpy()
    p2_neg = torch.sigmoid(m2.predict_best(x_neg)["presence_logit"]).cpu().numpy()
    return {
        "M1_presence_auc": roc_auc(p1_pos, p1_neg),
        "M1_presence_acc": float(((p1_pos > 0.5).sum() + (p1_neg <= 0.5).sum()) / (2 * n)),
        "M2_presence_auc": roc_auc(p2_pos, p2_neg),
        "M2_presence_acc": float(((p2_pos > 0.5).sum() + (p2_neg <= 0.5).sum()) / (2 * n)),
    }


@torch.no_grad()
def eval_val(args, device):
    tr_va = torch.load(ROOT / args.data / "val.pt", map_location="cpu")
    va_pred = torch.load(ROOT / args.m2_preds, map_location="cpu")
    targets = compute_front_targets(tr_va)
    mono = json.loads((ROOT / "data" / "splits.json").read_text())
    color = json.loads((ROOT / "data_color" / "splits.json").read_text())
    mono_va = load_masks(mono["val"])
    col_va_rgb, col_va_a = load_color_icons(color["val"])
    gallery = gallery_images(mono_va, col_va_rgb, col_va_a)
    n_mono_va, n_color_va = len(mono["val"]), len(color["val"])
    variants = int(tr_va.get("meta", {}).get("variants", 2))
    labels = torch.cat([
        torch.arange(n_mono_va).repeat_interleave(variants),
        n_mono_va + torch.arange(n_color_va).repeat_interleave(variants),
    ])

    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    gallery_z, gallery_tok = encode_images(encoder, gallery, device)
    m1 = QueryFrontNet().to(device)
    m1.load_state_dict(torch.load(ROOT / args.m1_ckpt, map_location=device)["model"])
    m1.eval()
    m2 = load_region_front(ROOT / args.m2_ckpt, device)
    adapter = load_adapter(ROOT / args.m3_ckpt, device)

    pred1 = m1_predict_dataset(m1, tr_va["shots"], device)
    res = {"n_val_queries": int(tr_va["shots"].shape[0]),
           "n_gallery": int(gallery.shape[0])}
    res["M1_front"] = diag(pred1["box"], pred1["bg"], pred1["domain_logit"],
                           pred1["invert_logit"], targets)
    res["M2_front"] = diag(va_pred["box"], va_pred["bg"], va_pred["domain_logit"],
                           va_pred["invert_logit"], targets)
    # M2 proposal recall: does any of the K dense proposals cover the GT box?
    props = va_pred["proposals"]                         # [N,K,4]
    gt_rep = targets["boxes"][:, None, :].expand_as(props)
    prop_iou = box_iou(props.reshape(-1, 4), gt_rep.reshape(-1, 4)).view(props.shape[:2])
    res["M2_proposals"] = {
        "top1_iou": float(prop_iou[:, 0].mean()),
        "recall_iou50": float((prop_iou.max(1).values > 0.5).float().mean()),
        "recall_iou70": float((prop_iou.max(1).values > 0.7).float().mean()),
    }
    res.update(m1_m2_presence_auc(m1, m2, tr_va, targets, device))

    shots = tr_va["shots"].float().div(255.0)
    q1 = build_query_batch(shots, pred1["box"], pred1["bg"],
                           torch.sigmoid(pred1["invert_logit"]), use_bg=True)
    q2, q3, cond3 = make_query_batches(tr_va["shots"], va_pred, adapter, device)
    method_queries = {
        "M1_global_front": q1,
        "M2_region_roi": q2,
        "M3_adapter": q3,
    }
    orders = {}
    for name, qs in method_queries.items():
        t0 = time.time()
        orders[name] = retrieve_hybrid(encoder, qs, gallery_z, gallery_tok, device, topk=50)
        res[name] = split_metrics(orders[name], labels, n_mono_va)
        print(f"val {name}: top1 {res[name]['top1']:.3f} top5 {res[name]['top5']:.3f} "
              f"({time.time()-t0:.1f}s)", flush=True)

    # M2 multi-proposal RRF (top 3 proposals, each retrieves 50 candidates).
    P = 3
    proposal_orders = []
    for p in range(P):
        qp = build_query_batch(
            shots, va_pred["proposals"][:, p], va_pred["proposal_bg"][:, p],
            torch.sigmoid(va_pred["proposal_invert"][:, p]), use_bg=True)
        proposal_orders.append(retrieve_hybrid(encoder, qp, gallery_z, gallery_tok,
                                               device, topk=50))
    fused = []
    for i in range(shots.shape[0]):
        score = {}
        for p in range(P):
            for rank, idx in enumerate(proposal_orders[p][i].tolist()):
                score[idx] = score.get(idx, 0.0) + 1.0 / (60.0 + rank + 1)
        fused.append(sorted(score, key=score.get, reverse=True)[:50])
    fused = torch.tensor(fused, dtype=torch.long)
    res["M2_region_roi_multiprop"] = split_metrics(fused, labels, n_mono_va)
    print(f"val M2_multiprop: top1 {res['M2_region_roi_multiprop']['top1']:.3f} "
          f"top5 {res['M2_region_roi_multiprop']['top5']:.3f}", flush=True)

    # M4 candidate verifier rerank on top-20 of M3 hybrid order.
    verifier = CandidateVerifier().to(device)
    verifier.load_state_dict(torch.load(ROOT / args.m4_ckpt, map_location=device)["model"])
    verifier.eval()
    K = min(20, orders["M3_adapter"].shape[1])
    scores = verifier_scores(verifier, q3, cond3, orders["M3_adapter"][:, :K],
                             gallery, device)
    head = orders["M3_adapter"][:, :K].gather(1, scores.argsort(dim=1, descending=True))
    reranked = torch.cat([head, orders["M3_adapter"][:, K:]], dim=1) \
        if orders["M3_adapter"].shape[1] > K else head
    res["M4_verifier_rerank"] = split_metrics(reranked, labels, n_mono_va)
    res["M4_verifier_rerank"]["rerank_k"] = K
    print(f"val M4_verifier: top1 {res['M4_verifier_rerank']['top1']:.3f} "
          f"top5 {res['M4_verifier_rerank']['top5']:.3f}", flush=True)
    return res


@torch.no_grad()
def eval_user(args, device):
    encoder = load_encoder(ROOT / args.encoder_ckpt, device)
    m1 = QueryFrontNet().to(device)
    m1.load_state_dict(torch.load(ROOT / args.m1_ckpt, map_location=device)["model"])
    m1.eval()
    m2 = load_region_front(ROOT / args.m2_ckpt, device)
    adapter = load_adapter(ROOT / args.m3_ckpt, device)
    verifier = CandidateVerifier().to(device)
    verifier.load_state_dict(torch.load(ROOT / args.m4_ckpt, map_location=device)["model"])
    verifier.eval()
    sal = load_saliency(ROOT / args.saliency_ckpt, device)

    gfiles = gallery_files()
    gnames, gtens = [], []
    for p in gfiles:
        try:
            gtens.append(preprocess_file(p))
            gnames.append(p.name)
        except Exception:
            pass
    gallery = torch.stack(gtens, 0)
    name_to_idx = {n: i for i, n in enumerate(gnames)}
    gallery_z, gallery_tok = encode_images(encoder, gallery, device)

    q1s, q2s, q3s, conds, qsal = [], [], [], [], []
    rows = []
    tfiles = target_files()
    for p in tfiles:
        im = Image.open(p)
        im.load()
        # M1 letterboxed front
        p1 = predict_front_letterboxed(m1, im, device)
        box1 = p1["box"]
        bg1 = p1["bg"]
        inv1 = bool(float(torch.sigmoid(p1["invert_logit"])) > 0.5)
        q1s.append(build_query_tensor(im, box1.numpy(), bg=bg1.numpy(),
                                      use_bg=True, invert=inv1))
        # M2 region/ROI front
        p2 = predict_region_pil(m2, im, device)
        q2 = build_query_tensor(im, p2["box"].numpy(), bg=p2["bg"].numpy(),
                                use_bg=True, invert=bool(p2["invert_prob"] > 0.5))
        q2s.append(q2)
        cond = make_cond(p2["box"][None], p2["bg"][None], p2["domain_prob"][None],
                         p2["invert_prob"][None], p2["presence_prob"][None])
        conds.append(cond)
        q3s.append(adapter(q2[None].to(device), cond.to(device))[0].cpu())
        # saliency reference
        t = screenshot_to_tensor(im)
        mask = predict_mask(sal, t, device)
        qsal.append(mask_to_clean_crop(im, mask))
        rows.append({
            "query": p.name,
            "gt": target_gt_name(p),
            "M1_box": [round(float(v), 3) for v in box1],
            "M1_invert": inv1,
            "M2_box": [round(float(v), 3) for v in p2["box"]],
            "M2_domain_prob": round(float(p2["domain_prob"]), 3),
            "M2_invert_prob": round(float(p2["invert_prob"]), 3),
            "M2_presence": round(float(p2["presence_prob"]), 3),
            "M2_bg": [round(float(v), 3) for v in p2["bg"]],
        })
    labels = torch.tensor([name_to_idx[target_gt_name(p)] for p in tfiles], dtype=torch.long)
    q1t = torch.stack(q1s, 0)
    q2t = torch.stack(q2s, 0)
    q3t = torch.stack(q3s, 0)
    qt = torch.stack(qsal, 0)
    condt = torch.cat(conds, 0)

    out = {"n_queries": len(tfiles), "n_gallery": len(gnames), "methods": {}}
    for name, qs in (("saliency_reference", qt), ("M1_global_front", q1t),
                     ("M2_region_roi", q2t), ("M3_adapter", q3t)):
        orders = retrieve_hybrid(encoder, qs, gallery_z, gallery_tok, device, topk=50)
        out["methods"][name] = topk_metrics(orders, labels)
        out["methods"][name]["orders"] = orders.tolist()
        print(f"user {name}: {out['methods'][name]}", flush=True)
        if name == "M3_adapter":
            m3_orders = orders
    K = min(20, m3_orders.shape[1])
    scores = verifier_scores(verifier, q3t, condt, m3_orders[:, :K], gallery, device)
    head = m3_orders[:, :K].gather(1, scores.argsort(dim=1, descending=True))
    reranked = torch.cat([head, m3_orders[:, K:]], dim=1) \
        if m3_orders.shape[1] > K else head
    out["methods"]["M4_verifier_rerank"] = topk_metrics(reranked, labels)
    out["methods"]["M4_verifier_rerank"]["orders"] = reranked.tolist()
    out["methods"]["M4_verifier_rerank"]["rerank_k"] = K
    print(f"user M4_verifier: {out['methods']['M4_verifier_rerank']}", flush=True)
    out["rows"] = rows
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--m1-ckpt", default="runs/m1_front_v4/best.pt")
    parser.add_argument("--m2-ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--m3-ckpt", default="runs/m3_adapter/best.pt")
    parser.add_argument("--m4-ckpt", default="runs/m4_verifier/best.pt")
    parser.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    parser.add_argument("--saliency-ckpt", default="runs/saliency_v2/best.pt")
    parser.add_argument("--m2-preds", default="runs/region_front/preds_val.pt")
    parser.add_argument("--out", default="runs/arch_eval/results.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = {}
    print("=== val ===", flush=True)
    out["val"] = eval_val(args, device)
    print("=== user holdout ===", flush=True)
    out["user"] = eval_user(args, device)
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
