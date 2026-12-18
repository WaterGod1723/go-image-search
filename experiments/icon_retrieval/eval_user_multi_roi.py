"""Final-only multi-ROI check on the 15 user screenshots."""

import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import load_region_front
from eval_user_roi_compare import ranks_for, summarize
from evaluate_user import gallery_files, target_files
from front_net import build_query_tensor
from part_aware import PartAwareIconNet
from query_pipeline import predict_region_pil
from web_app import preprocess_file

ROOT = Path(__file__).resolve().parent
SCALES = (0.8, 1.0, 1.2, 1.4)


def full_orders(global_order, top, sorted_idx):
    qn = top.shape[0]
    first = top.gather(1, sorted_idx)
    used = torch.zeros_like(global_order, dtype=torch.bool)
    used.scatter_(1, top, True)
    tail = global_order[~used].view(qn, -1)
    return torch.cat([first, tail], 1)


@torch.no_grad()
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    front = load_region_front(ROOT / "runs/region_front/best.pt", device)
    model = PartAwareIconNet(token_dim=128).to(device)
    st = torch.load(ROOT / "runs/part_aware/unfrozen/best.pt",
                    map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    model.eval()

    names, galleries = [], []
    for p in gallery_files():
        try:
            galleries.append(preprocess_file(p))
            names.append(p.name)
        except Exception:
            galleries.pop()
    gallery = torch.stack(galleries, 0)
    gz, gtok = [], []
    for s in range(0, gallery.shape[0], 128):
        z, t = model.encode(gallery[s:s + 128].to(device))
        gz.append(z.cpu()); gtok.append(t.cpu())
    gz, gtok = torch.cat(gz), torch.cat(gtok)

    qpaths = target_files()
    qshots = {sc: [] for sc in SCALES}
    for p in qpaths:
        im = Image.open(p).convert("RGB")
        out = predict_region_pil(front, im, device)
        base = out["box"].clone()
        bg = out["bg"]
        inv = bool(out["invert_prob"] > 0.5)
        for sc in SCALES:
            b = base.clone()
            b[2] = (b[2] * sc).clamp(0.05, 1.0)
            b[3] = (b[3] * sc).clamp(0.05, 1.0)
            qshots[sc].append(build_query_tensor(
                im, b.numpy(), bg=bg.numpy(), use_bg=True, invert=inv))
    qz_s, qt_s = [], []
    for sc in SCALES:
        q = torch.stack(qshots[sc], 0)
        z, t = model.encode(q.to(device))
        qz_s.append(z.cpu()); qt_s.append(t.cpu())

    out = {"n": len(qpaths), "n_gallery": len(names), "scales": list(SCALES),
           "methods": {}}
    for i, sc in enumerate(SCALES):
        gs = qz_s[i] @ gz.T
        go = gs.argsort(dim=1, descending=True)
        top = go[:, :50]
        ts = torch.einsum("qtd,qkgd->qktg", qt_s[i], gtok[top]).amax(-1).mean(-1)
        ho = full_orders(go, top, ts.argsort(dim=1, descending=True))
        _, ranks = ranks_for(go, names, qpaths)
        out["methods"][f"scale{sc}_global"] = summarize(ranks)
        _, ranks = ranks_for(ho, names, qpaths)
        out["methods"][f"scale{sc}_hybrid"] = summarize(ranks)

    gscore = torch.stack([z @ gz.T for z in qz_s], 0).amax(0)
    go = gscore.argsort(dim=1, descending=True)
    top = go[:, :50]
    tscore = torch.stack([
        torch.einsum("qtd,qkgd->qktg", qt_s[i], gtok[top]).amax(-1).mean(-1)
        for i in range(len(SCALES))], 0).amax(0)
    ho = full_orders(go, top, tscore.argsort(dim=1, descending=True))
    _, ranks = ranks_for(go, names, qpaths)
    out["methods"]["fused_global"] = summarize(ranks)
    _, ranks = ranks_for(ho, names, qpaths)
    out["methods"]["fused_hybrid"] = summarize(ranks)

    path = ROOT / "runs/part_aware/user15_multi_roi.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "ranks"}
                      for k, v in out["methods"].items()},
                     ensure_ascii=False, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
