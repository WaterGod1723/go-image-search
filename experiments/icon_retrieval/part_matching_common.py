"""Shared helpers for the part-matching follow-up experiments.

All experiments use the frozen part-aware encoder trained in
runs/part_aware/unfrozen/best.pt.  Query crops are the cached RegionFront ROI
crops; galleries are the clean full icons.  No user screenshots are used for
training or model selection.
"""

import json
from pathlib import Path

import torch

from arch_common import topk_metrics
from part_aware import PartAwareIconNet
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent
FEATURE_DIR = ROOT / "runs/part_aware/match_features"


def load_part_model(ckpt=None, device=None):
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    if ckpt is None:
        ckpt = ROOT / "runs/part_aware/unfrozen/best.pt"
    model = PartAwareIconNet(token_dim=128).to(device)
    st = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    model.eval()
    return model


@torch.no_grad()
def encode_images(model, images, device, batch=256, dim=128):
    zs, ts = [], []
    for s in range(0, images.shape[0], batch):
        x = images[s:s + batch].to(device)
        z, t = model.encode(x)
        zs.append(z.cpu())
        ts.append(t.cpu())
    return torch.cat(zs, 0), torch.cat(ts, 0)


def encode_queries(model, shots, device, batch=256):
    x = shots.float().div(255)
    return encode_images(model, x, device, batch)


def ensure_features(split, force=False, device=None):
    """Return cached query/gallery features for val/test; train only gallery.

    train.pt stores gz/gtok (no queries) because the dictionary is fitted on
    clean gallery icons.  val.pt/test.pt store both query and gallery fields.
    """
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURE_DIR / f"{split}.pt"
    if path.exists() and not force:
        return torch.load(path, map_location="cpu", weights_only=False)
    model = load_part_model(device=device)
    gallery = load_gallery_images(split)
    gz, gtok = encode_images(model, gallery, device)
    out = {"gz": gz, "gtok": gtok}
    if split != "train":
        # Query features must come from the cached RegionFront ROI crops,
        # not the raw 128x128 screenshots.
        d = torch.load(ROOT / "runs/part_aware/roi" / f"{split}.pt",
                       map_location="cpu", weights_only=False)
        qz, qtok = encode_queries(model, d["shots"], device)
        out.update({
            "qz": qz, "qtok": qtok,
            "labels": d["labels"],
            "variants": d["variants"],
            "domains": d["domains"],
        })
    torch.save(out, path)
    return out


def metrics_from_orders(orders, labels, variants):
    out = {"all": topk_metrics(orders, labels)}
    for name, v in (("clean", 0), ("occluded", 1), ("local", 2)):
        m = variants == v
        if m.any():
            out[name] = topk_metrics(orders[m], labels[m])
    return out


def candidate_recall(orders, labels, topk=50):
    return float((orders[:, :topk] == labels[:, None]).any(dim=1).float().mean())


def fmt_metrics(m):
    return " ".join(
        f"{k} {m[k]['top1']:.3f}/{m[k]['top5']:.3f}"
        for k in ("all", "clean", "occluded", "local") if k in m
    )


def save_results(name, results):
    path = ROOT / "runs/part_aware" / name
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return path
