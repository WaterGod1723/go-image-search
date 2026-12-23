"""Self-contained inference pipeline for the historical best icon model.

The package contains three checkpoint components:
  * a small CNN icon encoder,
  * a 4-head spatial attention head (stage 1),
  * a 16x16 multi-scale dense pairwise reranker (stage 2).

Only PyTorch, torchvision, NumPy and Pillow are required.  Model definitions
live next to this file so the package does not import the original repo.
"""

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from icon_utils import BG, FG, composite_tensor, image_to_foreground, normalize_icon
from model import SmallIconCNN
from screen_attn import SpatialAttentionHead
from screen_rerank_heatmap import aligned_roi, foreground_boxes, heatmap_boxes
from screen_rerank_multiscale import DenseHeatmapPairScorerMultiScale

CANVAS = 64
ICON_SIZE = 44
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".ico", ".tif", ".tiff"}


def select_device(requested="auto"):
    if requested in (None, "", "auto"):
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available on this machine")
    return torch.device(requested)


def image_to_mask(im):
    """Foreground mask for a monochrome / transparent query icon."""
    im = ImageOps.exif_transpose(im)
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    alpha = arr[..., 3]
    if alpha.max() > 0.01 and alpha.min() < 0.99:
        if alpha.max() < 0.05:
            raise ValueError("image has no visible foreground")
        return alpha

    rgb = arr[..., :3]
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
    )
    bg = np.median(border, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=-1))
    hi = float(np.quantile(dist, 0.999))
    if hi < 0.04:
        raise ValueError("no foreground detected (image looks blank or low contrast)")
    mask = np.clip((dist - 0.03 * hi) / (0.97 * hi), 0.0, 1.0)
    return mask.astype(np.float32)


def mask_to_tensor(mask):
    """Crop/scale a mask to the 44px glyph size and composite dark-on-white."""
    ys, xs = np.where(mask > 0.08)
    if len(xs) == 0:
        raise ValueError("no foreground detected")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    h, w = crop.shape
    scale = ICON_SIZE / max(h, w)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    crop_im = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8), mode="L")
    crop_im = crop_im.resize((nw, nh), Image.BILINEAR)
    crop = np.asarray(crop_im, dtype=np.float32) / 255.0

    canvas = np.zeros((CANVAS, CANVAS), dtype=np.float32)
    ox = (CANVAS - nw) // 2
    oy = (CANVAS - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop
    rgb = canvas[..., None] * FG + (1.0 - canvas[..., None]) * BG
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32))


def preprocess_pil(im):
    """Normalize an icon image to the 64x64 input used by the encoder."""
    if im.mode in ("L", "1"):
        return mask_to_tensor(image_to_mask(im))
    rgb, alpha = image_to_foreground(im)
    rgb64, alpha64 = normalize_icon(rgb, alpha)
    return composite_tensor(rgb64, alpha64, bg=[1.0, 1.0, 1.0])


def preprocess_file(path):
    with Image.open(path) as im:
        im.load()
        return preprocess_pil(im)


def has_real_transparency(im):
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        arr = np.asarray(im.convert("RGBA"))
        if arr.size and arr[..., 3].min() < 250 and arr[..., 3].max() > 0:
            return True
    return False


def preprocess_rerank_query(im):
    """Prepare a query for stage 1.

    Opaque screenshots are passed whole as 128x128 RGB.  Clean transparent or
    single-channel icons are normalized to 64x64 and centered on a white
    128x128 canvas.  This mirrors the evaluation preprocessing.
    """
    if im.mode in ("L", "1"):
        t64 = preprocess_pil(im)
    elif has_real_transparency(im):
        t64 = preprocess_pil(im)
    else:
        rgb = ImageOps.exif_transpose(im).convert("RGB").resize((128, 128), Image.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr.transpose(2, 0, 1).copy())
    canvas = torch.ones(3, 128, 128, dtype=torch.float32)
    canvas[:, 32:96, 32:96] = t64
    return canvas


def preprocess_query_file(path):
    with Image.open(path) as im:
        im.load()
        return preprocess_rerank_query(im)


def iter_image_files(directory, recursive=True):
    directory = Path(directory)
    if recursive:
        files = [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: str(p).lower())


def load_encoder(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    token_dim = int(sd["token_proj.weight"].shape[0]) if "token_proj.weight" in sd else None
    moe_experts = int(sd["moe.router.2.weight"].shape[0]) if "moe.router.2.weight" in sd else 0
    moe_rank = int(sd["moe.experts.0.0.weight"].shape[0]) if "moe.experts.0.0.weight" in sd else 32
    model = SmallIconCNN(token_dim=token_dim, moe_experts=moe_experts, moe_rank=moe_rank)
    model.load_state_dict(sd)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_stage1_head(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("multiscale", False):
        raise ValueError("this package expects the single-scale 4-head stage-1 checkpoint")
    head = SpatialAttentionHead(
        pool=ckpt.get("pool", "attn"),
        num_heads=int(ckpt.get("num_heads", 4)),
        moe_experts=int(ckpt.get("moe_experts", 0)),
        moe_topk=int(ckpt.get("moe_topk", 2)),
        moe_hidden=int(ckpt.get("moe_hidden", 64)),
    )
    head.load_state_dict(ckpt["model"])
    head.eval().to(device)
    for p in head.parameters():
        p.requires_grad_(False)
    return head


def load_reranker(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    a = ckpt.get("args", {})
    model = DenseHeatmapPairScorerMultiScale(
        in_ch=192,
        proj=a.get("proj", 64),
        hidden=a.get("hidden", 32),
        dropout=a.get("dropout", 0.1),
        product=True,
        pool=a.get("pool", "attn"),
        soft_weight=True,
        pos_encoding=a.get("pos_encoding", False),
        domain_adapter=a.get("domain_adapter", False),
        pool_blend_init=a.get("pool_blend_init", 2.2),
        attn_heads=a.get("rerank_heads", 1),
        attn_mode=a.get("rerank_mode", "pool"),
    )
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def metrics_from_order(order, labels):
    hit = order == labels[:, None]
    present = hit.any(dim=1)
    rank = hit.float().argmax(dim=1) + 1
    n = max(1, labels.shape[0])
    return {
        "n": int(labels.shape[0]),
        "top1": float(hit[:, 0].float().sum() / n),
        "top5": float(hit[:, :5].any(dim=1).float().sum() / n),
        "top10": float(hit[:, :10].any(dim=1).float().sum() / n),
        "mrr": float((1.0 / rank.float() * present.float()).sum() / n),
        "candidate_recall": float(present.float().sum() / n),
    }


class Pipeline:
    """Encoder + attention head + dense reranker with cached gallery maps."""

    def __init__(self, weights_dir=None, device="auto"):
        self.weights_dir = Path(weights_dir) if weights_dir is not None else HERE.parent / "weights"
        self.device = select_device(device)
        self.encoder = load_encoder(self.weights_dir / "encoder.pt", self.device)
        self.head = load_stage1_head(self.weights_dir / "stage1_head.pt", self.device)
        self.reranker = load_reranker(self.weights_dir / "reranker.pt", self.device)

    @torch.no_grad()
    def build_index_from_tensors(self, images, names=None, batch=64):
        """Build gallery features from [N,3,64,64] clean icon tensors."""
        if images.ndim != 4 or images.shape[1:] != (3, CANVAS, CANVAS):
            raise ValueError(f"expected [N,3,{CANVAS},{CANVAS}] gallery tensors, got {tuple(images.shape)}")
        n = images.shape[0]
        gz_parts, map_parts = [], []
        for s in range(0, n, batch):
            xb = images[s:s + batch].float().to(self.device)
            boxes = foreground_boxes(xb, side=8, margin=0.25)
            f2 = self.encoder.stage2(self.encoder.stage1(self.encoder.stem(xb)))
            f3 = self.encoder.stage3(f2)
            f3c = f3.detach().float().cpu()
            f2c = f2.detach().float().cpu()
            bc = boxes.detach().float().cpu()
            m3 = aligned_roi(f3c, bc, out=16)
            m2 = aligned_roi(f2c, bc * 2.0, out=16)
            map_parts.append(torch.cat([m3, m2], dim=1).half())
            gz_parts.append(F.normalize(self.encoder(xb), dim=-1).float().cpu())
        return {
            "names": list(names) if names is not None else [str(i) for i in range(n)],
            "global": torch.cat(gz_parts, 0),
            "dense": torch.cat(map_parts, 0),
        }

    def build_index(self, directory, recursive=True, batch=64):
        """Preprocess a directory of clean icons and build its gallery index."""
        files = iter_image_files(directory, recursive=recursive)
        images, names, paths, skipped = [], [], [], []
        for p in files:
            try:
                images.append(preprocess_file(p))
                names.append(p.stem)
                paths.append(str(p))
            except Exception as exc:
                skipped.append({"path": str(p), "error": str(exc)})
        if not images:
            raise ValueError(f"no usable images in {directory}")
        index = self.build_index_from_tensors(torch.stack(images, 0), names=names, batch=batch)
        index["paths"] = paths
        index["skipped"] = skipped
        return index

    @torch.no_grad()
    def encode_queries(self, shots, batch=16):
        """Encode 128x128 uint8/float shots into stage-1 query embeddings and maps."""
        n = shots.shape[0]
        qzs, qmaps, amaps = [], [], []
        for s in range(0, n, batch):
            x = shots[s:s + batch].float()
            if x.max() > 1.5:
                x = x / 255.0
            x = x.to(self.device)
            f2 = self.encoder.stage2(self.encoder.stage1(self.encoder.stem(x)))
            f3 = self.encoder.stage3(f2)
            z, attn = self.head(f3)
            boxes = heatmap_boxes(attn, grid=16, mass=0.9, margin=0.25).detach().float().cpu()
            f2c = f2.detach().float().cpu()
            f3c = f3.detach().float().cpu()
            ac = attn.detach().float().cpu()
            m3 = aligned_roi(f3c, boxes, out=16)
            m2 = aligned_roi(f2c, boxes * 2.0, out=16)
            qmaps.append(torch.cat([m3, m2], dim=1).half())
            am = aligned_roi(ac.view(-1, 1, 16, 16), boxes, out=16)
            am = am / am.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            amaps.append(am.half())
            qzs.append(z.detach().float().cpu())
        return torch.cat(qzs, 0), torch.cat(qmaps, 0), torch.cat(amaps, 0)

    @torch.no_grad()
    def rerank_queries(self, qz, qmap, amap, index, candidate_topk=100, batch=8):
        """Return global top-K and reranked top-K labels for each query."""
        gz = index["global"].float()
        gmap = index["dense"]
        n_gallery = gz.shape[0]
        k = min(int(candidate_topk), n_gallery)
        global_orders, rerank_orders = [], []
        for s in range(0, len(qz), batch):
            e = min(s + batch, len(qz))
            sims = qz[s:e].float() @ gz.T
            gs, cand = sims.topk(k, dim=1)
            gm = gmap[cand].float().to(self.device)
            scores = self.reranker(
                qmap[s:e].float().to(self.device), gm,
                amap[s:e].float().to(self.device), gs.to(self.device))
            order = scores.argsort(dim=1, descending=True).cpu()
            global_orders.append(cand.cpu())
            rerank_orders.append(cand.gather(1, order).cpu())
        return torch.cat(global_orders, 0), torch.cat(rerank_orders, 0)

    @torch.no_grad()
    def search_image(self, image, index, topk=5, candidate_topk=100):
        """Retrieve top-k gallery items for one PIL image or path."""
        if isinstance(image, (str, Path)):
            t = preprocess_query_file(image)
        else:
            t = preprocess_rerank_query(image)
        qz, qmap, amap = self.encode_queries(t.unsqueeze(0), batch=1)
        gz = index["global"].float()
        n = gz.shape[0]
        k = min(max(int(candidate_topk), int(topk)), n)
        sims = qz @ gz.T
        gs, cand = sims.topk(k, dim=1)
        gm = index["dense"][cand].float().to(self.device)
        scores = self.reranker(
            qmap.float().to(self.device), gm,
            amap.float().to(self.device), gs.to(self.device))
        order = scores.argsort(dim=1, descending=True)[0].cpu()
        ranked = cand[0].cpu()[order]
        ranked_scores = scores[0].cpu()[order]
        ranked_global = gs[0].cpu()[order]
        ranked_global_rank = {
            int(idx): rank + 1
            for rank, idx in enumerate(sims.argsort(dim=1, descending=True)[0].cpu().tolist())
        }
        rows = []
        for rank, idx in enumerate(ranked.tolist()):
            if rank >= topk:
                break
            rows.append({
                "rank": rank + 1,
                "name": index["names"][idx],
                "path": index.get("paths", [""] * n)[idx],
                "rerank_score": round(float(ranked_scores[rank]), 4),
                "global_score": round(float(ranked_global[rank]), 4),
                "global_rank": ranked_global_rank[int(idx)],
            })
        return rows
