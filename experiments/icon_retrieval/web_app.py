"""Simple local web UI for icon retrieval with the trained model.

Run:
    python3 web_app.py --port 7860
Then open http://127.0.0.1:7860
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from icon_utils import composite_tensor, image_to_foreground, normalize_icon
from model import SmallIconCNN
from saliency import SaliencyNet, predict_mask, screenshot_to_tensor, mask_to_clean_crop
from screen_attn import SpatialAttentionHead
from screen_rerank_heatmap import aligned_roi, foreground_boxes, heatmap_boxes
from screen_rerank_heatmap_v2 import DenseHeatmapPairScorerV2

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DEFAULT_CKPT = "runs/color_mix_ft_balanced/best.pt"
DEFAULT_SALIENCY = "runs/saliency_v2/best.pt"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".ico", ".tif", ".tiff"}
CANVAS = 64
ICON_SIZE = 44  # matches prepare_data.py FONT_SIZE glyph scale
FG = np.array([0.07, 0.09, 0.15], dtype=np.float32)
BG = np.array([1.0, 1.0, 1.0], dtype=np.float32)

# State shared by request threads.
STATE = {
    "model": None,
    "ckpt": None,
    "device": None,
    "saliency": None,
    "saliency_ckpt": None,
    "token_dim": None,
    "epoch": None,
    "index": None,  # dict(paths, rel_paths, global, tokens, source, recursive, built_at, elapsed)
    "lock": threading.Lock(),
    "pipeline": "legacy",
    "screen_encoder": None,
    "screen_head": None,
    "reranker": None,
    "encoder_ckpt": None,
    "attn_ckpt": None,
    "rerank_ckpt": None,
    "rerank_topk": 20,
}


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    token_dim = None
    if "token_proj.weight" in state:
        token_dim = int(state["token_proj.weight"].shape[0])
    moe_experts = int(state["moe.router.2.weight"].shape[0]) if "moe.router.2.weight" in state else 0
    moe_rank = int(state["moe.experts.0.0.weight"].shape[0]) if "moe.experts.0.0.weight" in state else 32
    model = SmallIconCNN(token_dim=token_dim, moe_experts=moe_experts, moe_rank=moe_rank).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, token_dim, ckpt.get("epoch")


def image_to_mask(im):
    """Convert a PIL image to a [0,1] foreground mask.

    Uses alpha when the image has real transparency; otherwise estimates the
    background color from the border and uses color distance as the mask.
    """
    im = ImageOps.exif_transpose(im)
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    alpha = arr[..., 3]
    if alpha.max() > 0.01 and alpha.min() < 0.99:
        if alpha.max() < 0.05:
            raise ValueError("image has no visible foreground")
        return alpha

    rgb = arr[..., :3]
    h, w = rgb.shape[:2]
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
    """Crop the icon, scale to the training glyph size, center on 64x64, and
    composite as a dark icon on a white background (same as gallery preprocessing)."""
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
    """Normalize a query icon to the 64x64 model input.

    Single-channel mask files (e.g. data/icons) stay dark-on-white; colored
    images keep their original colors, cropped/centered on white.
    """
    if im.mode in ("L", "1"):
        mask = image_to_mask(im)
        return mask_to_tensor(mask)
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


def preprocess_query_pil(im):
    """Preprocess a query: clean transparent icons as before, and route opaque
    screenshots/photos through the learned saliency region extractor."""
    if im.mode in ("L", "1"):
        return preprocess_pil(im)
    if has_real_transparency(im):
        return preprocess_pil(im)
    sal = STATE.get("saliency")
    if sal is not None:
        try:
            t = screenshot_to_tensor(im)
            mask = predict_mask(sal, t, STATE["device"])
            return mask_to_clean_crop(im, mask)
        except Exception:
            pass
    return preprocess_pil(im)


def iter_image_files(directory, recursive):
    if recursive:
        files = [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: str(p).lower())


def preprocess_rerank_query(im):
    """Prepare a full query image for the screen-attention + reranker pipeline.

    Opaque screenshots are passed whole to the 128x128 attention model (no
    manual crop / saliency cutout). Clean transparent or single-channel icons
    are normalized and placed centered on a 128x128 white canvas.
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


@torch.no_grad()
def build_index_rerank(directory, recursive, device):
    """Build clean-icon global + dense 8x8 gallery features for the reranker."""
    t0 = time.time()
    files = iter_image_files(directory, recursive)
    if not files:
        raise ValueError(f"目录下没有可用图片：{directory}")
    enc = STATE["screen_encoder"]
    enc.eval()
    paths, rel_paths, zs, maps = [], [], [], []
    skipped = []
    batch_imgs, batch_meta = [], []

    def flush():
        if not batch_imgs:
            return
        xb = torch.stack(batch_imgs, dim=0)
        boxes = foreground_boxes(xb, side=8, margin=0.25)
        x = xb.to(device)
        f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
        maps.append(aligned_roi(f.detach().float().cpu(), boxes, out=8).half())
        z = F.normalize(enc(x), dim=-1).float().cpu()
        zs.append(z)
        for p in batch_meta:
            paths.append(p)
            rel_paths.append(str(p.relative_to(directory)))
        batch_imgs.clear()
        batch_meta.clear()

    for p in files:
        try:
            tensor = preprocess_file(p)
        except Exception as e:
            skipped.append({"path": str(p), "error": str(e)})
            continue
        batch_imgs.append(tensor)
        batch_meta.append(p)
        if len(batch_imgs) >= 64:
            flush()
    flush()
    if not paths:
        raise ValueError("没有成功读取任何图片")
    return {
        "paths": paths,
        "rel_paths": rel_paths,
        "global": torch.cat(zs, dim=0),
        "dense": torch.cat(maps, dim=0),
        "tokens": None,
        "source": str(directory),
        "recursive": recursive,
        "total_files": len(files),
        "skipped": skipped,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed": round(time.time() - t0, 2),
        "is_late": False,
    }


@torch.no_grad()
def search_index_rerank(query_tensor, index, topk, enc, head, reranker, device):
    """Full screenshot -> heatmap ROI -> dense pair rerank over stage-1 top-K."""
    if index is None or len(index["paths"]) == 0:
        raise ValueError("索引为空，请先构建索引")
    topk = max(1, min(int(topk), 100))
    x = query_tensor.unsqueeze(0).to(device)
    f = enc.stage3(enc.stage2(enc.stage1(enc.stem(x))))
    qz, attn = head(f)
    gz = index["global"].to(device)
    gsim = (qz @ gz.T)[0]
    n = gz.shape[0]
    k_rerank = min(int(STATE["rerank_topk"]), n)
    cand_k = min(max(topk, k_rerank), n)
    top_idx = gsim.topk(cand_k).indices
    boxes = heatmap_boxes(attn, grid=16, mass=0.9, margin=0.25)
    fc = f.detach().float().cpu()
    ac = attn.detach().float().cpu()
    bc = boxes.cpu()
    qmap = aligned_roi(fc, bc, out=8)
    amap = aligned_roi(ac.view(-1, 1, 16, 16), bc, out=8)
    amap = amap / amap.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    rerank_idx = top_idx[:k_rerank]
    gmap = index["dense"][rerank_idx.cpu()].float().to(device)
    gs = gsim[rerank_idx].float().unsqueeze(0).to(device)
    scores = reranker(qmap.to(device), gmap.unsqueeze(0), amap.to(device), gs)[0]
    order = scores.argsort(descending=True).cpu()
    final_order = torch.cat([rerank_idx.cpu()[order], top_idx[k_rerank:].cpu()], 0)[:topk]
    results = []
    score_by_idx = {}
    for j, pos in enumerate(order.tolist()):
        score_by_idx[int(rerank_idx[pos].item())] = float(scores[pos].item())
    for idx_t in final_order.tolist():
        idx = int(idx_t)
        gval = float(gsim[idx].item())
        sval = score_by_idx.get(idx, gval)
        results.append({
            "idx": idx,
            "rank": len(results) + 1,
            "name": index["paths"][idx].stem,
            "rel_path": index["rel_paths"][idx],
            "path": str(index["paths"][idx]),
            "score": round(sval, 4),
            "global_score": round(gval, 4),
        })
    return {"mode": "rerank", "topk": topk, "gallery_size": n, "results": results}


@torch.no_grad()
def build_index(directory, recursive, model, device):
    t0 = time.time()
    files = iter_image_files(directory, recursive)
    if not files:
        raise ValueError(f"目录下没有可用图片：{directory}")

    paths, rel_paths = [], []
    zs, ts = [], []
    skipped = []
    batch_imgs, batch_meta = [], []

    def flush():
        if not batch_imgs:
            return
        imgs = torch.stack(batch_imgs, dim=0).to(device)
        z, tok = model.encode(imgs)
        zs.append(z.detach())
        if tok is not None:
            ts.append(tok.detach())
        for p in batch_meta:
            paths.append(p)
            rel_paths.append(str(p.relative_to(directory)))
        batch_imgs.clear()
        batch_meta.clear()

    for p in files:
        try:
            tensor = preprocess_file(p)
        except Exception as e:
            skipped.append({"path": str(p), "error": str(e)})
            continue
        batch_imgs.append(tensor)
        batch_meta.append(p)
        if len(batch_imgs) >= 128:
            flush()
    flush()

    if not paths:
        raise ValueError("没有成功读取任何图片")

    gz = torch.cat(zs, dim=0)
    gt = torch.cat(ts, dim=0) if ts else None
    return {
        "paths": paths,
        "rel_paths": rel_paths,
        "global": gz,
        "tokens": gt,
        "source": str(directory),
        "recursive": recursive,
        "total_files": len(files),
        "skipped": skipped,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed": round(time.time() - t0, 2),
        "is_late": gt is not None,
    }


@torch.no_grad()
def search_index(query_tensor, index, topk, model, device):
    if index is None or len(index["paths"]) == 0:
        raise ValueError("索引为空，请先构建索引")
    topk = max(1, min(int(topk), 100))
    qz, qt = model.encode(query_tensor.unsqueeze(0).to(device))
    gz = index["global"].to(device)
    gsim = (qz @ gz.T)[0]  # [N]

    n = gz.shape[0]
    coarse_k = min(max(50, topk), n)
    top_idx = gsim.topk(coarse_k).indices
    global_scores = gsim[top_idx]

    if index["tokens"] is not None and qt is not None:
        gt = index["tokens"].to(device)
        cand = gt[top_idx]  # [C, 16, D]
        # MaxSim: each query token picks max over candidate tokens, then mean.
        sim = torch.einsum("qd,cnd->cqn", qt[0], cand)
        late_scores = sim.max(dim=-1).values.mean(dim=-1)
        final_scores = late_scores
        mode = "late"
    else:
        final_scores = global_scores
        mode = "global"

    order = final_scores.argsort(descending=True)[:topk]
    results = []
    for j in order.tolist():
        idx = int(top_idx[j].item())
        results.append({
            "idx": idx,
            "rank": len(results) + 1,
            "name": index["paths"][idx].stem,
            "rel_path": index["rel_paths"][idx],
            "path": str(index["paths"][idx]),
            "score": round(float(final_scores[j].item()), 4),
            "global_score": round(float(global_scores[j].item()), 4),
        })
    return {"mode": mode, "topk": topk, "gallery_size": n, "results": results}


def thumbnail_bytes(path, size=128):
    """Return a display thumbnail: original colored artwork on white, or for
    single-channel mask files (as in data/icons) the normalized dark-on-white view."""
    with Image.open(path) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        if im.mode in ("L", "1"):
            tensor = preprocess_file(path)
            arr = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            out = Image.fromarray(arr, mode="RGB").resize((size, size), Image.LANCZOS)
        else:
            if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                bg.alpha_composite(rgba)
                out = bg.convert("RGB")
            else:
                out = im.convert("RGB")
            out.thumbnail((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()


def decode_data_url(data_url):
    if not data_url:
        raise ValueError("缺少图片数据")
    if "," in data_url:
        header, b64 = data_url.split(",", 1)
        if "base64" not in header:
            raise ValueError("图片数据格式不正确")
    else:
        b64 = data_url
    raw = base64.b64decode(b64, validate=False)
    if len(raw) > 30 * 1024 * 1024:
        raise ValueError("图片太大（限制 30MB）")
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def pick_folder_native():
    """Open the OS folder chooser on the machine running this server."""
    if sys.platform == "darwin":
        start = json.dumps(str(ROOT))
        script = (
            f"set startDir to POSIX file {start}\n"
            'POSIX path of (choose folder with prompt "选择图标文件夹" default location startDir)'
        )
        try:
            proc = subprocess.run(
                ["/usr/bin/osascript", "-e", script],
                capture_output=True, text=True, timeout=600,
            )
        except subprocess.TimeoutExpired:
            raise ValueError("选择窗口等待超时")
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            if "User canceled" in err or "-128" in err:
                raise ValueError("已取消选择")
            raise RuntimeError(err or "打开文件夹选择窗口失败")
        chosen = proc.stdout.strip()
    elif shutil.which("zenity"):
        proc = subprocess.run(
            ["zenity", "--file-selection", "--directory", "--title=选择图标文件夹"],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise ValueError("已取消选择")
        chosen = proc.stdout.strip()
    elif shutil.which("kdialog"):
        proc = subprocess.run(
            ["kdialog", "--getexistingdirectory", str(ROOT), "--title", "选择图标文件夹"],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise ValueError("已取消选择")
        chosen = proc.stdout.strip()
    else:
        raise ValueError("当前系统没有可用的原生文件夹选择器，请直接输入目录路径")
    chosen = chosen.strip()
    if not chosen:
        raise ValueError("未选择目录")
    return chosen.rstrip("/") or "/"


def status_payload():
    index = STATE["index"]
    info = {
        "ready": True,
        "model": {
            "ckpt": STATE["ckpt"],
            "device": str(STATE["device"]),
            "token_dim": STATE["token_dim"],
            "epoch": STATE["epoch"],
            "saliency_ckpt": STATE["saliency_ckpt"],
            "pipeline": STATE["pipeline"],
            "encoder_ckpt": STATE["encoder_ckpt"],
            "attn_ckpt": STATE["attn_ckpt"],
            "rerank_ckpt": STATE["rerank_ckpt"],
            "rerank_topk": STATE["rerank_topk"],
        },
        "index": None,
    }
    if index is not None:
        info["index"] = {
            "size": len(index["paths"]),
            "source": index["source"],
            "recursive": index["recursive"],
            "built_at": index["built_at"],
            "elapsed": index["elapsed"],
            "total_files": index["total_files"],
            "skipped": len(index["skipped"]),
            "is_late": index["is_late"],
        }
    return info


class Handler(BaseHTTPRequestHandler):
    server_version = "IconRetrievalDemo/1.0"

    def log_message(self, fmt, *args):
        print("[http] " + (fmt % args), flush=True)

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body, content_type, status=200, cache=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", "public, max-age=3600")
        else:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            raise ValueError("请求体为空")
        if length > 35 * 1024 * 1024:
            raise ValueError("请求体太大")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            raise ValueError("请求体不是合法 JSON")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                html = (WEB_DIR / "index.html").read_bytes()
                self.send_bytes(html, "text/html; charset=utf-8")
                return
            if path == "/api/status":
                self.send_json(status_payload())
                return
            if path == "/api/image":
                qs = parse_qs(parsed.query)
                idx = int(qs.get("idx", ["-1"])[0])
                index = STATE["index"]
                if index is None or idx < 0 or idx >= len(index["paths"]):
                    self.send_json({"error": "无效的图片索引"}, 404)
                    return
                size = int(qs.get("size", ["128"])[0])
                size = max(16, min(size, 512))
                data = thumbnail_bytes(index["paths"][idx], size=size)
                self.send_bytes(data, "image/png", cache=True)
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            traceback.print_exc()
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            data = self.read_json_body()
            if path == "/api/pick-folder":
                folder = pick_folder_native()
                self.send_json({"ok": True, "path": folder})
                return
            if path == "/api/build":
                raw_path = str(data.get("path", "")).strip()
                if not raw_path:
                    raise ValueError("请输入索引目录路径")
                directory = Path(raw_path).expanduser()
                if not directory.is_absolute():
                    directory = ROOT / directory
                directory = directory.resolve()
                if not directory.is_dir():
                    raise ValueError(f"目录不存在：{directory}")
                recursive = bool(data.get("recursive", True))
                with STATE["lock"]:
                    if STATE["pipeline"] == "rerank":
                        index = build_index_rerank(directory, recursive, STATE["device"])
                    else:
                        index = build_index(directory, recursive, STATE["model"], STATE["device"])
                    STATE["index"] = index
                self.send_json({"ok": True, "status": status_payload(), "skipped": index["skipped"][:30]})
                return
            if path == "/api/search":
                im = decode_data_url(data.get("image", ""))
                topk = int(data.get("topk", 12))
                with STATE["lock"]:
                    if STATE["pipeline"] == "rerank":
                        query_tensor = preprocess_rerank_query(im)
                        res = search_index_rerank(
                            query_tensor, STATE["index"], topk,
                            STATE["screen_encoder"], STATE["screen_head"],
                            STATE["reranker"], STATE["device"])
                    else:
                        query_tensor = preprocess_query_pil(im)
                        res = search_index(query_tensor, STATE["index"], topk, STATE["model"], STATE["device"])
                self.send_json({"ok": True, **res})
                return
            self.send_json({"error": "not found"}, 404)
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:
            traceback.print_exc()
            self.send_json({"error": f"服务器错误：{e}"}, 500)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--saliency-ckpt", default=DEFAULT_SALIENCY)
    parser.add_argument("--no-saliency", action="store_true", help="disable learned screenshot region extraction")
    parser.add_argument("--device", default=None, help="mps / cpu / auto")
    parser.add_argument("--pipeline", choices=["legacy", "rerank"], default="legacy",
                        help="legacy: old vector+MaxSim; rerank: full-screenshot attention + dense pair reranker")
    parser.add_argument("--encoder-ckpt", default="runs/screen_attn_finetune_pos_8v/encoder_best.pt")
    parser.add_argument("--attn-ckpt", default="runs/screen_attn_finetune_pos_8v/head_best.pt")
    parser.add_argument("--rerank-ckpt", default="runs/screen_rerank_heatmap_v2_top20/best.pt")
    parser.add_argument("--rerank-topk", type=int, default=20)
    args = parser.parse_args()

    if args.device in (None, "auto"):
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise SystemExit(f"找不到权重：{ckpt_path}")

    model, token_dim, epoch = load_model(ckpt_path, device)
    sal_ckpt = None
    if args.pipeline == "legacy" and not args.no_saliency:
        sal_path = Path(args.saliency_ckpt)
        if not sal_path.is_absolute():
            sal_path = ROOT / sal_path
        if not sal_path.exists():
            raise SystemExit(f"找不到截图区域权重：{sal_path}")
        sal_state = torch.load(sal_path, map_location=device)
        saliency = SaliencyNet().to(device)
        saliency.load_state_dict(sal_state["model"])
        saliency.eval()
        sal_ckpt = str(sal_path.relative_to(ROOT)) if sal_path.is_relative_to(ROOT) else str(sal_path)
        STATE["saliency"] = saliency
    if args.pipeline == "rerank":
        enc_path = Path(args.encoder_ckpt)
        if not enc_path.is_absolute():
            enc_path = ROOT / enc_path
        attn_path = Path(args.attn_ckpt)
        if not attn_path.is_absolute():
            attn_path = ROOT / attn_path
        rer_path = Path(args.rerank_ckpt)
        if not rer_path.is_absolute():
            rer_path = ROOT / rer_path
        for pth, label in ((enc_path, "编码器权重"), (attn_path, "注意力头权重"), (rer_path, "重排器权重")):
            if not pth.exists():
                raise SystemExit(f"找不到{label}：{pth}")
        enc, _, _ = load_model(enc_path, device)
        st = torch.load(attn_path, map_location="cpu", weights_only=False)
        head = SpatialAttentionHead(pool=st.get("pool", "attn")).to(device)
        head.load_state_dict(st["model"])
        head.eval()
        rk = torch.load(rer_path, map_location="cpu", weights_only=False)
        ra = rk.get("args", {})
        reranker = DenseHeatmapPairScorerV2(
            hidden=ra.get("hidden", 32), dropout=ra.get("dropout", 0.1),
            product=ra.get("product", False), pool=ra.get("pool", "mean"),
            soft_weight=ra.get("soft_weight", False)).to(device)
        reranker.load_state_dict(rk["model"])
        reranker.eval()
        STATE.update({
            "screen_encoder": enc, "screen_head": head, "reranker": reranker,
            "encoder_ckpt": str(args.encoder_ckpt), "attn_ckpt": str(args.attn_ckpt),
            "rerank_ckpt": str(args.rerank_ckpt), "rerank_topk": int(args.rerank_topk),
        })
    STATE.update({
        "model": model,
        "ckpt": str(enc_path) if args.pipeline == "rerank" else (str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path)),
        "device": device,
        "token_dim": token_dim,
        "epoch": epoch,
        "saliency": STATE["saliency"],
        "saliency_ckpt": sal_ckpt,
        "pipeline": args.pipeline,
    })
    print(f"pipeline={args.pipeline} model={STATE['ckpt']} device={device} token_dim={token_dim} epoch={epoch} "
          f"saliency={sal_ckpt}", flush=True)
    if args.pipeline == "rerank":
        print(f"reranker={args.rerank_ckpt} topk={args.rerank_topk}", flush=True)
    print(f"open http://{args.host}:{args.port}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
