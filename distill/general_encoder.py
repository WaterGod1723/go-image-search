"""General real-photo encoder branch: frozen DINOv3-S/16 (timm, local HF cache).

Used by the hybrid retriever for non-icon images (natural photos/screenshots
without flat icon background). Fixed generic resize + ImageNet normalization,
single forward pass, L2-normalized 384-d embedding.
"""
from __future__ import annotations
import os
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _ensure_hf_offline():
    # Prefer local cache when available (icon-vec already cached the DINOv3 weights).
    cache = Path.home() / ".cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m"
    if cache.exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


class GeneralPhotoEncoder:
    MODEL_NAME = "vit_small_patch16_dinov3.lvd1689m"

    def __init__(self, device=None, img_size: int = 224, model_name: str | None = None):
        _ensure_hf_offline()
        import timm
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.img_size = int(img_size)
        self.model = timm.create_model(model_name or self.MODEL_NAME, pretrained=True,
                                       num_classes=0).eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def _preprocess(self, path_or_img):
        if isinstance(path_or_img, (str, os.PathLike)):
            im = cv2.imdecode(np.fromfile(str(path_or_img), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(path_or_img)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        else:
            im = path_or_img
        S = self.img_size
        if im.shape[0] != S or im.shape[1] != S:
            interp = cv2.INTER_AREA if min(im.shape[:2]) > S else cv2.INTER_LINEAR
            im = cv2.resize(im, (S, S), interpolation=interp)
        x = torch.from_numpy(np.ascontiguousarray(im)).float().div_(255.0).permute(2, 0, 1)
        x = (x - self.mean[0].cpu()) / self.std[0].cpu()
        return x

    @torch.no_grad()
    def embed_paths(self, paths, batch: int = 32, return_tokens: bool = False):
        embs = []
        toks = []
        self.model.eval()
        for i in range(0, len(paths), batch):
            xb = torch.stack([self._preprocess(p) for p in paths[i:i + batch]]).to(self.device)
            if return_tokens:
                t = self.model.forward_features(xb)
                toks.append(t.float().cpu())
            z = self.model(xb)
            embs.append(F.normalize(z.float(), dim=-1).cpu())
        if return_tokens:
            return torch.cat(embs, 0), torch.cat(toks, 0)
        return torch.cat(embs, 0)

    @torch.no_grad()
    def embed_image(self, img_rgb: np.ndarray):
        xb = self._preprocess(img_rgb).unsqueeze(0).to(self.device)
        z = self.model(xb)
        return F.normalize(z.float(), dim=-1).cpu()
