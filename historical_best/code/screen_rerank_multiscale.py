"""Multi-scale dense pairwise reranker variants.

The original dense reranker compares a single stage-3 feature map at 8x8.
This variant fuses stage-3 semantic features with higher-resolution stage-2
features, aligns both to the same canonical grid, projects the concatenated
maps to a compact channel space, and then applies the same dense pair scoring
with global-similarity residual.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DomainAdapter(nn.Module):
    """Residual 1x1 bottleneck adapter; starts as identity."""

    def __init__(self, channels, bottleneck=32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, bottleneck, 1, bias=False),
            nn.GroupNorm(8 if bottleneck % 8 == 0 else 1, bottleneck),
            nn.SiLU(inplace=True),
            nn.Conv2d(bottleneck, channels, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return x + self.body(x)


class DenseHeatmapPairScorerMultiScale(nn.Module):
    def __init__(self, in_ch=192, proj=64, hidden=32, dropout=0.1,
                 product=True, pool="attn", soft_weight=True,
                 pos_encoding=False, domain_adapter=False,
                 pool_blend_init=2.2, attn_heads=1, attn_mode="pool"):
        super().__init__()
        if pool not in ("mean", "attn", "attn_mean"):
            raise ValueError(pool)
        if int(attn_heads) > 1 and pool != "attn":
            raise ValueError("multi-head rerank attention requires pool='attn'")
        if attn_mode not in ("pool", "feature", "external"):
            raise ValueError(attn_mode)
        self.proj = proj
        self.product = product
        self.pool = pool
        self.soft_weight = soft_weight
        self.pos_encoding = pos_encoding
        self.domain_adapter = domain_adapter
        self.attn_heads = int(attn_heads)
        self.attn_mode = attn_mode
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, proj, 1, bias=False),
            nn.GroupNorm(8 if proj % 8 == 0 else 1, proj),
            nn.SiLU(inplace=True),
        )
        if domain_adapter:
            self.q_adapter = _DomainAdapter(proj)
            self.g_adapter = _DomainAdapter(proj)
        in_pair = proj * 3 + 2 + (proj if product else 0)
        if pos_encoding:
            in_pair += 2
        self.conv1 = nn.Conv2d(in_pair, hidden, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden)
        self.conv2 = nn.Conv2d(hidden, 1, 3, padding=1)
        self.drop = nn.Dropout2d(dropout)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.global_scale = 10.0
        if pool == "attn_mean":
            self.pool_logit = nn.Parameter(torch.tensor(float(pool_blend_init)))
        self.rerank_attn = None
        self.head_mix = None
        if self.attn_heads > 1:
            # Residual multi-head attention over the projected query map.
            # "external" consumes per-head maps from Stage 1 instead of
            # learning a new attention branch in the reranker.
            if attn_mode != "external":
                self.rerank_attn = nn.Sequential(
                    nn.Conv2d(proj, proj, 3, padding=1, bias=False),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(proj, self.attn_heads, 1),
                )
                if attn_mode == "feature":
                    # Break head symmetry so each head can specialize.
                    nn.init.normal_(self.rerank_attn[-1].weight, std=0.05)
                    nn.init.zeros_(self.rerank_attn[-1].bias)
                else:
                    nn.init.zeros_(self.rerank_attn[-1].weight)
                    nn.init.zeros_(self.rerank_attn[-1].bias)
            if attn_mode in ("feature", "external"):
                self.head_mix = nn.Sequential(
                    nn.Linear(self.attn_heads, 8),
                    nn.SiLU(inplace=True),
                    nn.Linear(8, 1),
                )
                nn.init.zeros_(self.head_mix[-1].weight)
                nn.init.zeros_(self.head_mix[-1].bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, q, g, q_attn, global_sim, return_aux=False,
                headmaps=None):
        """q [B,C,H,W], g [B,K,C,H,W], q_attn [B,1,H,W], global_sim [B,K]."""
        b, k, c, hh, ww = g.shape
        q = self.in_proj(q)
        g = self.in_proj(g.reshape(b * k, c, hh, ww)).reshape(
            b, k, self.proj, hh, ww)
        if self.domain_adapter:
            q = self.q_adapter(q)
            g = self.g_adapter(g.reshape(b * k, self.proj, hh, ww)).reshape(
                b, k, self.proj, hh, ww)
        q = F.normalize(q, dim=1)
        g = F.normalize(g, dim=2)
        a = q_attn.float()
        if self.soft_weight:
            q = F.normalize(q * (0.25 + 0.75 * a), dim=1)
        qe = q[:, None].expand_as(g)
        diff = (qe - g).abs()
        cos = (qe * g).sum(dim=2, keepdim=True)
        amap = a[:, None].expand(-1, k, -1, -1, -1)
        parts = [qe, g, diff, cos, amap]
        if self.product:
            parts.insert(3, qe * g)
        if self.pos_encoding:
            ys = torch.linspace(-1.0, 1.0, hh, device=q.device, dtype=q.dtype)
            xs = torch.linspace(-1.0, 1.0, ww, device=q.device, dtype=q.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            xy = torch.stack([xx, yy], dim=0)[None, None].expand(
                b, k, 2, hh, ww)
            parts.append(xy)
        h = torch.cat(parts, dim=2)
        h = h.reshape(b * k, -1, hh, ww)
        h = self.drop(F.silu(self.norm(self.conv1(h))))
        logits = self.conv2(h)
        aux = {}
        if self.pool == "mean":
            pair = logits.mean(dim=(2, 3))
        else:
            w = (0.1 + amap.reshape(b * k, 1, hh, ww)).clamp_min(1e-4)
            attn_pair = (logits * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3))
            if self.pool == "attn":
                pair = attn_pair
            else:
                mean_pair = logits.mean(dim=(2, 3))
                lam = torch.sigmoid(self.pool_logit)
                pair = lam * attn_pair + (1.0 - lam) * mean_pair
        if self.attn_heads > 1:
            # Multi-head attention maps start at the normalized Stage-1 map
            # unless trained per-head maps are supplied by the caller.
            if self.attn_mode == "external":
                if headmaps is None:
                    raise ValueError("external attention needs per-head maps")
                heads = headmaps.float().flatten(2)
                heads = heads / heads.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            else:
                prior = (0.1 + q_attn.float()).clamp_min(1e-4)
                prior = prior / prior.sum(dim=(2, 3), keepdim=True)
                delta = self.rerank_attn(q)
                head_logits = delta + prior.clamp_min(1e-8).log()
                heads = F.softmax(head_logits.flatten(2), dim=-1)  # [B,H,HW]
            w = heads.view(b, self.attn_heads, hh, ww)
            if self.attn_mode == "pool":
                logits_map = logits.view(b, k, hh, ww)
                pair_h = torch.einsum("bkhw,bqhw->bkq", logits_map, w) / w.sum(
                    dim=(2, 3))[:, None]
                pair = pair_h.mean(dim=2)
            else:
                # Each head pools the query into its own vector and matches
                # that vector densely against the gallery feature map.
                q_heads = torch.einsum("bqhw,bchw->bqc", w, q)
                q_heads = F.normalize(q_heads, dim=-1)
                sim_map = torch.einsum("bqc,bkchw->bkqhw", q_heads, g)
                head_sim = torch.einsum("bkqhw,bqhw->bkq", sim_map, w)
                pair = pair.view(b, k) + self.head_mix(head_sim).squeeze(-1)
            gram = torch.bmm(heads, heads.transpose(1, 2))
            off = 1.0 - torch.eye(
                self.attn_heads, device=heads.device, dtype=heads.dtype)[None]
            aux["div"] = (
                (gram * off) ** 2).sum(dim=(1, 2)).mean() / (
                self.attn_heads * (self.attn_heads - 1))
            aux["heads"] = heads
        pair = pair.view(b, k)
        pair = pair + self.alpha * global_sim * self.global_scale
        if return_aux:
            return pair, aux
        return pair
