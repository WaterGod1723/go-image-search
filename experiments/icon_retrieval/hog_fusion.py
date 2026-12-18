"""Fuse the frozen encoder embedding with the pre-compression HOG view."""

import torch


DEFAULT_HOG_WEIGHT = 1.5
DEFAULT_TOKEN_WEIGHT = 1.5


def fuse_rankings(z_base, local, gallery_z, gallery_tok, hog_q, hog_g,
                  topk=50, hog_weight=DEFAULT_HOG_WEIGHT,
                  token_weight=DEFAULT_TOKEN_WEIGHT):
    """Return global and hybrid orders using base + HOG + local token scores.

    z_base / gallery_z are L2-normalised embeddings.  hog_q / hog_g are
    L2-normalised HOG descriptors extracted from the pre-compression query
    crop and the clean gallery icons.
    """
    s_base = z_base @ gallery_z.T
    s_hog = hog_q @ hog_g.T
    fused = s_base + hog_weight * s_hog
    k = min(topk, gallery_z.shape[0])
    order = fused.argsort(dim=1, descending=True)[:, :k]
    if gallery_tok is None or local is None:
        return order, order
    cand = gallery_tok[order]                         # [Q,K,Mg,D]
    tok = torch.einsum("qmd,qkgd->qkmg", local, cand)
    tok = tok.max(dim=-1).values.mean(dim=-1)         # [Q,K]
    score = (s_base.gather(1, order) +
             hog_weight * s_hog.gather(1, order) +
             token_weight * tok)
    hybrid = order.gather(1, score.argsort(dim=1, descending=True))
    return order, hybrid
