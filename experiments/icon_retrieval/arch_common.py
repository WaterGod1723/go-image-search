"""Shared loaders and retrieval helpers for the architecture comparison."""

import torch

from evaluate_user import load_icon_model
from query_adapter import QueryAdapter, make_cond
from query_pipeline import build_query_batch
from region_front import RegionFrontNet

ROOT = None  # callers pass absolute paths


def load_encoder(ckpt, device):
    model, _ = load_icon_model(ckpt, device)
    model.eval()
    return model


def load_adapter(ckpt, device):
    model = QueryAdapter().to(device)
    st = torch.load(ckpt, map_location=device)
    model.load_state_dict(st["model"])
    model.eval()
    return model


def load_region_front(ckpt, device):
    model = RegionFrontNet().to(device)
    st = torch.load(ckpt, map_location=device)
    model.load_state_dict(st["model"])
    model.eval()
    return model


def pred_parts(preds, idx, device):
    box = preds["box"][idx].to(device)
    bg = preds["bg"][idx].to(device)
    inv = torch.sigmoid(preds["invert_logit"][idx].to(device))
    dom = torch.sigmoid(preds["domain_logit"][idx].to(device))
    pres = torch.sigmoid(preds["presence_logit"][idx].to(device))
    cond = make_cond(box, bg, dom, inv, pres)
    return box, bg, inv, cond


@torch.no_grad()
def make_query_batches(shots, preds, adapter, device, chunk=256):
    """Return (initial_queries, adapted_queries, conds) on CPU."""
    qs, qas, conds = [], [], []
    n = shots.shape[0]
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        xb = shots[sl].float().div(255).to(device)
        box, bg, inv, cond = pred_parts(preds, sl, device)
        q = build_query_batch(xb, box, bg, inv, use_bg=True)
        qs.append(q.cpu())
        conds.append(cond.cpu())
        if adapter is not None:
            qas.append(adapter(q, cond).cpu())
        else:
            qas.append(q.cpu())
    return torch.cat(qs, 0), torch.cat(qas, 0), torch.cat(conds, 0)


@torch.no_grad()
def encode_images(encoder, images, device, chunk=256):
    encoder.eval()
    zs, toks = [], []
    for s in range(0, images.shape[0], chunk):
        xb = images[s:s + chunk].to(device)
        z, tok = encoder.encode(xb)
        zs.append(z.cpu())
        toks.append(tok.cpu() if tok is not None else None)
    z = torch.cat(zs, 0)
    tok = torch.cat(toks, 0) if toks and toks[0] is not None else None
    return z, tok


@torch.no_grad()
def retrieve_hybrid(encoder, query_images, gallery_z, gallery_tok, device,
                    topk=50, chunk=256):
    """Global top-K then late-interaction rerank; returns candidate indices [Q,K]."""
    qz, qtok = encode_images(encoder, query_images, device, chunk)
    k = min(topk, gallery_z.shape[0])
    gs = qz @ gallery_z.T
    top = gs.topk(k, dim=1).indices
    if qtok is None or gallery_tok is None:
        return top
    orders = []
    for i in range(qz.shape[0]):
        cand = gallery_tok[top[i]]                    # [K,M,D]
        sim = torch.einsum("qd,cnd->cqn", qtok[i], cand)
        sim = sim.max(dim=-1).values.mean(dim=-1)     # [K]
        orders.append(top[i][sim.argsort(descending=True)])
    return torch.stack(orders, 0)


def topk_metrics(orders, labels, ks=(1, 5, 10)):
    n = labels.shape[0]
    out = {"n": int(n)}
    for k in ks:
        out[f"top{k}"] = float((orders[:, :k] == labels[:, None]).any(dim=1).float().mean())
    rank = (orders == labels[:, None]).float().argmax(dim=1) + 1
    hit = (orders == labels[:, None]).any(dim=1)
    out["mrr"] = float(((1.0 / rank.float()) * hit.float()).mean())
    return out
