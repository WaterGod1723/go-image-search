"""Final-only evaluation on the 15 real user screenshots.

No parameters are trained or selected here.  The script compares the already
fixed frozen-encoder checkpoint and the already fixed adapted checkpoint.  The
query screenshots are letterboxed to the same 128x128 canvas used by the view
experiments; gallery icons use the project's clean 64x64 preprocessing.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from arch_common import load_encoder
from evaluate_user import gallery_files, target_files, target_gt_name
from front_net import screenshot_to_letterbox_tensor
from train_views_maxsim import maxsim_scores
from view_arch import ViewLocalModel
from web_app import preprocess_file

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def encode_gallery(encoder, images, device, chunk=128):
    encoder.eval()
    zs, toks = [], []
    for s in range(0, images.shape[0], chunk):
        z, tok = encoder.encode(images[s:s + chunk].to(device))
        zs.append(torch.nn.functional.normalize(z, dim=-1).cpu())
        toks.append(tok.cpu())
    return torch.cat(zs, 0), torch.cat(toks, 0)


def load_model(ckpt, device):
    encoder = load_encoder(ROOT / "runs/color_mix_ft_balanced/best.pt", device)
    model = ViewLocalModel(encoder, k=4, use_proposer=True,
                           use_attention=True).to(device)
    st = torch.load(ROOT / ckpt, map_location=device, weights_only=False)
    model.load_state_dict(st["model"], strict=False)
    model.eval()
    return model


def run(ckpt, device):
    model = load_model(ckpt, device)
    gfiles, gtens = [], []
    for p in gallery_files():
        try:
            gfiles.append(p)
            gtens.append(preprocess_file(p))
        except Exception:
            gfiles.pop()
    gallery = torch.stack(gtens, 0)
    gz, gtok = encode_gallery(model.encoder, gallery, device)
    names = [p.name for p in gfiles]

    qpaths, qshots = [], []
    for p in target_files():
        im = Image.open(p)
        im.load()
        qpaths.append(p)
        qshots.append(screenshot_to_letterbox_tensor(im, canvas=128)[0])
    q = torch.stack(qshots, 0)

    pooled, ctxs = [], []
    for s in range(0, q.shape[0], 32):
        p, _, tok, _ = model.encode(q[s:s + 32].to(device))
        pooled.append(p.cpu())
        ctxs.append(tok.cpu())
    pooled = torch.cat(pooled, 0)
    ctx = torch.cat(ctxs, 0)

    pool_scores = pooled @ gz.T
    ms_scores = maxsim_scores(ctx, gtok, device=device)
    rows = []
    for i, p in enumerate(qpaths):
        gt = target_gt_name(p)
        rank_pool = None
        rank_ms = None
        if gt in names:
            gi = names.index(gt)
            rank_pool = int((pool_scores[i] > pool_scores[i, gi]).sum().item()) + 1
            rank_ms = int((ms_scores[i] > ms_scores[i, gi]).sum().item()) + 1
        rows.append({"query": p.name, "gt": gt,
                     "pool_rank": rank_pool, "maxsim_rank": rank_ms,
                     "pool_top3": [names[j] for j in pool_scores[i].argsort(descending=True)[:3].tolist()],
                     "maxsim_top3": [names[j] for j in ms_scores[i].argsort(descending=True)[:3].tolist()]})
    out = {"ckpt": ckpt, "n": len(rows)}
    for key in ("pool_rank", "maxsim_rank"):
        ranks = [r[key] for r in rows]
        out[key] = {
            "top1": sum(r == 1 for r in ranks),
            "top5": sum(r is not None and r <= 5 for r in ranks),
            "top10": sum(r is not None and r <= 10 for r in ranks),
            "mrr": sum((1.0 / r) if r else 0.0 for r in ranks) / max(1, len(ranks)),
        }
    out["rows"] = rows
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="runs/view_arch3/user15_eval.json")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    res = run(args.ckpt, device)
    Path(ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps({k: res[k] for k in ("ckpt", "n", "pool_rank", "maxsim_rank")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
