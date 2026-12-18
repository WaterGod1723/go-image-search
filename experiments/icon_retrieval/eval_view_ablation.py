"""Evaluate learned-view checkpoints with mean pooling and token attention."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_common import load_encoder
from train_views import build_gallery, load_split
from train_views_maxsim import eval_model, fmt
from view_arch import ViewSetModel

ROOT = Path(__file__).resolve().parent


def ckpt_path(variant):
    return ROOT / "runs" / "view_arch" / variant / "best.pt"


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = load_encoder(ROOT / "runs/color_mix_ft_balanced/best.pt", device)
    val, test = load_split("val"), load_split("test")
    val_gz, val_gtok, _ = build_gallery("val", encoder, device)
    test_gz, test_gtok, _ = build_gallery("test", encoder, device)
    out = {}
    for variant in ("learned_mean", "learned_attn", "learned_maxsim"):
        p = ckpt_path(variant)
        if not p.exists():
            print("skip missing", variant)
            continue
        use_attn = variant != "learned_mean"
        model = ViewSetModel(encoder, k=4, use_proposer=True,
                             use_attention=use_attn).to(device)
        st = torch.load(p, map_location=device)
        model.load_state_dict(st["model"], strict=False)
        model.eval()
        res = {"epoch": st.get("epoch")}
        for name, d, gz, gt in (("val", val, val_gz, val_gtok),
                                ("test", test, test_gz, test_gtok)):
            rp, rm, toks = eval_model(model, d, gz, gt, None, device)
            res[name] = {"pool": rp, "maxsim": rm}
            # per-view retrieval using raw view embeddings vs gallery globals
            per = []
            for k in range(toks.shape[1]):
                z = F.normalize(toks[:, k], dim=-1)
                orders = (z @ gz.T).argsort(dim=1, descending=True)
                from arch_common import topk_metrics
                per.append({key: topk_metrics(orders[d["variants"] == v], d["labels"][d["variants"] == v])
                            for key, v in (("clean", 0), ("occluded", 1), ("local", 2))})
            res[name]["per_view"] = per
            print(variant, name, "pool", fmt(rp), "maxsim", fmt(rm), flush=True)
            for k, pk in enumerate(per):
                print("  view", k, "clean", round(pk["clean"]["top1"], 3),
                      "occluded", round(pk["occluded"]["top1"], 3),
                      "local", round(pk["local"]["top1"], 3))
        out[variant] = res
    dest = ROOT / "runs" / "view_arch" / "ablation.json"
    dest.write_text(json.dumps(out, indent=2))
    print("saved", dest)


if __name__ == "__main__":
    main()
