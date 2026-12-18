"""Precompute M2 front-network predictions for train/val synthetic splits."""

import argparse
from pathlib import Path

import torch

from region_front import RegionFrontNet

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def predict_dataset(model, shots, device, chunk=256):
    model.eval()
    out_all = {k: [] for k in ("box", "bg", "domain_logit", "invert_logit",
                               "presence_logit", "score", "proposals",
                               "proposal_scores", "raw_box",
                               "proposal_bg", "proposal_domain",
                               "proposal_invert", "proposal_presence")}
    n = shots.shape[0]
    for start in range(0, n, chunk):
        xb = shots[start:start + chunk].float().div(255).to(device)
        out = model.predict_best(xb)
        out_all["box"].append(out["box"].cpu())
        out_all["raw_box"].append(out["raw_box"].cpu())
        out_all["bg"].append(out["bg"].cpu())
        out_all["domain_logit"].append(out["domain_logit"].cpu())
        out_all["invert_logit"].append(out["invert_logit"].cpu())
        out_all["presence_logit"].append(out["presence_logit"].cpu())
        out_all["score"].append(out["score"].cpu())
        out_all["proposals"].append(out["proposals"].cpu())
        out_all["proposal_scores"].append(out["proposal_scores"].cpu())
        out_all["proposal_bg"].append(out["proposal_bg"].cpu())
        out_all["proposal_domain"].append(out["proposal_domain"].cpu())
        out_all["proposal_invert"].append(out["proposal_invert"].cpu())
        out_all["proposal_presence"].append(out["proposal_presence"].cpu())
    return {k: torch.cat(v, 0) for k, v in out_all.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/region_front/best.pt")
    parser.add_argument("--data", default="data_screens_v4")
    parser.add_argument("--out-dir", default="runs/region_front")
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = RegionFrontNet().to(device)
    ckpt = torch.load(ROOT / args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.ckpt} epoch {ckpt.get('epoch')} device={device}", flush=True)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        data = torch.load(ROOT / args.data / f"{split}.pt", map_location="cpu")
        preds = predict_dataset(model, data["shots"], device)
        torch.save(preds, out_dir / f"preds_{split}.pt")
        print(split, {k: tuple(v.shape) for k, v in preds.items()}, flush=True)


if __name__ == "__main__":
    main()
