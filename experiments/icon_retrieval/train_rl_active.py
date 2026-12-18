"""Train active-cropping policy: oracle behavior cloning + PPO."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from arch_common import load_encoder
from rl_active import (
    ActiveCropPolicy, MAX_STEPS, STOP_ACTION, collect_episodes, encode_gallery,
    evaluate_fixed_grid, evaluate_policy, evaluate_single_box, load_rl_split,
    summarize,
)
from train_views_adapt import load_gallery_images

ROOT = Path(__file__).resolve().parent


def fmt(m):
    return (f"top1={m['top1']:.3f} top5={m['top5']:.3f} "
            f"mrr={m['mrr']:.3f} steps={m.get('avg_steps', 0):.2f}")


def collect_bc(encoder, data, gallery_z, device, queries, batch=128):
    ins, acts, masks = [], [], []
    for s in range(0, len(queries), batch):
        idx = torch.tensor(queries[s:s + batch], dtype=torch.long)
        out = collect_episodes(
            encoder, data["shots_f"][idx], data["gt_boxes"][idx],
            data["labels"][idx], gallery_z, device, policy=None, oracle=True)
        ins.append(out["inputs"])
        acts.append(out["actions"])
        masks.append(out["mask"])
    return torch.cat(ins), torch.cat(acts), torch.cat(masks)


def evaluate_val(encoder, policy, data, gallery_z, device, batch=256):
    return evaluate_policy(
        encoder, policy, data["shots_f"], data["gt_boxes"], data["labels"],
        gallery_z, device, batch=batch, deterministic=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder-ckpt", default="runs/color_mix_ft_balanced/best.pt")
    p.add_argument("--data-dir", default="data_rl")
    p.add_argument("--out-dir", default="runs/rl_active")
    p.add_argument("--bc-epochs", type=int, default=6)
    p.add_argument("--ppo-iters", type=int, default=12)
    p.add_argument("--ppo-queries", type=int, default=2048)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-weight", type=float, default=0.5)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = load_encoder(ROOT / args.encoder_ckpt, device)
    for q in enc.parameters():
        q.requires_grad_(False)
    enc.eval()

    train = load_rl_split(ROOT / args.data_dir / "train.pt")
    val = load_rl_split(ROOT / args.data_dir / "val.pt")
    test = load_rl_split(ROOT / args.data_dir / "test.pt")
    gal_tr = encode_gallery(enc, load_gallery_images("train"), device)
    gal_va = encode_gallery(enc, load_gallery_images("val"), device)
    gal_te = encode_gallery(enc, load_gallery_images("test"), device)
    print(f"data train={len(train['labels'])} val={len(val['labels'])} "
          f"test={len(test['labels'])} galleries={len(gal_tr)}/{len(gal_va)}/{len(gal_te)} "
          f"device={device}", flush=True)

    # Baselines that do not need a policy.
    full_va = evaluate_single_box(
        enc, val["shots_f"], torch.tensor([0.0, 0.0, 1.0, 1.0]).repeat(len(val["labels"]), 1),
        val["labels"], gal_va, device)
    oracle_va = evaluate_single_box(
        enc, val["shots_f"], val["gt_boxes"], val["labels"], gal_va, device)
    grid1_va = evaluate_fixed_grid(enc, val["shots_f"], val["labels"], gal_va, device, levels=1)
    grid2_va = evaluate_fixed_grid(enc, val["shots_f"], val["labels"], gal_va, device, levels=2)
    top_box = torch.tensor([0.25, 0.0, 0.75, 0.5]).repeat(len(val["labels"]), 1)
    top_va = evaluate_single_box(enc, val["shots_f"], top_box, val["labels"], gal_va, device)
    print(f"val full        {fmt(full_va)}", flush=True)
    print(f"val oracle      {fmt(oracle_va)}", flush=True)
    print(f"val top-center  {fmt(top_va)}", flush=True)
    print(f"val grid1(9)    {fmt(grid1_va)}", flush=True)
    print(f"val grid2(81)   {fmt(grid2_va)}", flush=True)

    policy = ActiveCropPolicy().to(device)
    n_train = len(train["labels"])
    queries = list(range(n_train))
    if args.bc_epochs > 0:
        random.shuffle(queries)
        t0 = time.time()
        bc_in, bc_act, bc_mask = collect_bc(
            enc, train, gal_tr, device, queries, batch=args.batch)
        print(f"BC data {tuple(bc_in.shape)} in {time.time() - t0:.1f}s; "
              f"stop_rate={float((bc_act[bc_mask] == STOP_ACTION).float().mean()):.3f}",
              flush=True)
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
        n = bc_in.shape[0]
        for ep in range(args.bc_epochs):
            policy.train()
            perm = torch.randperm(n)
            tot, cnt = 0.0, 0
            for s in range(0, n, 256):
                idx = perm[s:s + 256]
                inp = bc_in[idx].to(device)
                act = bc_act[idx].to(device)
                msk = bc_mask[idx].to(device)
                logits, _ = policy.forward_sequence(inp, msk)
                loss = F.cross_entropy(logits[msk], act[msk])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                tot += float(loss) * int(msk.sum())
                cnt += int(msk.sum())
            m = evaluate_val(enc, policy, val, gal_va, device)
            print(f"BC epoch {ep + 1}/{args.bc_epochs} loss={tot / max(cnt, 1):.3f} val {fmt(m)}",
                  flush=True)
        torch.save({"model": policy.state_dict(), "args": vars(args)}, out_dir / "bc.pt")
    else:
        bc_m = evaluate_val(enc, policy, val, gal_va, device)
        print(f"BC skipped; random val {fmt(bc_m)}", flush=True)
    bc_val = evaluate_val(enc, policy, val, gal_va, device)
    bc_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    best_m = bc_val
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_tag = "bc"
    # PPO rollouts are sampled on-policy.  Each iteration uses a fresh subset
    # of the train queries; gallery is fixed.
    for it in range(args.ppo_iters):
        t0 = time.time()
        subset = torch.randperm(n_train)[:min(args.ppo_queries, n_train)].tolist()
        rollout = []
        for s in range(0, len(subset), args.batch):
            idx = torch.tensor(subset[s:s + args.batch], dtype=torch.long)
            out = collect_episodes(
                enc, train["shots_f"][idx], train["gt_boxes"][idx],
                train["labels"][idx], gal_tr, device,
                policy=policy, deterministic=False)
            rollout.append(out)
        keys = ("inputs", "actions", "mask", "logp", "values", "returns")
        merged = {k: torch.cat([r[k] for r in rollout], 0) for k in keys}
        n = merged["inputs"].shape[0]
        inp = merged["inputs"]; act = merged["actions"]; msk = merged["mask"]
        old_logp = merged["logp"]; old_val = merged["values"]; ret = merged["returns"]
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
        for pe in range(args.ppo_epochs):
            policy.train()
            perm = torch.randperm(n)
            for s in range(0, n, args.batch):
                idx = perm[s:s + args.batch]
                b_in = inp[idx].to(device); b_act = act[idx].to(device)
                b_msk = msk[idx].to(device)
                b_old = old_logp[idx].to(device); b_ret = ret[idx].to(device)
                b_val = old_val[idx].to(device)
                logits, vals = policy.forward_sequence(b_in, b_msk)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(b_act)
                adv = b_ret - b_val
                # Normalize over valid transitions only.
                av = adv[b_msk]
                adv = (adv - av.mean()) / (av.std(unbiased=False) + 1e-8)
                ratio = (new_logp - b_old).exp()
                surr1 = ratio * adv
                surr2 = ratio.clamp(1 - args.clip, 1 + args.clip) * adv
                actor = -torch.minimum(surr1, surr2)[b_msk].mean()
                value = 0.5 * ((vals - b_ret) ** 2)[b_msk].mean()
                ent = dist.entropy()[b_msk].mean()
                loss = actor + args.vf_weight * value - args.entropy * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
        m = evaluate_val(enc, policy, val, gal_va, device)
        print(f"PPO iter {it + 1}/{args.ppo_iters} val {fmt(m)} "
              f"rollout={len(subset)} time={time.time() - t0:.1f}s", flush=True)
        if m["top1"] > best_m["top1"] or (
                abs(m["top1"] - best_m["top1"]) < 1e-9 and
                m.get("avg_steps", 0) < best_m.get("avg_steps", 99)):
            best_m = m
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            best_tag = f"ppo{it + 1}"
            torch.save({"model": best_state, "args": vars(args),
                        "val": best_m, "tag": best_tag}, out_dir / "best.pt")
    # If BC was best, write it as best.pt too.
    if best_tag == "bc":
        torch.save({"model": best_state, "args": vars(args),
                    "val": best_m, "tag": "bc"}, out_dir / "best.pt")
    policy.load_state_dict(best_state)
    policy.eval()

    results = {
        "args": vars(args),
        "baselines": {},
        "bc": {"val": bc_val},
        "rl": {"val": best_m, "best_tag": best_tag},
    }
    # Evaluate release baselines on test only after selection is frozen.
    full_te = evaluate_single_box(
        enc, test["shots_f"], torch.tensor([0.0, 0.0, 1.0, 1.0]).repeat(len(test["labels"]), 1),
        test["labels"], gal_te, device)
    oracle_te = evaluate_single_box(
        enc, test["shots_f"], test["gt_boxes"], test["labels"], gal_te, device)
    grid1_te = evaluate_fixed_grid(enc, test["shots_f"], test["labels"], gal_te, device, levels=1)
    grid2_te = evaluate_fixed_grid(enc, test["shots_f"], test["labels"], gal_te, device, levels=2)
    top_box = torch.tensor([0.25, 0.0, 0.75, 0.5]).repeat(len(test["labels"]), 1)
    top_te = evaluate_single_box(enc, test["shots_f"], top_box, test["labels"], gal_te, device)
    # BC checkpoint
    policy.load_state_dict(bc_state)
    policy.eval()
    bc_te = evaluate_policy(enc, policy, test["shots_f"], test["gt_boxes"],
                            test["labels"], gal_te, device)
    policy.load_state_dict(best_state)
    policy.eval()
    rl_te = evaluate_policy(enc, policy, test["shots_f"], test["gt_boxes"],
                            test["labels"], gal_te, device)
    for split, vals in (("val", {"full": full_va, "oracle": oracle_va,
                                 "top_center": top_va,
                                 "grid1": grid1_va, "grid2": grid2_va}),
                        ("test", {"full": full_te, "oracle": oracle_te,
                                  "top_center": top_te,
                                  "grid1": grid1_te, "grid2": grid2_te,
                                  "bc": bc_te, "rl": rl_te})):
        results["baselines"][split] = vals
        print(f"--- {split} ---", flush=True)
        for k, v in vals.items():
            print(f"{k:8s} {fmt(v)}", flush=True)
    results["bc"]["test"] = bc_te
    results["rl"]["test"] = rl_te
    (out_dir / "eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("saved", out_dir / "eval.json", flush=True)


if __name__ == "__main__":
    main()
