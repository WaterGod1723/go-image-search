"""Active-cropping policy for icon retrieval.

A frozen icon encoder scores the current glimpse against the gallery.  A small
GRU policy chooses one of the nine sub-cells (or STOP) until it has either
stopped or reached the four-step budget.  The policy is warmed up with oracle
crop actions and then fine-tuned with PPO using retrieval reward minus a
per-step cost.
"""

import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

NUM_CELLS = 3
N_ACTIONS = 10
STOP_ACTION = 9
MAX_STEPS = 4
TOPK_VIEW = 8
ENCODE_MARGIN = 0.10
STEP_COST = 0.05
REWARD_TOP1 = 1.0
REWARD_TOP5 = 0.3
REWARD_WRONG = -0.2


def box_iou(a, b):
    """IoU for xyxy boxes.

    a: [B,4] and b: [B,4] -> [B]
    a: [B,1,4] and b: [B,N,4] -> [B,N]
    """
    a2 = (a.ndim == 2)
    b2 = (b.ndim == 2)
    if a2:
        a = a[:, None, :]
    if b2:
        b = b[:, None, :]
    x0 = torch.maximum(a[..., 0], b[..., 0])
    y0 = torch.maximum(a[..., 1], b[..., 1])
    x1 = torch.minimum(a[..., 2], b[..., 2])
    y1 = torch.minimum(a[..., 3], b[..., 3])
    inter = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    area_a = ((a[..., 2] - a[..., 0]).clamp(min=0) *
              (a[..., 3] - a[..., 1]).clamp(min=0))
    area_b = ((b[..., 2] - b[..., 0]).clamp(min=0) *
              (b[..., 3] - b[..., 1]).clamp(min=0))
    out = inter / (area_a + area_b - inter).clamp(min=1e-6)
    if a2 or b2:
        out = out.squeeze(-1)
    return out


def cell_boxes(boxes, cells=NUM_CELLS, window=0.5):
    """Nine half-size glimpse windows centered at 1/4, 1/2, 3/4.

    A 3x3 grid of full-size sub-cells would zoom by 3x per step, which is too
    aggressive for 20-50px icons on a 128px screenshot.  Half-size windows
    zoom by 2x and still keep the action space at nine discrete choices.
    """
    x0, y0, x1, y1 = boxes.unbind(-1)
    cw, ch = x1 - x0, y1 - y0
    out = []
    for r in range(cells):
        for c in range(cells):
            cx = (c + 1.0) / (cells + 1.0)
            cy = (r + 1.0) / (cells + 1.0)
            bx0 = x0 + (cx - window / 2.0) * cw
            bx1 = x0 + (cx + window / 2.0) * cw
            by0 = y0 + (cy - window / 2.0) * ch
            by1 = y0 + (cy + window / 2.0) * ch
            out.append(torch.stack([
                bx0.clamp(0, 1), by0.clamp(0, 1),
                bx1.clamp(0, 1), by1.clamp(0, 1),
            ], dim=-1))
    return torch.stack(out, dim=1)                 # [B,9,4]


def expand_boxes(boxes, margin):
    """Expand xyxy boxes by a fraction of their width/height, clipped."""
    if margin <= 0:
        return boxes
    x0, y0, x1, y1 = boxes.unbind(-1)
    mw = (x1 - x0) * margin
    mh = (y1 - y0) * margin
    return torch.stack([
        (x0 - mw).clamp(0, 1), (y0 - mh).clamp(0, 1),
        (x1 + mw).clamp(0, 1), (y1 + mh).clamp(0, 1),
    ], dim=-1)


def crop_boxes(shots, boxes, size=64, margin=0.0):
    """Crop normalized xyxy boxes from [B,3,H,W] shots and resize."""
    b = shots.shape[0]
    boxes = expand_boxes(boxes, margin)
    x0, y0, x1, y1 = boxes.unbind(-1)
    w = (x1 - x0).clamp(min=1e-4)
    h = (y1 - y0).clamp(min=1e-4)
    theta = torch.zeros(b, 2, 3, dtype=shots.dtype, device=shots.device)
    theta[:, 0, 0] = w
    theta[:, 1, 1] = h
    theta[:, 0, 2] = x0 + x1 - 1.0
    theta[:, 1, 2] = y0 + y1 - 1.0
    grid = F.affine_grid(theta, size=(b, 3, size, size), align_corners=False)
    return F.grid_sample(shots, grid, mode="bilinear", padding_mode="border",
                         align_corners=False)


@torch.no_grad()
def encode_crops(encoder, shots, boxes, device, size=64, batch=256, margin=None):
    """Encode a batch of crops and return CPU L2-normalized embeddings."""
    if margin is None:
        margin = ENCODE_MARGIN
    zs = []
    for s in range(0, shots.shape[0], batch):
        crops = crop_boxes(shots[s:s + batch], boxes[s:s + batch], size=size,
                           margin=margin)
        z, _ = encoder.encode(crops.to(device))
        zs.append(z.detach().float().cpu())
    return torch.cat(zs, 0)


def feature_from(z, boxes, sims, hist_best, t, last_action, max_steps=MAX_STEPS):
    """Build the per-step observation feature from the current glimpse."""
    topv, topi = sims.topk(TOPK_VIEW, dim=1)
    margin = topv[:, 0:1] - topv[:, 1:2]
    best = torch.maximum(hist_best, topv[:, 0:1])
    tfrac = torch.full((z.shape[0], 1), float(t) / max_steps, dtype=z.dtype)
    last_oh = F.one_hot(last_action, N_ACTIONS).to(z.dtype)
    feat = torch.cat([
        z.float(), boxes.float(), topv.float(), margin.float(),
        best.float(), tfrac, last_oh,
    ], dim=-1)
    return feat, best, topv, topi


class ActiveCropPolicy(nn.Module):
    """GRU over glimpse history; actor chooses a cell or STOP."""

    def __init__(self, visual_dim=128, hidden=128, n_actions=N_ACTIONS,
                 topk=TOPK_VIEW):
        super().__init__()
        self.visual_dim = visual_dim
        self.hidden = hidden
        self.raw_dim = visual_dim + 4 + topk + 1 + 1 + 1
        self.input_dim = self.raw_dim + n_actions
        self.gru = nn.GRU(self.input_dim, hidden, batch_first=True)
        self.trunk = nn.Sequential(
            nn.Linear(hidden + self.raw_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
        )
        self.actor = nn.Linear(128, n_actions)
        self.critic = nn.Linear(128, 1)

    def step(self, feat, hidden=None):
        out, h = self.gru(feat.unsqueeze(1), hidden)
        state = torch.cat([out[:, 0], feat[:, :self.raw_dim]], dim=-1)
        hstate = self.trunk(state)
        return self.actor(hstate), self.critic(hstate).squeeze(-1), h

    def forward_sequence(self, inputs, mask=None):
        b, tmax, _ = inputs.shape
        h = None
        logits, values = [], []
        for t in range(tmax):
            logit, value, h = self.step(inputs[:, t], h)
            if t == tmax - 1:
                logit = logit.clone()
                logit[:, :STOP_ACTION] = -1e9
            logits.append(logit)
            values.append(value)
        return torch.stack(logits, 1), torch.stack(values, 1)


def terminal_reward(topv, topi, labels):
    top1 = topi[:, 0] == labels
    top5 = (topi[:, :5] == labels[:, None]).any(dim=1)
    return torch.where(top1, torch.tensor(REWARD_TOP1, dtype=topv.dtype),
                       torch.where(top5, torch.tensor(REWARD_TOP5, dtype=topv.dtype),
                                   torch.tensor(REWARD_WRONG, dtype=topv.dtype)))


def oracle_action(boxes, gt_boxes, top1_correct, t):
    cand = cell_boxes(boxes)
    iou_cur = box_iou(boxes, gt_boxes)             # [B]
    iou_cand = box_iou(cand, gt_boxes)             # [B,9]
    best_iou, best_idx = iou_cand.max(dim=1)
    # Stop when the current view contains the icon with a modest amount of
    # context.  IoU-only stopping over-zooms tiny icons and yields crops with
    # no background, which the clean-icon encoder cannot match well.
    bw = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-4)
    bh = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-4)
    gw = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=1e-4)
    gh = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=1e-4)
    ratio = torch.maximum(bw, bh) / torch.maximum(gw, gh)
    x0 = torch.maximum(boxes[:, 0], gt_boxes[:, 0])
    y0 = torch.maximum(boxes[:, 1], gt_boxes[:, 1])
    x1 = torch.minimum(boxes[:, 2], gt_boxes[:, 2])
    y1 = torch.minimum(boxes[:, 3], gt_boxes[:, 3])
    inter = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    containment = inter / (gw * gh)
    stop = (((containment > 0.85) & (ratio <= 1.8)) |
            (ratio < 1.0) | (best_iou <= iou_cur + 0.02))
    action = torch.where(stop, torch.full_like(best_idx, STOP_ACTION), best_idx)
    if t == MAX_STEPS - 1:
        action = torch.full_like(action, STOP_ACTION)
    return action


@torch.no_grad()
def collect_episodes(encoder, shots, gt_boxes, labels, gallery_z, device,
                     policy=None, oracle=False, deterministic=False,
                     max_steps=MAX_STEPS, step_cost=STEP_COST):
    """Run a batch of episodes.

    Returns a dict with raw features, actions, masks, old logp/values, rewards
    and final retrieval metrics.  We store raw features rather than GRU
    hidden states, so PPO can replay the recurrent policy exactly.
    """
    if policy is not None:
        policy.eval()
    b = shots.shape[0]
    tmax = max_steps
    devices = device
    boxes = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32).repeat(b, 1)
    labels = labels.long().cpu()
    active = torch.ones(b, dtype=torch.bool)
    last_action = torch.zeros(b, dtype=torch.long)
    hist_best = torch.full((b, 1), -1.0, dtype=torch.float32)
    hidden = None
    input_dim = policy.input_dim if policy is not None else (
        ActiveCropPolicy().input_dim)
    inputs = torch.zeros(b, tmax, input_dim)
    actions = torch.zeros(b, tmax, dtype=torch.long)
    masks = torch.zeros(b, tmax, dtype=torch.bool)
    logps = torch.zeros(b, tmax)
    values = torch.zeros(b, tmax)
    rewards = torch.zeros(b, tmax)
    final_top5 = torch.zeros(b, 5, dtype=torch.long)
    final_top1 = torch.zeros(b, dtype=torch.bool)
    final_top5_hit = torch.zeros(b, dtype=torch.bool)

    for t in range(tmax):
        if not active.any():
            break
        zn = encode_crops(encoder, shots, boxes, device)
        sims = zn @ gallery_z.T
        feat, hist_best, topv, topi = feature_from(
            zn, boxes, sims, hist_best, t, last_action, max_steps=max_steps)
        if policy is not None:
            logit, value, hidden = policy.step(feat.to(device), hidden)
            if t == tmax - 1:
                logit = logit.clone()
                logit[:, :STOP_ACTION] = -1e9
            if deterministic:
                action = logit.argmax(dim=1)
                lp = F.log_softmax(logit, dim=-1).gather(
                    1, action[:, None]).squeeze(1)
            else:
                dist = Categorical(logits=logit)
                action = dist.sample()
                lp = dist.log_prob(action)
            action = action.cpu()
            logps[:, t] = lp.detach().cpu()
            values[:, t] = value.detach().cpu()
        else:
            if not oracle:
                raise ValueError("either policy or oracle=True is required")
            top1_correct = topi[:, 0] == labels
            action = oracle_action(boxes, gt_boxes, top1_correct, t)
            action = action.cpu()
        masks[:, t] = active
        inputs[:, t] = feat
        actions[:, t] = action
        stop = (action == STOP_ACTION) | (t == tmax - 1)
        stop = stop & active
        crop = (~stop) & active
        if stop.any():
            r = terminal_reward(topv, topi, labels)
            rewards[stop, t] = (r[stop] - step_cost).float()
            final_top5[stop] = topi[stop, :5]
            final_top1[stop] = topi[stop, 0] == labels[stop]
            final_top5_hit[stop] = (topi[stop, :5] == labels[stop, None]).any(1)
            active = active & (~stop)
        if crop.any():
            cand = cell_boxes(boxes)
            boxes[crop] = cand[crop, action[crop]]
            last_action[crop] = action[crop]
            rewards[crop, t] = -step_cost
    lengths = masks.sum(dim=1)
    # Return-to-go (gamma=1).  Padded steps have zero rewards and mask=False.
    returns = torch.flip(torch.cumsum(torch.flip(rewards, [1]), dim=1), [1])
    return {
        "inputs": inputs, "actions": actions, "mask": masks,
        "logp": logps, "values": values, "rewards": rewards,
        "returns": returns, "lengths": lengths,
        "final_top5": final_top5, "final_top1": final_top1,
        "final_top5_hit": final_top5_hit,
    }


def summarize(final_top1, final_top5_hit, final_top5, labels, lengths):
    ranks = torch.ones(labels.shape[0])
    hit = (final_top5 == labels[:, None])
    has = hit.any(1)
    # label is in the top-5; compute its rank; otherwise MRR is zero.
    rank_idx = hit.float().argmax(dim=1)
    ranks[has] = rank_idx[has].float() + 1.0
    return {
        "top1": float(final_top1.float().mean()),
        "top5": float(final_top5_hit.float().mean()),
        "mrr": float(((1.0 / ranks) * has.float()).mean()),
        "avg_steps": float(lengths.float().mean()),
        "n": int(labels.shape[0]),
    }


@torch.no_grad()
def evaluate_policy(encoder, policy, shots, gt_boxes, labels, gallery_z,
                    device, batch=128, deterministic=True):
    policy.eval()
    t1, t5, top5, lens = [], [], [], []
    for s in range(0, shots.shape[0], batch):
        out = collect_episodes(
            encoder, shots[s:s + batch], gt_boxes[s:s + batch],
            labels[s:s + batch], gallery_z, device,
            policy=policy, deterministic=deterministic)
        t1.append(out["final_top1"])
        t5.append(out["final_top5_hit"])
        top5.append(out["final_top5"])
        lens.append(out["lengths"])
    t1 = torch.cat(t1); t5 = torch.cat(t5); top5 = torch.cat(top5)
    lens = torch.cat(lens)
    return summarize(t1, t5, top5, labels, lens)


@torch.no_grad()
def evaluate_single_box(encoder, shots, boxes, labels, gallery_z, device,
                        batch=256):
    z = []
    for s in range(0, shots.shape[0], batch):
        z.append(encode_crops(encoder, shots[s:s + batch],
                              boxes[s:s + batch], device))
    z = torch.cat(z, 0)
    sims = z @ gallery_z.T
    top = sims.topk(5, dim=1).indices
    t1 = top[:, 0] == labels
    t5 = (top == labels[:, None]).any(1)
    return {
        "top1": float(t1.float().mean()),
        "top5": float(t5.float().mean()),
        "mrr": float((1.0 / ((top == labels[:, None]).float().argmax(1) + 1)).mul(t5).mean()),
        "n": int(labels.shape[0]),
    }


@torch.no_grad()
def evaluate_fixed_grid(encoder, shots, labels, gallery_z, device,
                        levels=1, batch=64):
    """Max-pool similarity over a fixed 3x3 (or 3x3 x 3x3) grid."""
    b = shots.shape[0]
    out_top1, out_top5, out_mrr = [], [], []
    for s in range(0, b, batch):
        sb = shots[s:s + batch]
        nb = sb.shape[0]
        boxes = torch.tensor([0.0, 0.0, 1.0, 1.0]).repeat(nb, 1)
        cand = cell_boxes(boxes)                        # [N,9,4]
        k = 9
        if levels == 2:
            cand = cell_boxes(cand.reshape(-1, 4)).reshape(nb, 81, 4)
            k = 81
        rep = sb.repeat_interleave(k, dim=0)
        z = encode_crops(encoder, rep, cand.reshape(nb * k, 4), device)
        sims = z @ gallery_z.T
        sims = sims.reshape(nb, k, -1).max(dim=1).values
        top = sims.topk(5, dim=1).indices
        labs = labels[s:s + nb]
        hit = top == labs[:, None]
        out_top1.append(top[:, 0] == labs)
        out_top5.append(hit.any(1))
        out_mrr.append((1.0 / (hit.float().argmax(1) + 1)).mul(hit.any(1).float()))
    t1 = torch.cat(out_top1); t5 = torch.cat(out_top5); mr = torch.cat(out_mrr)
    return {"top1": float(t1.float().mean()), "top5": float(t5.float().mean()),
            "mrr": float(mr.mean()), "n": int(t1.numel())}


@torch.no_grad()
def encode_gallery(encoder, images, device, batch=256):
    zs = []
    for s in range(0, images.shape[0], batch):
        z, _ = encoder.encode(images[s:s + batch].to(device))
        zs.append(z.detach().float().cpu())
    return torch.cat(zs, 0)


def load_rl_split(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    d["shots_f"] = d["shots"].float().div(255.0)
    m = d["masks"].float().div(255.0)
    d["gt_boxes"] = boxes_from_masks(m)
    return d


def boxes_from_masks(masks, threshold=0.1):
    """Normalized xyxy boxes around each icon mask."""
    b, _, h, w = masks.shape
    out = torch.zeros(b, 4, dtype=torch.float32)
    for i in range(b):
        ys, xs = torch.where(masks[i, 0] > threshold)
        if xs.numel() == 0:
            out[i] = torch.tensor([0.0, 0.0, 1.0, 1.0])
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        out[i] = torch.tensor([x0 / w, y0 / h, x1 / w, y1 / h])
    return out
