"""Round 11 S1 ASV: ShapeHead (query-only visible-alpha + occlusion predictor).

New, self-contained module (does NOT modify pair_verifier.py / train_pair_verifier.py
/ eval_pair_verifier.py / augment.py / etc.).

Input : query RGB [B, 3, 64, 64] in [0, 1].
Output: two 32x32 logit maps (cell = 2px on the 64px canvas):
    alpha_logit [B, 1, 32, 32]   a_vis = sigmoid(alpha_logit) = P(foreground & visible)
    occ_logit   [B, 1, 32, 32]   o     = sigmoid(occ_logit)   = P(occluded / non-icon)

Architecture (pre-registered, see team/designs/round11_s1_asv.md):
    conv3x3 3->16 stride 2 + GroupNorm(8) + SiLU   -> [B,16,32,32]
    conv3x3 16->24 stride 1 + GroupNorm(8) + SiLU  -> [B,24,32,32]
    conv3x3 24->24 stride 1 + GroupNorm(8) + SiLU  -> [B,24,32,32]
    conv1x1 24->2                                  -> [B,2,32,32]
No BatchNorm (deterministic train/eval, safe for tiny batches and offline use);
independent from EPhi (no shared parameters or gradients in Phase 0).
"""

import torch
import torch.nn as nn

DEFAULT_CFG = {
    "hidden": [16, 24, 24],
    "groups": 8,
    "out_side": 32,
    "out_ch": 2,
}


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _conv_gn_silu(cin, cout, stride=1, groups=8):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(groups, cout),
        nn.SiLU(inplace=True),
    )


class ShapeHead(nn.Module):
    def __init__(self, hidden=DEFAULT_CFG["hidden"], groups=DEFAULT_CFG["groups"]):
        super().__init__()
        h0, h1, h2 = [int(h) for h in hidden]
        self.hidden = [h0, h1, h2]
        self.groups = int(groups)
        self.out_side = int(DEFAULT_CFG["out_side"])
        self.conv1 = _conv_gn_silu(3, h0, stride=2, groups=self.groups)   # 32x32
        self.conv2 = _conv_gn_silu(h0, h1, stride=1, groups=self.groups)
        self.conv3 = _conv_gn_silu(h1, h2, stride=1, groups=self.groups)
        self.out_conv = nn.Conv2d(h2, int(DEFAULT_CFG["out_ch"]), 1, bias=True)
        self.cfg = {
            "hidden": list(self.hidden),
            "groups": self.groups,
            "out_side": self.out_side,
            "out_ch": int(DEFAULT_CFG["out_ch"]),
        }
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: [B,3,64,64] -> (alpha_logit [B,1,32,32], occ_logit [B,1,32,32])."""
        h = self.conv1(x)
        h = self.conv2(h)
        h = self.conv3(h)
        y = self.out_conv(h)
        alpha_logit = y[:, 0:1]
        occ_logit = y[:, 1:2]
        return alpha_logit, occ_logit

    def forward_probs(self, x):
        """Convenience: returns (a_vis, o) = sigmoid logits. Caller handles no_grad."""
        alpha_logit, occ_logit = self.forward(x)
        return torch.sigmoid(alpha_logit), torch.sigmoid(occ_logit)


def save_shape_ckpt(path, model, extra=None):
    blob = {"model": model.state_dict(), "cfg": dict(model.cfg)}
    if extra:
        blob.update(extra)
    torch.save(blob, str(path))
    return path


def load_shape_ckpt(path, device=None):
    ckpt = torch.load(str(path), map_location=device if device is not None else "cpu")
    cfg = ckpt.get("cfg") or dict(DEFAULT_CFG)
    kwargs = {k: cfg[k] for k in ("hidden", "groups") if k in cfg}
    model = ShapeHead(**kwargs)
    model.load_state_dict(ckpt["model"])
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, ckpt
