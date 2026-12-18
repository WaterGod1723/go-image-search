"""Part-aware multi-scale icon encoder.

Compared with the earlier SmallIconCNN used only at the final 4x4 stage, this
model keeps an 8x8 fused feature map (stage3 + upsampled stage4) and exposes
64 local tokens.  The global embedding still uses GeM pooling on stage4.  The
model is initialized from the existing full-icon encoder so only the new
multi-scale token path starts from scratch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GeM, conv_bn


class PartAwareIconNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), emb_dim=128, token_dim=128):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stem = conv_bn(3, c1, stride=2)
        self.stage1 = nn.Sequential(conv_bn(c1, c1), conv_bn(c1, c1))
        self.stage2 = nn.Sequential(conv_bn(c1, c2, stride=2),
                                    conv_bn(c2, c2))
        self.stage3 = nn.Sequential(conv_bn(c2, c3, stride=2),
                                    conv_bn(c3, c3))
        self.stage4 = nn.Sequential(conv_bn(c3, c4, stride=2),
                                    conv_bn(c4, c4))
        self.pool = GeM()
        self.projector = nn.Sequential(
            nn.Linear(c4, c4),
            nn.BatchNorm1d(c4),
            nn.SiLU(inplace=True),
            nn.Linear(c4, emb_dim),
        )
        self.emb_dim = emb_dim
        self.token_dim = token_dim
        self.lat3 = nn.Conv2d(c3, token_dim, 1, bias=False)
        self.lat4 = nn.Conv2d(c4, token_dim, 1, bias=False)
        self.token_fuse = nn.Sequential(
            nn.Conv2d(token_dim * 2, token_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, token_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(token_dim, token_dim, 1, bias=False),
            nn.GroupNorm(8, token_dim),
            nn.SiLU(inplace=True),
        )

    def features(self, x):
        h = self.stem(x)
        h = self.stage1(h)
        f2 = self.stage2(h)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f2, f3, f4

    def encode(self, x):
        _, f3, f4 = self.features(x)
        z = F.normalize(self.projector(self.pool(f4)), dim=-1)
        t3 = self.lat3(f3)                                   # [B,D,8,8]
        t4 = F.interpolate(self.lat4(f4), size=t3.shape[-2:],
                           mode="bilinear", align_corners=False)
        tok = self.token_fuse(torch.cat([t3, t4], dim=1))
        tok = F.normalize(tok.flatten(2).transpose(1, 2), dim=-1)  # [B,64,D]
        return z, tok

    def forward(self, x):
        return self.encode(x)[0]


def load_part_aware_from_base(ckpt_path, device):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state["model"]
    model = PartAwareIconNet(
        token_dim=int(sd["token_proj.weight"].shape[0]),
    ).to(device)
    own = model.state_dict()
    copied = []
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape and k != "token_proj.weight":
            own[k] = v
            copied.append(k)
    # The old token_proj is exactly the new stage4 lateral 1x1 projection.
    if "token_proj.weight" in sd:
        own["lat4.weight"] = sd["token_proj.weight"]
        if "lat4.bias" in own and "token_proj.bias" in sd:
            own["lat4.bias"] = sd["token_proj.bias"]
        copied.append("token_proj->lat4")
    model.load_state_dict(own)
    return model, copied
