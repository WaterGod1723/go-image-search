"""Candidate-conditioned existence / affine verifier (M4).

A shared-weight siamese encoder compares a canonical query crop with a
candidate gallery icon.  It predicts:
  * match logit (does this candidate exist in the query region?)
  * a residual box refinement relative to the front-end box.
The verifier is used to rerank the retrieval model's top-K candidates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class CandidateVerifier(nn.Module):
    def __init__(self, cond_dim=10, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(
            _block(3, 24), _block(24, 48), _block(48, 96), _block(96, 128))
        self.match = nn.Sequential(
            nn.Linear(128 * 2 * 3 + 1 + cond_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.box = nn.Sequential(
            nn.Linear(128 * 2 + cond_dim, hidden // 2),
            nn.SiLU(inplace=True),
            nn.Linear(hidden // 2, 4),
        )

    def _feat(self, x):
        h = self.encoder(x)
        f = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return F.normalize(f, dim=1, eps=1e-6)

    def forward(self, query, candidate, cond):
        qf = self._feat(query)
        cf = self._feat(candidate)
        cos = F.cosine_similarity(qf, cf, dim=1).unsqueeze(1)
        match_in = torch.cat([qf, cf, (qf - cf).abs(), cos, cond], dim=1)
        logit = self.match(match_in).squeeze(1)
        delta = 0.25 * torch.tanh(self.box(torch.cat([qf, cond], dim=1)))
        return logit, delta


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
