"""Candidate-conditioned reranker for full-screenshot attention retrieval.

The global attention head first proposes top-K gallery candidates.  This module
then compares the attended query patch tokens with each candidate's clean-icon
tokens via cross-attention, and adds the global embedding similarity as a
residual so the reranker cannot lose the strong first-stage signal.
"""

import torch
import torch.nn as nn

from cross_attn_match import CrossAttnMatcher


class ScreenReranker(nn.Module):
    def __init__(self, dim=128, hidden=128):
        super().__init__()
        self.matcher = CrossAttnMatcher(dim=dim, hidden=hidden)
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, q_tokens, g_tokens, q_global, g_global):
        """q_tokens [B,T,D], g_tokens [B,K,Tg,D], globals [B,D] / [B,K,D]."""
        local = self.matcher(q_tokens, g_tokens)
        global_sim = (q_global[:, None, :] * g_global).sum(dim=-1)
        return local + self.alpha * global_sim
