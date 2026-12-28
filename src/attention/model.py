"""One architecture, four kinds of context (PLAN.md section 3.2).

For target token t every mode computes z_t = sum_j alpha_tj V_j with V = X W_V,
and a small readout MLP classifies [x_t, z_t]. The modes differ only in alpha:

- alone:     one-hot at t
- uniform:   1/n everywhere
- local:     learned weights per relative offset inside a fixed neighbourhood
             (a convolution), renormalised where the neighbourhood is clipped
- attention: softmax(q_t K^T / sqrt(d_k)), Q = X W_Q, K = X W_K
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

MODES = ("alone", "uniform", "local", "attention")


def neighbours(layout: str, shape: tuple[int, ...], radius: int) -> np.ndarray:
    """[n, n_offsets] token index of each offset around each token, -1 outside."""
    if layout == "seq":
        (n,) = shape
        offs = np.arange(-radius, radius + 1)
        idx = np.arange(n)[:, None] + offs[None, :]
        return np.where((idx >= 0) & (idx < n), idx, -1)
    rows, cols = shape
    d = np.arange(-radius, radius + 1)
    dr, dc = (a.ravel() for a in np.meshgrid(d, d, indexing="ij"))
    r, c = np.divmod(np.arange(rows * cols), cols)
    rr, cc = r[:, None] + dr, c[:, None] + dc
    ok = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
    return np.where(ok, rr * cols + cc, -1)


class ContextModel(nn.Module):
    def __init__(self, mode: str, d: int, d_k: int, d_v: int, n_classes: int, n_tokens: int,
                 nbr: np.ndarray | None = None, hidden: int = 64):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.d_k, self.n = mode, d_k, n_tokens
        self.W_V = nn.Linear(d, d_v, bias=False)
        if mode == "attention":
            self.W_Q = nn.Linear(d, d_k, bias=False)
            self.W_K = nn.Linear(d, d_k, bias=False)
        if mode == "local":
            self.register_buffer("nbr", torch.as_tensor(nbr, dtype=torch.long))
            self.offset_logits = nn.Parameter(torch.zeros(nbr.shape[1]))
        self.readout = nn.Sequential(nn.Linear(d + d_v, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))

    def alpha(self, X: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, n, _ = X.shape
        if self.mode == "alone":
            return nn.functional.one_hot(t, n).to(X.dtype)
        if self.mode == "uniform":
            return X.new_full((B, n), 1.0 / n)
        if self.mode == "local":
            idx = self.nbr[t]  # [B, n_off]
            valid = idx >= 0
            logits = self.offset_logits.expand_as(idx).masked_fill(~valid, -math.inf)
            w = torch.softmax(logits, -1)
            return X.new_zeros(B, n).scatter_add(1, idx.clamp(min=0), w * valid)
        q = self.W_Q(X[torch.arange(B), t])  # [B, d_k]
        k = self.W_K(X)  # [B, n, d_k]
        return torch.softmax((k @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d_k), -1)

    def forward(self, X: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.alpha(X, t)
        z = (a.unsqueeze(-1) * self.W_V(X)).sum(1)
        xt = X[torch.arange(X.shape[0]), t]
        return self.readout(torch.cat([xt, z], -1)), a
