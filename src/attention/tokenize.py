"""Turning raw token features into X = [content | position].

The content embedding is task-agnostic and fitted once per domain, before any
context mode is trained: whitened PCA of the per-token features for audio and
images, and an SVD of word co-occurrence (PPMI) for text. Every context mode
then sees the same X, so Act 1 can show one X and four ways of using it, and
no mode can win by training an embedding suited to itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PCA:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray  # [f, k], whitened

    @classmethod
    def fit(cls, feats: np.ndarray, k: int) -> "PCA":
        f = feats.reshape(-1, feats.shape[-1]).astype(np.float64)
        mean = f.mean(0)
        scale = f.std(0)
        scale[scale < 1e-8] = 1.0
        z = (f - mean) / scale
        evals, evecs = np.linalg.eigh(np.cov(z, rowvar=False))
        order = np.argsort(evals)[::-1][:k]
        comps = evecs[:, order] / np.sqrt(np.maximum(evals[order], 1e-12))
        return cls(mean, scale, comps)

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        return (((feats - self.mean) / self.scale) @ self.components).astype(np.float32)


@dataclass
class WordVectors:
    table: np.ndarray  # [vocab, k]

    @classmethod
    def fit(cls, sentences: list[np.ndarray], vocab_size: int, k: int) -> "WordVectors":
        counts = np.zeros((vocab_size, vocab_size))
        for s in sentences:
            u = np.unique(s)
            counts[np.ix_(u, u)] += 1
        np.fill_diagonal(counts, 0)
        total = counts.sum()
        row = counts.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(counts * total / (row * row.T))
        ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
        u, s, _ = np.linalg.svd(ppmi)
        table = u[:, :k] * np.sqrt(s[:k])
        table = (table - table.mean(0)) / table.std(0)
        return cls(table.astype(np.float32))

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        return self.table[ids]


def positions(layout: str, shape: tuple[int, ...], p: int) -> np.ndarray:
    """Fixed sinusoidal position dims, [n, p]."""
    if p == 0:
        return np.zeros((int(np.prod(shape)), 0), dtype=np.float32)
    if p != 2:
        raise ValueError("only p = 0 or 2 is implemented")
    if layout == "seq":
        (n,) = shape
        a = 2 * np.pi * np.arange(n) / n
        return np.stack([np.cos(a), np.sin(a)], -1).astype(np.float32)
    rows, cols = shape
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return np.stack([np.cos(np.pi * (r.ravel() + 0.5) / rows), np.cos(np.pi * (c.ravel() + 0.5) / cols)], -1).astype(np.float32)
