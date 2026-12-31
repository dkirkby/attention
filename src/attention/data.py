"""Fixed splits, the task-agnostic tokenizer, and X, shared by Stage 0 and training.

Every split comes from its own data seed, so adding a split never changes
another. `display` is a small split that also keeps the raw payloads (pixels,
waveforms, word ids) the browser shows; the display examples are drawn from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import domains
from .tokenize import PCA, WordVectors, positions

SPLITS = {"train": (16000, 1), "val": (2000, 2), "test": (4000, 3), "display": (64, 4)}  # size, data seed
CACHE_VERSION = 3  # bump when the cached arrays change shape or meaning (3: evidence masks E_*)


@dataclass(frozen=True)
class Config:
    d: int = 8
    p: int = 0
    d_k: int = 2
    d_v: int = 2
    hidden: int = 64
    epochs: int = 60
    batch: int = 256
    lr: float = 3e-3


def dims(name: str, cfg: Config) -> int:
    """d for a candidate: the config's, unless its module sets its own D."""
    return getattr(domains.CANDIDATES[name], "D", cfg.d)


def word_vectors(mod, k: int) -> WordVectors:
    """Text's fixed table, one row of k numbers per word, fitted on the background corpus."""
    return WordVectors.fit(mod.background_corpus(50000, np.random.default_rng([1000, 9])), len(mod.VOCAB), k)


def build(name: str, cfg: Config, cache: Path) -> dict[str, np.ndarray]:
    """X, targets, labels and evidence masks per split (plus display payloads), cached as .npz.

    The cache key does not see generator constants: clear the cache after
    changing a generator.
    """
    d = dims(name, cfg)
    path = cache / f"{name}-d{d}-p{cfg.p}-v{CACHE_VERSION}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    mod = domains.CANDIDATES[name]
    spec = mod.SPEC
    raw = {s: mod.generate(n, np.random.default_rng([1000, seed]), payload=(s == "display"))
           for s, (n, seed) in SPLITS.items()}
    dc = d - cfg.p
    if spec.domain == "text":
        embed = word_vectors(mod, dc)
    else:
        embed = PCA.fit(raw["train"].feats, dc)
    pos = positions(spec.layout, spec.shape, cfg.p)
    out: dict[str, np.ndarray] = {}
    for s, b in raw.items():
        content = embed(b.feats)
        out[f"X_{s}"] = np.concatenate([content, np.broadcast_to(pos, (*content.shape[:2], cfg.p))], -1)
        out[f"t_{s}"], out[f"y_{s}"] = b.target, b.label
        if hasattr(mod, "evidence"):  # which tokens decide the label (Stage 3's findability check)
            out[f"E_{s}"] = mod.evidence(b)
    for k, v in raw["display"].extra.items():
        out[f"display_{k}"] = np.asarray(v)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out
