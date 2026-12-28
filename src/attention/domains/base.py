"""What every domain generator returns.

A task is a batch of token sequences, each with one target token whose class is
the label. `feats` are the raw per-token features the tokenizer turns into the
content part of X: float features for audio and image, word ids for text.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Spec:
    """The fixed description of a candidate domain."""

    name: str  # candidate id, e.g. "astro"
    domain: str  # "audio" | "image" | "text"
    classes: tuple[str, ...]
    layout: str  # "seq" | "grid"
    shape: tuple[int, ...]  # (n,) for seq, (rows, cols) for grid

    @property
    def n_tokens(self) -> int:
        return int(np.prod(self.shape))


@dataclass
class Batch:
    feats: np.ndarray  # [N, n, f] float32, or [N, n] int64 word ids
    target: np.ndarray  # [N] int64, index of the target token
    label: np.ndarray  # [N] int64
    extra: dict = field(default_factory=dict)  # per-candidate payloads, unused by training
