"""Audio candidate (fallback): tension or resolution.

A melody of 16 equal notes (0.2 s each). The target note has pitch class P. The
melody is in one of two major keys that both contain P: the key of P itself, where
P is the tonic (resolution), or the key a fourth above, where P is the dominant
(tension). The two scales share six pitch classes and differ in one: the key of P
has P-1 (its leading tone), the other has P-2 (its fourth degree). Exactly one
note in the melody carries that difference, anywhere; the rest are shared
notes, so they are distractors that say nothing about which key it is.
"""

from __future__ import annotations

import numpy as np

from .base import Batch, Spec

SPEC = Spec(name="music", domain="audio", classes=("resolution", "tension"), layout="seq", shape=(16,))

SR = 8000
SLOT = 1600  # 0.2 s per note
N_NOTES = SPEC.shape[0]
NOTE_DUR = 0.18
HARMONICS = np.array([1.0, 0.5, 0.3, 0.15])
NOISE = 0.01
SHARED = np.array([0, 2, 4, 5, 7, 9])  # pitch classes common to both keys, relative to P

_t = np.arange(SLOT) / SR
_env = np.where(_t < NOTE_DUR, np.minimum(_t / 0.01, 1.0) * np.exp(-_t / 0.12), 0.0)
_win = np.hanning(SLOT)
_freqs = np.fft.rfftfreq(SLOT, 1 / SR)
_use = (_freqs >= 100) & (_freqs <= 2000)
_pc = np.zeros(_freqs.size, dtype=np.int64)
_pc[_use] = np.round(12 * np.log2(_freqs[_use] / 440.0) + 69).astype(np.int64) % 12


def tone(midi: np.ndarray, amp: np.ndarray) -> np.ndarray:
    """[...] MIDI numbers and amplitudes -> [..., SLOT] notes."""
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    h = np.arange(1, HARMONICS.size + 1)
    phase = 2 * np.pi * f0[..., None, None] * h[:, None] * _t
    return amp[..., None] * _env * (HARMONICS[:, None] * np.sin(phase)).sum(-2)


def features(notes: np.ndarray) -> np.ndarray:
    """[..., 16, SLOT] -> [..., 16, 13]: normalised chroma + log energy."""
    power = np.abs(np.fft.rfft(notes * _win, axis=-1)) ** 2
    chroma = np.zeros((*power.shape[:-1], 12))
    for pc in range(12):
        chroma[..., pc] = power[..., _use & (_pc == pc)].sum(-1)
    chroma /= chroma.sum(-1, keepdims=True) + 1e-12
    energy = np.log(1e-6 + (notes**2).mean(-1))
    return np.concatenate([chroma, energy[..., None]], -1).astype(np.float32)


def generate(n: int, rng: np.random.Generator, payload: bool = False) -> Batch:
    p = rng.integers(0, 12, n)  # target pitch class
    label = rng.integers(0, 2, n)  # 0: key of P (resolution), 1: P is the dominant (tension)
    target = rng.integers(0, N_NOTES, n)
    rel = SHARED[rng.integers(0, SHARED.size, (n, N_NOTES))]
    rows = np.arange(n)
    rel[rows, target] = 0
    decisive = (target + rng.integers(1, N_NOTES, n)) % N_NOTES  # any slot but the target
    rel[rows, decisive] = np.where(label == 0, -1, -2)
    pcs = (p[:, None] + rel) % 12
    midi = 60 + pcs
    amp = rng.uniform(0.5, 0.7, (n, N_NOTES))
    notes = tone(midi, amp) + rng.normal(0.0, NOISE, (n, N_NOTES, SLOT))
    extra = {"pc": pcs, "decisive": decisive}
    if payload:
        extra["wave"] = notes.reshape(n, -1).astype(np.float32)
    return Batch(feats=features(notes), target=target, label=label, extra=extra)


def evidence(b: Batch) -> np.ndarray:
    """[n, tokens] mask of the tokens that decide the label: the decisive note."""
    mask = np.zeros(b.feats.shape[:2], dtype=bool)
    mask[np.arange(len(mask)), b.extra["decisive"]] = True
    return mask
