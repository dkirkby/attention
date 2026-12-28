"""Audio candidate (preferred): a heartbeat.

A 2 s phonocardiogram-like clip cut into 16 frames of 0.125 s. Each beat is a
first sound S1 followed, after the systole, by a second sound S2; the diastole
before the next S1 is longer. The two sounds overlap acoustically, so a frame
holding one sound onset is ambiguous alone; the timing of the neighbouring
sounds decides. The target is the frame holding one sound's onset; the label is
whether it is S1 or S2.

The worry this candidate exists to test: the rhythm is regular and the evidence
sits next door, so a local window may do as well as attention.
"""

from __future__ import annotations

import numpy as np

from .base import Batch, Spec

SPEC = Spec(name="heartbeat", domain="audio", classes=("S1", "S2"), layout="seq", shape=(16,))

SR = 4000
FRAME = 500  # 0.125 s
N_FRAMES = SPEC.shape[0]
DURATION = N_FRAMES * FRAME / SR
HEART_RATE = (55.0, 110.0)  # beats per minute
NOISE = 0.05

S1 = dict(freq=(30.0, 70.0), dur=(0.10, 0.15), amp=(0.6, 1.0))
S2 = dict(freq=(40.0, 80.0), dur=(0.08, 0.12), amp=(0.5, 0.9))

_win = np.hanning(FRAME)
_freqs = np.fft.rfftfreq(FRAME, 1 / SR)
_band = (_freqs >= 16) & (_freqs <= 200)
N_SUB = 5


def _burst(wave, t0, freq, dur, amp):
    i0 = int(round(t0 * SR))
    m = int(round(dur * SR))
    t = np.arange(m) / SR
    b = amp * np.sin(np.pi * t / dur) ** 2 * np.sin(2 * np.pi * freq * t)
    lo, hi = max(i0, 0), min(i0 + m, wave.size)
    if hi > lo:
        wave[lo:hi] += b[lo - i0 : hi - i0]


def features(wave: np.ndarray) -> np.ndarray:
    """[..., 8000] waveform -> [..., 16, 29]: band log-spectrum + sub-window log-energy."""
    frames = wave.reshape(*wave.shape[:-1], N_FRAMES, FRAME)
    spec = np.abs(np.fft.rfft(frames * _win, axis=-1))[..., _band]
    sub = frames.reshape(*frames.shape[:-1], N_SUB, FRAME // N_SUB)
    rms = np.sqrt((sub**2).mean(-1))
    return np.concatenate([np.log(1e-3 + spec), np.log(1e-3 + rms)], -1).astype(np.float32)


def generate(n: int, rng: np.random.Generator, payload: bool = False) -> Batch:
    waves = rng.normal(0.0, NOISE, (n, N_FRAMES * FRAME))
    target = np.zeros(n, dtype=np.int64)
    label = np.zeros(n, dtype=np.int64)
    hr = rng.uniform(*HEART_RATE, n)
    for i in range(n):
        period = 60.0 / hr[i]
        systole = 0.33 * np.sqrt(period)
        t = rng.uniform(-period, 0.0)
        events = []
        while t < DURATION:
            events.append((t, 0))
            events.append((t + systole, 1))
            t += period
        for t0, which in events:
            p = S1 if which == 0 else S2
            _burst(waves[i], t0, rng.uniform(*p["freq"]), rng.uniform(*p["dur"]), rng.uniform(*p["amp"]))
        # Target: one onset in frames 2..13, so the frame has neighbours on both sides.
        ok = [(t0, w) for t0, w in events if 2 <= int(t0 * SR) // FRAME <= N_FRAMES - 3]
        t0, w = ok[rng.integers(len(ok))]
        target[i] = int(t0 * SR) // FRAME
        label[i] = w
    extra = {"heart_rate": hr, **({"wave": waves.astype(np.float32)} if payload else {})}
    return Batch(feats=features(waves), target=target, label=label, extra=extra)
