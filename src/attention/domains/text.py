"""Text candidate: which sense of an ambiguous word?

Eight ambiguous words, each with a natural and a human-made sense, and three cue
words per sense that belong to that word alone (a crane has feathers or carries
cargo; a bank has a shore or a loan). A sentence holds the target ambiguous
word with one cue, plus three or four other ambiguous words, each with a cue of
an independent sense, and filler. The other words' cues are distractors: to read
its own sense the target has to find its own cue.

Embeddings are task-agnostic: an SVD of word co-occurrence in a separate
background corpus where each sense's cues appear together.
"""

from __future__ import annotations

import numpy as np

from .base import Batch, Spec

SPEC = Spec(name="text", domain="text", classes=("natural", "human-made"), layout="seq", shape=(12,))

AMBIGUOUS = ("crane", "bank", "bat", "mouse", "seal", "jaguar", "python", "spring")
CUES = {
    "crane": (("feathers", "nest", "wings"), ("steel", "cargo", "tower")),
    "bank": (("river", "shore", "fishing"), ("loan", "cash", "deposit")),
    "bat": (("cave", "night", "fruit"), ("baseball", "swing", "inning")),
    "mouse": (("cheese", "tail", "whiskers"), ("cursor", "click", "laptop")),
    "seal": (("ice", "flippers", "ocean"), ("wax", "envelope", "stamp")),
    "jaguar": (("jungle", "spots", "prey"), ("engine", "dealer", "highway")),
    "python": (("snake", "scales", "swamp"), ("code", "programmer", "software")),
    "spring": (("water", "stream", "meadow"), ("coil", "mattress", "metal")),
}
FILLER = (
    "the", "a", "we", "they", "saw", "near", "with", "old", "big", "small",
    "yesterday", "then", "there", "was", "very", "quietly", "again", "by", "and", "of",
)
N_WORDS = len(AMBIGUOUS)  # how many of the ambiguous words are in play (a prefix of AMBIGUOUS)
VOCAB = AMBIGUOUS + tuple(w for a in AMBIGUOUS for s in CUES[a] for w in s) + FILLER
INDEX = {w: i for i, w in enumerate(VOCAB)}
_cue_ids = np.array([[[INDEX[w] for w in CUES[a][s]] for s in (0, 1)] for a in AMBIGUOUS])  # [words, 2, 3]
_amb_ids = np.array([INDEX[a] for a in AMBIGUOUS])
_fill_ids = np.array([INDEX[w] for w in FILLER])
N_OTHER = (3, 4)  # how many other ambiguous words, each with its own cue, share a sentence
D = 16  # embedding dims: 8 words x 2 senses do not fit in 8 (notes/stage0.md)


def generate(n: int, rng: np.random.Generator, payload: bool = False) -> Batch:
    length = SPEC.shape[0]
    ids = _fill_ids[rng.integers(0, _fill_ids.size, (n, length))]
    target = np.zeros(n, dtype=np.int64)
    label = np.zeros(n, dtype=np.int64)
    n_other = rng.integers(N_OTHER[0], N_OTHER[1] + 1, n)
    for i in range(n):
        words = rng.permutation(N_WORDS)[: 1 + n_other[i]]  # target word first
        slots = rng.permutation(length)[: 2 * words.size]
        for j, a in enumerate(words):
            sense = rng.integers(2)
            ids[i, slots[2 * j]] = _amb_ids[a]
            ids[i, slots[2 * j + 1]] = _cue_ids[a, sense, rng.integers(3)]
            if j == 0:
                target[i], label[i] = slots[0], sense
    return Batch(feats=ids.astype(np.int64), target=target, label=label, extra={"ids": ids.astype(np.int64)})


def background_corpus(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Sentences for fitting the embeddings: one sense of one word, with 1-3 of its cues."""
    out = []
    for _ in range(n):
        a, s = rng.integers(N_WORDS), rng.integers(2)
        k = rng.integers(1, 4)
        words = list(rng.choice(_cue_ids[a, s], k, replace=False))
        if rng.random() < 0.7:
            words.append(_amb_ids[a])
        words += list(_fill_ids[rng.integers(0, _fill_ids.size, rng.integers(3, 8))])
        out.append(np.array(words))
    return out
