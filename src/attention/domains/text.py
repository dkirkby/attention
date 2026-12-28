"""Text candidate: which sense of an ambiguous word?

Six ambiguous words, each with four senses, one in each of four categories
shared by every word (music, sport, nature, money): a pitch is sung, thrown,
tapped from a pine, or made to investors. Three cue words per sense belong to
that word alone. A sentence holds the target ambiguous word with one cue, plus
three or four other ambiguous words, each with a cue of an independent sense,
and filler. The other words' cues are distractors: to read its own sense the
target has to find its own cue.

Four senses, not two: with two (crane: bird or machine) the target word
narrowed the answer to a pair, and the model learned to detect one sense's cue
and read its absence as the other, so attention often looked away from the cue
(Stage 3). With every word covering all four categories the word says nothing
about the class, as an echo says nothing about the timbre that made it.

Embeddings are task-agnostic: an SVD of word co-occurrence in a separate
background corpus where each sense's cues appear together.
"""

from __future__ import annotations

import numpy as np

from .base import Batch, Spec

SPEC = Spec(name="text", domain="text", classes=("music", "sport", "nature", "money"), layout="seq", shape=(12,))

AMBIGUOUS = ("pitch", "range", "scale", "bar", "record", "ring")
CUES = {  # per word, one cue triple per class, in SPEC.classes order
    "pitch": (("choir", "melody", "singer"), ("umpire", "inning", "mound"), ("pine", "resin", "sap"), ("investor", "startup", "funding")),
    "range": (("soprano", "tenor", "vocal"), ("golf", "tee", "driver"), ("peak", "valley", "glacier"), ("budget", "price", "affordable")),
    "scale": (("piano", "octave", "keyboard"), ("climber", "rope", "harness"), ("snake", "lizard", "reptile"), ("growth", "profit", "enterprise")),
    "bar": (("tempo", "rhythm", "measure"), ("gymnast", "barbell", "lifter"), ("sand", "tide", "lagoon"), ("gold", "bullion", "ingot")),
    "record": (("vinyl", "album", "turntable"), ("medal", "champion", "olympics"), ("fossil", "sediment", "strata"), ("ledger", "audit", "accountant")),
    "ring": (("bell", "chime", "doorbell"), ("boxer", "punch", "referee"), ("trunk", "bark", "oak"), ("diamond", "jeweler", "carat")),
}
N_SENSES = len(SPEC.classes)
FILLER = (
    "the", "a", "we", "they", "saw", "near", "with", "old", "big", "small",
    "yesterday", "then", "there", "was", "very", "quietly", "again", "by", "and", "of",
)

N_WORDS = len(AMBIGUOUS)  # how many of the ambiguous words are in play (a prefix of AMBIGUOUS)
VOCAB = AMBIGUOUS + tuple(w for a in AMBIGUOUS for s in CUES[a] for w in s) + FILLER
INDEX = {w: i for i, w in enumerate(VOCAB)}
_cue_ids = np.array([[[INDEX[w] for w in CUES[a][s]] for s in range(N_SENSES)] for a in AMBIGUOUS])  # [words, 4, 3]
_amb_ids = np.array([INDEX[a] for a in AMBIGUOUS])
_fill_ids = np.array([INDEX[w] for w in FILLER])
N_OTHER = (3, 4)  # how many other ambiguous words, each with its own cue, share a sentence
P_CATEGORY = 0.25  # background sentences of one category across words, e.g. "choir tempo vinyl"
P_DICT = 0.15  # background sentences naming a word with cues of two of its senses, as a dictionary does
D = 16  # embedding dims: the senses do not fit in 8 (notes/stage0.md)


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
            sense = rng.integers(N_SENSES)
            ids[i, slots[2 * j]] = _amb_ids[a]
            ids[i, slots[2 * j + 1]] = _cue_ids[a, sense, rng.integers(3)]
            if j == 0:
                target[i], label[i] = slots[0], sense
    return Batch(feats=ids.astype(np.int64), target=target, label=label, extra={"ids": ids.astype(np.int64)})


def background_corpus(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Sentences for fitting the embeddings: one sense of one word, with 1-3 of its cues."""
    out = []
    for _ in range(n):
        a, s = rng.integers(N_WORDS), rng.integers(N_SENSES)
        u = rng.random()
        fill = list(_fill_ids[rng.integers(0, _fill_ids.size, rng.integers(3, 8))])
        if u < P_CATEGORY:
            ws = rng.choice(N_WORDS, rng.integers(2, 5), replace=False)
            out.append(np.array([_cue_ids[w, s, rng.integers(3)] for w in ws] + fill))
            continue
        if u < P_CATEGORY + P_DICT:
            s2 = rng.choice(N_SENSES, 2, replace=False)
            out.append(np.array([_amb_ids[a]] + [_cue_ids[a, x, rng.integers(3)] for x in s2] + fill))
            continue
        k = rng.integers(1, 4)
        words = list(rng.choice(_cue_ids[a, s], k, replace=False))
        if rng.random() < 0.7:
            words.append(_amb_ids[a])
        words += list(_fill_ids[rng.integers(0, _fill_ids.size, rng.integers(3, 8))])
        out.append(np.array(words))
    return out


def evidence(b: Batch) -> np.ndarray:
    """[n, tokens] mask of the tokens that decide the label: the target word's own cue."""
    ids = b.extra["ids"]
    word = ids[np.arange(len(ids)), b.target]  # VOCAB starts with AMBIGUOUS, so the id is the word's index
    own = _cue_ids[word].reshape(len(ids), -1)  # [n, 12]: every sense's cues
    return (ids[:, :, None] == own[:, None, :]).any(-1)
