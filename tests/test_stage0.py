import math

import numpy as np
import pytest
import torch

from attention import domains
from attention.domains import astro, text
from attention.model import MODES, ContextModel, neighbours
from attention.tokenize import PCA, WordVectors, positions


@pytest.mark.parametrize("name", sorted(domains.CANDIDATES))
def test_generator_is_deterministic_and_well_formed(name):
    mod = domains.CANDIDATES[name]
    a = mod.generate(64, np.random.default_rng(7))
    b = mod.generate(64, np.random.default_rng(7))
    np.testing.assert_array_equal(a.feats, b.feats)
    np.testing.assert_array_equal(a.label, b.label)
    n = mod.SPEC.n_tokens
    assert a.feats.shape[:2] == (64, n)
    assert ((a.target >= 0) & (a.target < n)).all()
    assert set(np.unique(a.label)) <= set(range(len(mod.SPEC.classes)))
    if a.feats.dtype.kind == "f":
        assert np.isfinite(a.feats).all()


def test_labels_are_roughly_balanced():
    for mod in domains.CANDIDATES.values():
        k = len(mod.SPEC.classes)
        frac = np.bincount(mod.generate(2000, np.random.default_rng(0)).label, minlength=k) / 2000
        assert np.all(np.abs(frac - 1 / k) < 0.05), mod.SPEC.name


def test_echoes_target_holds_one_echo_whose_source_is_the_evidence():
    from attention.domains import echoes
    b = echoes.generate(300, np.random.default_rng(2))
    i = np.arange(300)
    assert (b.extra["echo_of"][i, b.target] == 0).all()  # note 0's echo, and
    assert (b.extra["onset_of"][i, b.target] == -1).all()  # no note starts there
    assert (b.extra["onset_of"][i, b.extra["source"]] == 0).all()
    assert (b.extra["timbre"][i, 0] == b.label).all()
    assert (echoes.evidence(b).sum(1) == 1).all() and echoes.evidence(b)[i, b.extra["source"]].all()
    # one delay per clip, for every echo in it, and not the same one in every clip
    delays = []
    for onset_of, echo_of in zip(b.extra["onset_of"], b.extra["echo_of"]):
        d = {int(f - np.flatnonzero(onset_of == echo_of[f])[0]) for f in np.flatnonzero(echo_of >= 0)}
        assert len(d) == 1
        delays.append(d.pop())
    assert set(delays) == set(range(echoes.DELAY[0], echoes.DELAY[1] + 1))
    # the echo keeps the source's pitch exactly and none of its timbre
    src, tgt = b.feats[i, b.extra["source"]], b.feats[i, b.target]
    ang = lambda v: np.arctan2(v[:, 1], v[:, 0])  # noqa: E731
    assert np.allclose(np.cos(ang(src) - ang(tgt)), 1.0, atol=1e-6)
    harm = tgt[:, 2:6]
    per_class = np.array([harm[b.label == c].mean(0) for c in range(4)])
    assert np.ptp(per_class, axis=0).max() < 0.1  # the same pure tone whatever made it


def test_astro_target_is_the_only_target_and_image_reassembles():
    b = astro.generate(32, np.random.default_rng(1))
    kind = b.extra["kind"]
    assert ((kind == astro.TARGET).sum(1) == 1).all()
    assert (kind[np.arange(32), b.target] == astro.TARGET).all()
    assert ((kind == astro.STAR).sum(1) >= 1).all()
    img = astro.image(b.feats[0])
    assert img.shape == (32, 32)
    np.testing.assert_array_equal(img[:8, 8:16].ravel(), b.feats[0, 1])


def test_text_target_has_exactly_one_own_cue():
    b = text.generate(200, np.random.default_rng(2))
    for ids, t in zip(b.feats, b.target):
        a = text.AMBIGUOUS.index(text.VOCAB[ids[t]])
        own = set(text._cue_ids[a].ravel())
        assert sum(int(i in own) for i in ids) == 1


def test_neighbour_tables():
    seq = neighbours("seq", (5,), 2)
    assert seq.shape == (5, 5)
    assert (seq[0] == [-1, -1, 0, 1, 2]).all()
    grid = neighbours("grid", (4, 4), 1)
    assert grid.shape == (16, 9)
    assert (grid[0] >= 0).sum() == 4 and (grid[5] >= 0).sum() == 9


@pytest.mark.parametrize("mode", MODES)
def test_alpha_rows_are_distributions_with_the_declared_support(mode):
    torch.manual_seed(0)
    nbr = neighbours("grid", (4, 4), 1)
    m = ContextModel(mode, 8, 2, 2, 2, 16, nbr)
    X = torch.randn(10, 16, 8)
    t = torch.arange(10)
    a = m.alpha(X, t)
    torch.testing.assert_close(a.sum(-1), torch.ones(10))
    assert (a >= 0).all()
    if mode == "alone":
        assert (a.argmax(-1) == t).all()
    if mode == "local":
        for i in range(10):
            outside = np.setdiff1d(np.arange(16), nbr[i][nbr[i] >= 0])
            assert torch.all(a[i, outside] == 0)


def test_attention_matches_torch_sdpa():
    torch.manual_seed(1)
    m = ContextModel("attention", 8, 2, 2, 2, 12)
    X = torch.randn(6, 12, 8)
    t = torch.tensor([0, 3, 5, 7, 11, 2])
    logits, a = m(X, t)
    q = m.W_Q(X[torch.arange(6), t]).unsqueeze(1)
    z = torch.nn.functional.scaled_dot_product_attention(q, m.W_K(X), m.W_V(X)).squeeze(1)
    zz = (a.unsqueeze(-1) * m.W_V(X)).sum(1)
    torch.testing.assert_close(z, zz)


def test_tokenizers():
    rng = np.random.default_rng(3)
    f = rng.normal(size=(500, 4, 10)) * np.arange(1, 11)
    pca = PCA.fit(f, 3)
    x = pca(f).reshape(-1, 3)
    np.testing.assert_allclose(x.var(0), 1.0, rtol=0.05)
    wv = WordVectors.fit(text.background_corpus(2000, rng), len(text.VOCAB), 6)
    assert wv.table.shape == (len(text.VOCAB), 6) and np.isfinite(wv.table).all()
    p = positions("seq", (16,), 2)
    np.testing.assert_allclose((p**2).sum(1), 1.0, rtol=1e-6)
    assert positions("grid", (4, 4), 2).shape == (16, 2)
    assert math.isclose(float(np.abs(positions("grid", (4, 4), 2)).max()), math.cos(math.pi / 8), rel_tol=1e-6)
