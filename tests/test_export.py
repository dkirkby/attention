import json
from pathlib import Path

import numpy as np
import pytest
import torch

from attention import export
from attention.data import SPLITS
from attention.domains import astro, text
from attention.model import MODES, ContextModel, neighbours

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "frontend" / "public" / "data"
FIXTURES = ROOT / "frontend" / "tests" / "fixtures"
needs_snapshot = pytest.mark.skipif(not (SNAPSHOT / "manifest.json").exists(), reason="no snapshot published")


def _dom(d=8, n=6):
    return {"d": d, "d_k": 2, "d_v": 2, "n": n, "classes": ["a", "b"],
            "local": {"neighbours": neighbours("seq", (n,), 1).tolist()}}


@pytest.mark.parametrize("mode", MODES)
def test_params_roundtrip_keeps_orientation(mode):
    """x @ W in the JSON must reproduce torch's Linear (W = weight.T), to rounding."""
    torch.manual_seed(0)
    nbr = neighbours("seq", (6,), 1)
    m = ContextModel(mode, 8, 2, 2, 2, 6, nbr)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_()
    dom = _dom()
    dom["params"] = {mode: export.params_to_json(m.state_dict(), mode)}
    back = export.model_from_json(dom, mode)
    X = torch.randn(3, 6, 8)
    t = torch.tensor([0, 2, 5])
    torch.testing.assert_close(back(X.double(), t)[0], m(X, t)[0].double(), rtol=1e-5, atol=1e-5)


def test_attention_trace_is_consistent():
    torch.manual_seed(1)
    m = ContextModel("attention", 8, 2, 2, 2, 6).double()
    X = torch.randn(6, 8, dtype=torch.float64)
    tr = export.attention_trace(m, X, 4)
    torch.testing.assert_close(tr["alpha"].sum(-1), torch.ones(6, dtype=torch.float64))
    torch.testing.assert_close(tr["S_scaled"], tr["S"] / 2**0.5)
    logits, alpha = m(X[None], torch.tensor([4]))
    torch.testing.assert_close(tr["logits"], logits[0])
    torch.testing.assert_close(tr["alpha"][4], alpha[0])
    torch.testing.assert_close(tr["breaks"]["no_scale"]["weights"], torch.softmax(tr["S"][4], -1))
    torch.testing.assert_close(tr["breaks"]["k_for_v"]["z"], tr["alpha"][4] @ tr["K"])


def test_rounding():
    assert export.r7([1.23456789, -0.000123456789]) == [1.234568, -0.0001234568]


def test_written_sentences_are_fair_text_examples():
    """Same length, words and rules as the generator's: only the target's own sense is cued."""
    for sentence, word, sense in export.WRITTEN_TEXT:
        words = sentence.split()
        assert len(words) == text.SPEC.shape[0] and set(words) <= set(text.VOCAB)
        assert words.count(word) == 1
        cued = {c for c, cues in zip(text.SPEC.classes, text.CUES[word]) if set(cues) & set(words)}
        assert cued == {sense}, sentence


def test_the_sharp_sky_holds_the_same_objects():
    n, seed = SPLITS["display"]
    keep = astro.SEEING, astro.NOISE
    real, sharp = astro.generate(n, np.random.default_rng([1000, seed])), export.sharp_display()
    assert (astro.SEEING, astro.NOISE) == keep  # the generator is left as it was
    assert (real.extra["kind"] == sharp.extra["kind"]).all() and (real.label == sharp.label).all()
    # cosmic rays are never blurred, so there the two differ by the noise alone: same place, same peak
    cosmic = real.extra["kind"] == astro.COSMIC
    residual = real.extra["pixels"][cosmic] - sharp.extra["pixels"][cosmic]
    assert abs(residual.mean()) < 0.05 and abs(residual.std() - astro.NOISE) < 0.05
    # and the answer shows: every target galaxy is wider than every target star
    t = sharp.extra["pixels"][np.arange(n), sharp.target]
    top4 = np.sort(t, -1)[:, -4:].sum(-1) / t.sum(-1)
    assert top4[sharp.label == 0].min() > top4[sharp.label == 1].max() + 0.1


@needs_snapshot
def test_committed_snapshot_verifies():
    assert export.verify(SNAPSHOT, FIXTURES) == []


@needs_snapshot
def test_committed_snapshot_shape():
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    assert manifest["domains"] == ["audio", "image", "text"]
    for did in manifest["domains"]:
        dom = json.loads((SNAPSHOT / f"{did}.json").read_text())
        assert dom["d"] == (16 if did == "text" else 8) and dom["d_k"] == dom["d_v"] == 2
        assert len(dom["examples"]) == export.N_EXAMPLES
        k = len(dom["classes"])  # balanced: the same number of examples per class
        assert sorted(e["label"] for e in dom["examples"]) == sorted(list(range(k)) * (export.N_EXAMPLES // k))
        for ex in dom["examples"]:
            assert np.array(ex["X"]).shape == (dom["n"], dom["d"])
            assert len(ex["tokens"]) == dom["n"] and ex["evidence"]
            assert ex["target"] not in ex["evidence"]
            if did == "text":  # the page says so when a sentence has no other target
                assert len(ex["others"]) == sum(w in text.AMBIGUOUS for w in ex["tokens"]) - 1
            # the other possible targets, checked against what the tokens say they hold
            for o in ex["others"]:
                j, answer = o["target"], dom["classes"][o["label"]]
                assert j != ex["target"] and j not in o["evidence"] and o["evidence"]
                if did == "audio":
                    pitch = ex["token_kind"][j].removeprefix("echo of ")
                    assert f"{answer} {pitch}" in ex["token_kind"][o["evidence"][0]].split(" + ")
                else:
                    cues = text.CUES[ex["tokens"][j]][o["label"]]
                    assert did == "text" and {ex["tokens"][k] for k in o["evidence"]} <= set(cues)
        assert np.array(dom["params"]["attention"]["W_Q"]).shape == (dom["d"], 2)
        # Stage 0's margins are what the snapshot claims, and they clear the bar.
        s0 = dom["stage0"]["modes"]
        assert s0["attention"]["mean"] - max(s0["uniform"]["mean"], s0["local"]["mean"]) >= 15
