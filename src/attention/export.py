"""The snapshot contract (PLAN.md section 4): data/models -> frontend/public/data.

`publish` writes, per shipped domain, `frontend/public/data/<id>.json` (what the
app loads) and `frontend/tests/fixtures/<id>.golden.json` (what vitest checks the
browser against), plus WAV files for the audio examples and a manifest with
SHA-256 hashes. `verify` re-derives every golden value from the snapshot alone
and compares.

Numbers: parameters and X are rounded to 7 significant digits FIRST, and the
goldens are computed in float64 from the rounded values, so a float64 browser
reading the same JSON should agree to ~1e-12, not to float32 noise.

Matrices use the x @ W convention throughout: W_Q, W_K, W_V are [d][d_k], the
readout's W1 is [d + d_v][hidden] and W2 is [hidden][classes] (the transpose
of torch's Linear.weight).
"""

from __future__ import annotations

import hashlib
import json
import math
import wave
from pathlib import Path

import numpy as np
import torch

from . import domains
from .data import SPLITS, word_vectors
from .domains import astro, echoes, text
from .model import MODES, ContextModel, neighbours

SCHEMA_VERSION = 1
N_EXAMPLES = 8  # audio and image: the first 8 / n_classes of each class in the display split
# The display clip shown first, out of those. The explorer opens on it, so it is one where alone,
# uniform and local are all wrong (each is, on over half of the test clips); in the first clip
# of the split two of them guess right.
OPENING_CLIP = 8
# Text's display examples are written to be read, except the last (notes/stage8.md). The models
# are trained and tested on the generator's random sentences, which are not readable: each packs
# in four or five ambiguous words, each with a cue. These sentences use the same 98 words and the
# same fixed vectors, so nothing is retrained. One sentence is used twice, with two targets; the
# two are not neighbours, because Act 3's "Next example" shows X, Q, K, V and α all changing.
# (sentence, the target word, its class)
WRITTEN_TEXT = (
    ("the gymnast saw the tenor record a small album by the piano", "record", "music"),
    ("the gymnast saw the jeweler with a diamond ring near the bar", "bar", "sport"),
    ("we saw the big tide by the sand bar near the lagoon", "bar", "nature"),
    ("the gymnast saw the jeweler with a diamond ring near the bar", "ring", "money"),
    ("the singer saw the accountant and then there was a small pitch", "pitch", "music"),
    ("the investor saw the gymnast and then there was a small pitch", "pitch", "money"),
    ("the climber saw the glacier and the peak of the old range", "range", "nature"),
)
# The last example is the first sentence of the random display split whose cue attention misses:
# it shows what the models trained on, and that attention can look away from the cue.
RANDOM_TEXT = 4
STEP_BATCH = 256
# Per domain, three learning rates that each lower the loss in one step from random W
# (notes/stage1.md). Text's are the same ladder a decade lower: since Stage 3's four-sense
# vocabulary its gradients are larger, and 0.1 already overshoots (notes/stage3.md).
LR_STOPS = {"echoes": (0.03, 0.1, 0.3), "astro": (0.03, 0.1, 0.3), "text": (0.003, 0.01, 0.03)}
DOMAIN_INFO = {
    "echoes": {"id": "audio", "title": "Echoes", "summary": "16 frames of sound; which instrument made the echo in the target frame?"},
    "astro": {"id": "image", "title": "Sky image", "summary": "4x4 patches of a sky field; is the target source a star or a galaxy?"},
    "text": {"id": "text", "title": "Text", "summary": "12-word sentence; which sense of the ambiguous word?"},
}
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
ASTRO_KINDS = ("empty", "star", "galaxy", "target", "cosmic ray")


def r7(a) -> list:
    """Round to 7 significant digits, as nested lists of Python floats."""
    a = np.asarray(a, dtype=np.float64)
    return np.vectorize(lambda v: float(f"{v:.7g}"), otypes=[float])(a).tolist() if a.size else a.tolist()


def r12(a) -> list:
    a = np.asarray(a, dtype=np.float64)
    return np.vectorize(lambda v: float(f"{v:.12g}"), otypes=[float])(a).tolist() if a.size else a.tolist()


# ---------------------------------------------------------------------------
# parameters: torch state dict <-> snapshot JSON


def params_to_json(state: dict, mode: str) -> dict:
    out = {"W_V": r7(state["W_V.weight"].T)}
    if mode == "attention":
        out["W_Q"] = r7(state["W_Q.weight"].T)
        out["W_K"] = r7(state["W_K.weight"].T)
    if mode == "local":
        out["offset_logits"] = r7(state["offset_logits"])
    out["readout"] = {"W1": r7(state["readout.0.weight"].T), "b1": r7(state["readout.0.bias"]),
                      "W2": r7(state["readout.2.weight"].T), "b2": r7(state["readout.2.bias"])}
    return out


def model_from_json(dom: dict, mode: str, params: dict | None = None) -> ContextModel:
    """A float64 ContextModel holding the snapshot's (rounded) parameters."""
    p = params or dom["params"][mode]
    nbr = np.array(dom["local"]["neighbours"]) if mode == "local" else None
    m = ContextModel(mode, dom["d"], dom["d_k"], dom["d_v"], len(dom["classes"]), dom["n"], nbr,
                     len(p["readout"]["b1"])).double()
    T = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    state = {"W_V.weight": T(p["W_V"]).T,
             "readout.0.weight": T(p["readout"]["W1"]).T, "readout.0.bias": T(p["readout"]["b1"]),
             "readout.2.weight": T(p["readout"]["W2"]).T, "readout.2.bias": T(p["readout"]["b2"])}
    if mode == "attention":
        state["W_Q.weight"] = T(p["W_Q"]).T
        state["W_K.weight"] = T(p["W_K"]).T
    if mode == "local":
        state["offset_logits"] = T(p["offset_logits"])
        state["nbr"] = torch.as_tensor(nbr, dtype=torch.long)
    m.load_state_dict(state)
    return m.eval()


# ---------------------------------------------------------------------------
# goldens: everything derived from the snapshot alone


def _readout(m: ContextModel, xt: torch.Tensor, z: torch.Tensor):
    logits = m.readout(torch.cat([xt, z])[None])[0]
    return logits, torch.softmax(logits, -1)


@torch.no_grad()
def attention_trace(m: ContextModel, X: torch.Tensor, t: int) -> dict:
    """Full Act 2 trace for one example: every row, not only the target's."""
    Q, K, V = m.W_Q(X), m.W_K(X), m.W_V(X)
    S = Q @ K.T
    S_scaled = S / math.sqrt(m.d_k)
    alpha = torch.softmax(S_scaled, -1)
    Z = alpha @ V
    logits, probs = _readout(m, X[t], Z[t])
    out = {"Q": Q, "K": K, "V": V, "S": S, "S_scaled": S_scaled, "alpha": alpha, "Z": Z,
           "logits": logits, "probs": probs}
    breaks = {
        "no_softmax": (S_scaled[t], S_scaled[t] @ V),
        "no_scale": (torch.softmax(S[t], -1), torch.softmax(S[t], -1) @ V),
        "k_for_v": (alpha[t], alpha[t] @ K),
    }
    out["breaks"] = {}
    for name, (w, z) in breaks.items():
        lg, pr = _readout(m, X[t], z)
        out["breaks"][name] = {"weights": w, "z": z, "logits": lg, "probs": pr}
    return out


@torch.no_grad()
def mode_trace(m: ContextModel, X: torch.Tensor, t: int) -> dict:
    a = m.alpha(X[None], torch.tensor([t]))[0]
    V = m.W_V(X)
    z = a @ V
    logits, probs = _readout(m, X[t], z)
    return {"alpha": a, "V": V, "z": z, "logits": logits, "probs": probs}


def batch_loss(m: ContextModel, X, t, y) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(m(X, t)[0], y)


def _step_from(dom: dict, params: dict) -> dict:
    """Loss, gradient wrt W_Q, W_K, W_V (readout fixed) and the loss after one step per lr."""
    X = torch.tensor(dom["step"]["X"], dtype=torch.float64)
    t = torch.tensor(dom["step"]["t"])
    y = torch.tensor(dom["step"]["y"])
    m = model_from_json(dom, "attention", params)
    loss = batch_loss(m, X, t, y)
    names = ("W_Q", "W_K", "W_V")
    grads = torch.autograd.grad(loss, [getattr(m, n).weight for n in names])
    out = {"loss": loss.item(), "grad": {n: g.T for n, g in zip(names, grads)}, "after": []}
    for lr in dom["step"]["lr"]:
        p = json.loads(json.dumps(params))
        for n, g in zip(names, grads):
            p[n] = (torch.tensor(p[n], dtype=torch.float64) - lr * g.T).tolist()
        with torch.no_grad():
            out["after"].append({"lr": lr, "loss": batch_loss(model_from_json(dom, "attention", p), X, t, y).item()})
    return out


def step_golden(dom: dict) -> dict:
    """One gradient step on the step batch, from the pre-trained W and from the random W."""
    pre = dom["params"]["attention"]
    rnd = {**pre, **{n: dom["random"][n] for n in ("W_Q", "W_K", "W_V")}}
    return {"pretrained": _step_from(dom, pre), "random": _step_from(dom, rnd)}


def golden(dom: dict) -> dict:
    models = {mode: model_from_json(dom, mode) for mode in MODES}
    examples = []
    for ex in dom["examples"]:
        X = torch.tensor(ex["X"], dtype=torch.float64)
        t = ex["target"]
        modes = {mode: mode_trace(models[mode], X, t) for mode in MODES if mode != "attention"}
        modes["attention"] = attention_trace(models["attention"], X, t)
        examples.append({"id": ex["id"], "modes": modes})
    return _tolists({"schema_version": SCHEMA_VERSION, "domain": dom["id"], "examples": examples, "step": step_golden(dom)})


def _tolists(o):
    if isinstance(o, torch.Tensor):
        return r12(o.detach().numpy())
    if isinstance(o, dict):
        return {k: _tolists(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_tolists(v) for v in o]
    if isinstance(o, float):
        return float(f"{o:.12g}")
    return o


# ---------------------------------------------------------------------------
# display examples


def _echo_tokens(disp: dict, i: int) -> tuple[list[str], list[str]]:
    """Per frame: a short label and a longer kind.

    The label is the note that starts there ("F4"), an echo's pitch in parentheses
    ("(F4)": the pitch it shares with its source), or "·" for silence.
    """
    onset, echo = disp["display_onset_of"][i], disp["display_echo_of"][i]
    pitch, timbre = disp["display_pitch"][i], disp["display_timbre"][i]
    note = lambda j: f"{NOTE_NAMES[pitch[j]]}4"  # noqa: E731  (MIDI 60 + pitch class)
    labels, kinds = [], []
    for f in range(len(onset)):
        parts = []
        if onset[f] >= 0:
            parts.append(f"{echoes.SPEC.classes[timbre[onset[f]]]} {note(onset[f])}")
        if echo[f] >= 0:
            parts.append(f"echo of {note(echo[f])}")
        labels.append(note(onset[f]) if onset[f] >= 0 else f"({note(echo[f])})" if echo[f] >= 0 else "·")
        kinds.append(" + ".join(parts) or "silence")
    return labels, kinds


# An example's `others` are the tokens besides its target that could have been the target: the
# generator would allow them, and their class is known. Each has its own label and evidence.


def _echo_others(disp: dict, i: int) -> list[dict]:
    """The other frames that hold one echo and nothing else."""
    onset, echo = disp["display_onset_of"][i], disp["display_echo_of"][i]
    return [{"target": f, "label": int(disp["display_timbre"][i][echo[f]]), "evidence": [int(np.flatnonzero(onset == echo[f])[0])]}
            for f in range(len(onset)) if echo[f] >= 0 and onset[f] < 0 and f != disp["t_display"][i]]


def _cues(ids: np.ndarray, j: int) -> list[int]:
    """Where the cues of ambiguous word j stand, for any of its senses."""
    own = set(int(c) for c in text._cue_ids[ids[j]].ravel())  # VOCAB starts with AMBIGUOUS
    return [k for k, w in enumerate(ids) if int(w) in own]


def _text_others(ids: np.ndarray, target: int) -> list[dict]:
    """The other ambiguous words whose cues all name one sense."""
    out = []
    for j, w in enumerate(ids):
        if w >= text.N_WORDS or j == target:
            continue
        senses = [s for s in range(text.N_SENSES) if np.isin(text._cue_ids[w][s], ids).any()]
        if len(senses) == 1:
            out.append({"target": j, "label": senses[0], "evidence": _cues(ids, j)})
    return out


def _text_example(ids: np.ndarray, X: np.ndarray, target: int, label: int, written: bool) -> dict:
    return {"X": r7(X), "target": target, "label": label, "tokens": [text.VOCAB[j] for j in ids],
            "evidence": _cues(ids, target), "others": _text_others(ids, target), "payload": {"written": written}}


def _text_examples(disp: dict) -> list[dict]:
    """The written sentences, then one of the random ones."""
    embed = word_vectors(text, disp["X_display"].shape[-1])
    # the refitted table must be the one the models were trained on
    if not np.allclose(embed(disp["display_ids"]), disp["X_display"], atol=1e-5):
        raise ValueError("the word vectors no longer reproduce the trained models' X: run `attention train`")
    out = []
    for sentence, word, sense in WRITTEN_TEXT:
        words = sentence.split()
        ids = np.array([text.INDEX[w] for w in words])
        out.append(_text_example(ids, embed(ids), words.index(word), text.SPEC.classes.index(sense), True))
    i = RANDOM_TEXT
    out.append(_text_example(disp["display_ids"][i], disp["X_display"][i], int(disp["t_display"][i]), int(disp["y_display"][i]), False))
    return [{"id": f"e{k}", **ex} for k, ex in enumerate(out)]


# A star at the centre of a patch falls where four pixels meet, so a perfect image gives each a
# quarter of its light. A Gaussian of half a pixel does that to within 6%; any narrower and the
# generator, which samples it at pixel centres, starts to lose the star.
SHARP_SEEING = 0.5


def sharp_display() -> astro.Batch:
    """The display split's sky again, with no noise and almost no blur.

    The seed is the same and the generator draws the same random numbers whatever their scale,
    so only the blur and the noise differ. Its two constants are set from here to leave the
    generator, which ../tokens vendors, as it is.
    """
    n, seed = SPLITS["display"]
    keep = astro.SEEING, astro.NOISE
    astro.SEEING, astro.NOISE = (SHARP_SEEING, SHARP_SEEING), 0.0
    try:
        return astro.generate(n, np.random.default_rng([1000, seed]), payload=True)
    finally:
        astro.SEEING, astro.NOISE = keep


def _examples(name: str, bundle: dict, audio_dir: Path) -> list[dict]:
    disp = bundle["display"]
    if name == "text":
        return _text_examples(disp)
    y = disp["y_display"]
    per_class = N_EXAMPLES // len(np.unique(y))
    picks = sorted(i for c in np.unique(y) for i in np.flatnonzero(y == c)[:per_class])
    examples = []
    if name == "echoes":
        picks.remove(OPENING_CLIP)
        picks.insert(0, OPENING_CLIP)
        waves = disp["display_wave"]
        scale = 0.9 / np.abs(waves[picks]).max()  # one gain for every clip, so loudness compares
    if name == "astro":
        sharp = sharp_display()
        if not ((sharp.extra["kind"] == disp["display_kind"]).all() and (sharp.label == y).all()):
            raise ValueError("the sharp sky does not hold the trained models' objects: run `attention train`")
    for k, i in enumerate(picks):
        ex = {"id": f"e{k}", "X": r7(disp["X_display"][i]), "target": int(disp["t_display"][i]), "label": int(y[i])}
        if name == "echoes":
            ex["tokens"], ex["token_kind"] = _echo_tokens(disp, i)
            ex["evidence"] = [int(disp["display_source"][i])]
            ex["others"] = _echo_others(disp, i)
            pcm = np.round(np.clip(waves[i] * scale, -1, 1) * 32767).astype("<i2")
            fname = f"audio/{ex['id']}.wav"
            with wave.open(str(audio_dir / f"{ex['id']}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(echoes.SR)
                w.writeframes(pcm.tobytes())
            ex["payload"] = {"wav": fname, "sample_rate": echoes.SR, "samples_per_token": echoes.SLOT}
        else:
            kind = disp["display_kind"][i]
            ex["tokens"] = [f"#{j + 1}" for j in range(kind.size)]
            ex["token_kind"] = [ASTRO_KINDS[k_] for k_ in kind]
            ex["evidence"] = [int(j) for j in np.flatnonzero(kind == astro.STAR)]
            ex["others"] = []  # a field holds one faint compact source, and only that one is ambiguous
            img = astro.image(disp["display_pixels"][i])
            ex["payload"] = {"pixels": np.round(img, 2).tolist(),
                             "sharp": np.round(astro.image(sharp.extra["pixels"][i]), 2).tolist(),
                             "seeing": round(float(disp["display_seeing"][i]), 3), "stretch": astro.STRETCH, "patch": astro.PATCH}
        examples.append(ex)
    return examples


# ---------------------------------------------------------------------------
# publish / verify


def domain_json(name: str, bundle: dict, stage0: dict, audio_dir: Path) -> dict:
    spec = domains.CANDIDATES[name].SPEC
    cfg = bundle["config"]
    nbr = neighbours(spec.layout, spec.shape, bundle["local_radius"])
    s0 = stage0["candidates"][name]
    best_local = s0["best_local"]
    dom = {
        "schema_version": SCHEMA_VERSION, "id": DOMAIN_INFO[name]["id"], "candidate": name,
        "title": DOMAIN_INFO[name]["title"], "summary": DOMAIN_INFO[name]["summary"], "kind": spec.domain,
        "d": bundle["d"], "d_k": cfg["d_k"], "d_v": cfg["d_v"], "n": spec.n_tokens,
        "layout": spec.layout, "shape": list(spec.shape),
        "classes": list(spec.classes), "chance": 100.0 / len(spec.classes),
        "local": {"radius": bundle["local_radius"], "neighbours": nbr.tolist()},
        "test_acc": {m: round(a, 2) for m, a in bundle["test_acc"].items()},
        "stage0": {"margin": round(s0["margin"], 2),
                   # per class: share of test examples where the deciding tokens get more than half
                   # of the weight the target puts on other tokens (the gate's findability test)
                   "evidence": [round(c["off_over_half"], 4) for c in s0["evidence"]["per_class"]],
                   "modes": {m: {"mean": round(s0["modes"][v]["mean"], 2), "std": round(s0["modes"][v]["std"], 2)}
                             for m, v in (("alone", "alone"), ("uniform", "uniform"), ("local", best_local),
                                          ("attention", "attention"))}},
        "params": {mode: params_to_json(bundle["models"][mode], mode) for mode in MODES},
        "random": {"seed": bundle["random_w_seed"],
                   **{k.split(".")[0]: r7(v.T) for k, v in bundle["random_w"].items()}},
        "examples": _examples(name, bundle, audio_dir),
        "step": {"X": r7(bundle["train"]["X"][:STEP_BATCH]), "t": bundle["train"]["t"][:STEP_BATCH].tolist(),
                 "y": bundle["train"]["y"][:STEP_BATCH].tolist(), "lr": list(LR_STOPS[name])},
    }
    if name == "astro":
        dom["display"] = {"stretch": astro.STRETCH}
    return dom


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")


def publish(models_dir: Path, stage0_path: Path, data_dir: Path, fixtures_dir: Path) -> dict:
    import torch as _t  # noqa: F401  (torch.load below)

    stage0 = json.loads(stage0_path.read_text())
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("*.wav"):  # a domain swap or fewer examples must not leave stale clips
        old.unlink()
    files = {}
    for name in DOMAIN_INFO:
        bundle = torch.load(models_dir / f"{name}.pt", weights_only=False)
        dom = domain_json(name, bundle, stage0, audio_dir)
        _write(data_dir / f"{dom['id']}.json", dom)
        _write(fixtures_dir / f"{dom['id']}.golden.json", golden(dom))
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[p.relative_to(data_dir).as_posix()] = _sha(p)
    manifest = {"schema_version": SCHEMA_VERSION, "torch": torch.__version__,
                "domains": [DOMAIN_INFO[n]["id"] for n in DOMAIN_INFO], "files": files}
    _write(data_dir / "manifest.json", manifest)
    return manifest


def _close(a, b, path: str, errors: list, tol: float = 1e-9) -> None:
    if isinstance(a, dict):
        for k in a:
            _close(a[k], b[k], f"{path}.{k}", errors, tol)
    elif isinstance(a, list) and a and isinstance(a[0], (list, dict)):
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]", errors, tol)
    elif isinstance(a, (list, float, int)):
        x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if x.shape != y.shape or not np.allclose(x, y, rtol=tol, atol=tol):
            errors.append(path)


def verify(data_dir: Path, fixtures_dir: Path) -> list[str]:
    """Every check the snapshot must pass; returns the failures (empty when clean)."""
    errors = []
    manifest = json.loads((data_dir / "manifest.json").read_text())
    for rel, sha in manifest["files"].items():
        if _sha(data_dir / rel) != sha:
            errors.append(f"hash mismatch: {rel}")
    for did in manifest["domains"]:
        dom = json.loads((data_dir / f"{did}.json").read_text())
        gold = json.loads((fixtures_dir / f"{did}.golden.json").read_text())
        _close(gold, golden(dom), did, errors)
        for ex, g in zip(dom["examples"], gold["examples"]):
            a = np.array(g["modes"]["attention"]["alpha"])
            if not np.allclose(a.sum(1), 1.0, atol=1e-9):
                errors.append(f"{did}.{ex['id']}: alpha rows do not sum to 1")
            X = torch.tensor(ex["X"], dtype=torch.float64)
            q = torch.tensor(g["modes"]["attention"]["Q"], dtype=torch.float64)[None, ex["target"] : ex["target"] + 1]
            k = torch.tensor(g["modes"]["attention"]["K"], dtype=torch.float64)[None]
            v = torch.tensor(g["modes"]["attention"]["V"], dtype=torch.float64)[None]
            z = torch.nn.functional.scaled_dot_product_attention(q, k, v)[0, 0]
            if not torch.allclose(z, torch.tensor(g["modes"]["attention"]["Z"][ex["target"]], dtype=torch.float64), atol=1e-9):
                errors.append(f"{did}.{ex['id']}: Z disagrees with torch scaled_dot_product_attention")
            if X.shape != (dom["n"], dom["d"]):
                errors.append(f"{did}.{ex['id']}: X has shape {tuple(X.shape)}")
        st = gold["step"]
        for start in ("pretrained", "random"):
            if not st[start]["after"][0]["loss"] < st[start]["loss"]:
                errors.append(f"{did}: from {start} W, a step at the smallest lr does not lower the batch loss")
        if not all(a["loss"] < st["random"]["loss"] for a in st["random"]["after"]):
            errors.append(f"{did}: from random W, some lr stop does not lower the batch loss")
        if not st["pretrained"]["loss"] < st["random"]["loss"]:
            errors.append(f"{did}: pre-trained W does not beat random W on the step batch")
    return errors
