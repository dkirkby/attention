"""Stage 0: is attention really needed? (PLAN.md section 3.4)

For each candidate: generate fixed train/val/test splits, fit the task-agnostic
tokenizer on the training split, then train every context mode over three
seeds and record held-out test accuracy. A candidate passes if attention beats
both the uniform average and the best local window by at least MARGIN points
(comparing means over seeds). With position dims (p > 0), `attention_nopos`
repeats attention with them zeroed, to record whether a domain needs them; the
default is p = 0 (position encodings are taught separately, after this tool).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import domains
from .model import ContextModel, neighbours
from .tokenize import PCA, WordVectors, positions

MARGIN = 15.0  # percentage points
SEEDS = (0, 1, 2)
SPLITS = {"train": (16000, 1), "val": (2000, 2), "test": (4000, 3)}  # size, data seed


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


def local_variants(spec) -> dict[str, int]:
    """Local-window radii to try: +-1 and +-2 in a sequence, 3x3 in the grid."""
    return {"local_r1": 1, "local_r2": 2} if spec.layout == "seq" else {"local_3x3": 1}


def dims(name: str, cfg: Config) -> int:
    """d for a candidate: the config's, unless its module sets its own D."""
    return getattr(domains.CANDIDATES[name], "D", cfg.d)


def build(name: str, cfg: Config, cache: Path) -> dict:
    """Splits as X tensors, cached as .npz so audio is rendered once.

    The cache key does not see generator constants: clear the cache after
    changing a generator.
    """
    d = dims(name, cfg)
    path = cache / f"{name}-d{d}-p{cfg.p}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    mod = domains.CANDIDATES[name]
    spec = mod.SPEC
    raw = {s: mod.generate(n, np.random.default_rng([1000, seed])) for s, (n, seed) in SPLITS.items()}
    dc = d - cfg.p
    if spec.domain == "text":
        corpus = mod.background_corpus(50000, np.random.default_rng([1000, 9]))
        embed = WordVectors.fit(corpus, len(mod.VOCAB), dc)
    else:
        embed = PCA.fit(raw["train"].feats, dc)
    pos = positions(spec.layout, spec.shape, cfg.p)
    out = {}
    for s, b in raw.items():
        content = embed(b.feats)
        out[f"X_{s}"] = np.concatenate([content, np.broadcast_to(pos, (*content.shape[:2], cfg.p))], -1)
        out[f"t_{s}"], out[f"y_{s}"] = b.target, b.label
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def train_one(args) -> dict:
    name, variant, seed, cfg, cache = args
    torch.set_num_threads(1)
    spec = domains.CANDIDATES[name].SPEC
    data = build(name, cfg, cache)
    T = {k: torch.as_tensor(v) for k, v in data.items()}
    mode, nbr = variant, None
    if variant.startswith("local"):
        mode, nbr = "local", neighbours(spec.layout, spec.shape, local_variants(spec)[variant])
    if variant == "attention_nopos":
        mode = "attention"
        for s in SPLITS:
            T[f"X_{s}"] = T[f"X_{s}"].clone()
            T[f"X_{s}"][..., dims(name, cfg) - cfg.p :] = 0
    torch.manual_seed(seed)
    model = ContextModel(mode, dims(name, cfg), cfg.d_k, cfg.d_v, len(spec.classes), spec.n_tokens, nbr, cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    g = torch.Generator().manual_seed(seed)
    X, t, y = T["X_train"], T["t_train"], T["y_train"]
    for _ in range(cfg.epochs):
        model.train()
        for idx in torch.randperm(len(y), generator=g).split(cfg.batch):
            loss = torch.nn.functional.cross_entropy(model(X[idx], t[idx])[0], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    res = {"candidate": name, "variant": variant, "seed": seed}
    with torch.no_grad():
        for s in ("train", "val", "test"):
            logits, _ = model(T[f"X_{s}"], T[f"t_{s}"])
            res[f"acc_{s}"] = 100.0 * (logits.argmax(-1) == T[f"y_{s}"]).float().mean().item()
            res[f"loss_{s}"] = torch.nn.functional.cross_entropy(logits, T[f"y_{s}"]).item()
    return res


def run(candidates: list[str], cfg: Config, cache: Path, out: Path, workers: int) -> dict:
    t0 = time.time()
    for name in candidates:  # render each candidate's data once, before fanning out
        build(name, cfg, cache)
    jobs = []
    for name in candidates:
        spec = domains.CANDIDATES[name].SPEC
        variants = ["alone", "uniform", *local_variants(spec), "attention"] + (["attention_nopos"] if cfg.p else [])
        jobs += [(name, v, s, cfg, cache) for v in variants for s in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(train_one, jobs))

    report = {"margin_points": MARGIN, "seeds": list(SEEDS), "splits": {k: v[0] for k, v in SPLITS.items()},
              "config": asdict(cfg), "candidates": {}}
    for name in candidates:
        spec = domains.CANDIDATES[name].SPEC
        rows = [r for r in results if r["candidate"] == name]
        modes = {}
        for v in dict.fromkeys(r["variant"] for r in rows):
            acc = [r["acc_test"] for r in rows if r["variant"] == v]
            modes[v] = {"test_acc": acc, "mean": float(np.mean(acc)), "std": float(np.std(acc)),
                        "val_mean": float(np.mean([r["acc_val"] for r in rows if r["variant"] == v])),
                        "train_mean": float(np.mean([r["acc_train"] for r in rows if r["variant"] == v]))}
        best_local = max((v for v in modes if v.startswith("local")), key=lambda v: modes[v]["mean"])
        rival = max(modes["uniform"]["mean"], modes[best_local]["mean"])
        margin = modes["attention"]["mean"] - rival
        report["candidates"][name] = {
            "domain": spec.domain, "d": dims(name, cfg), "classes": list(spec.classes), "layout": spec.layout,
            "shape": list(spec.shape), "chance": 100.0 / len(spec.classes),
            "modes": modes, "best_local": best_local, "margin": margin, "passes": bool(margin >= MARGIN),
            "position_effect": (modes["attention"]["mean"] - modes["attention_nopos"]["mean"]) if cfg.p else None,
        }
    report["elapsed_s"] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def summary(report: dict) -> str:
    lines = []
    for name, c in report["candidates"].items():
        m = c["modes"]
        cells = "  ".join(f"{v} {m[v]['mean']:5.1f}±{m[v]['std']:3.1f}" for v in m)
        verdict = "PASS" if c["passes"] else "fail"
        lines.append(f"{name:10s} chance {c['chance']:.0f}  {cells}")
        pos = "" if c["position_effect"] is None else f"; position effect {c['position_effect']:+.1f}"
        lines.append(f"{'':10s} margin {c['margin']:+.1f} vs max(uniform, {c['best_local']}) -> {verdict}{pos}")
    return "\n".join(lines)
