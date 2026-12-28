"""Training: the loop Stage 0 and the final models share, and the final models.

`attention train` fits, for each shipped domain, every context mode once (seed 0)
on the domain's fixed X, plus a random W_Q, W_K, W_V for Act 3, and saves them
with the display split to data/models/<name>.pt. Single-threaded CPU torch, so a
rerun reproduces the same weights.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import domains
from .data import Config, build, dims
from .model import MODES, ContextModel, neighbours

SHIPPED = {"audio": "echoes", "image": "astro", "text": "text"}  # Stage 0's choice (echoes replaced music in Stage 3)
TRAIN_SEED = 0
RANDOM_W_SEED = 12345
LOCAL_RADIUS = {"seq": 2, "grid": 1}  # +-2 in a sequence, 3x3 in the grid (PLAN.md section 3.2)


def make_model(name: str, mode: str, cfg: Config, radius: int | None = None) -> ContextModel:
    spec = domains.CANDIDATES[name].SPEC
    nbr = None
    if mode == "local":
        nbr = neighbours(spec.layout, spec.shape, LOCAL_RADIUS[spec.layout] if radius is None else radius)
    return ContextModel(mode, dims(name, cfg), cfg.d_k, cfg.d_v, len(spec.classes), spec.n_tokens, nbr, cfg.hidden)


def fit(model: ContextModel, X: torch.Tensor, t: torch.Tensor, y: torch.Tensor, cfg: Config, seed: int) -> None:
    """Adam with cosine decay; `seed` fixes the batch order (init is seeded by the caller)."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    g = torch.Generator().manual_seed(seed)
    for _ in range(cfg.epochs):
        model.train()
        for idx in torch.randperm(len(y), generator=g).split(cfg.batch):
            loss = torch.nn.functional.cross_entropy(model(X[idx], t[idx])[0], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()


@torch.no_grad()
def accuracy(model: ContextModel, X, t, y) -> float:
    return 100.0 * (model(X, t)[0].argmax(-1) == y).float().mean().item()


def _train_mode(args) -> tuple[str, str, dict, float]:
    name, mode, cfg, cache = args
    torch.set_num_threads(1)
    T = {k: torch.as_tensor(v) for k, v in build(name, cfg, cache).items() if not k.startswith("display_")}
    torch.manual_seed(TRAIN_SEED)
    model = make_model(name, mode, cfg)
    fit(model, T["X_train"], T["t_train"], T["y_train"], cfg, TRAIN_SEED)
    return name, mode, model.state_dict(), accuracy(model, T["X_test"], T["t_test"], T["y_test"])


def random_attention_weights(name: str, cfg: Config) -> dict[str, torch.Tensor]:
    """A fresh W_Q, W_K, W_V at torch's default init, seeded: Act 3's 'Load random'."""
    torch.manual_seed(RANDOM_W_SEED)
    m = make_model(name, "attention", cfg)
    return {k: v.detach().clone() for k, v in m.state_dict().items() if k.split(".")[0] in ("W_Q", "W_K", "W_V")}


def run(cfg: Config, cache: Path, out_dir: Path, workers: int) -> dict[str, dict]:
    names = list(SHIPPED.values())
    for name in names:
        build(name, cfg, cache)
    jobs = [(name, mode, cfg, cache) for name in names for mode in MODES]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_train_mode, jobs))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in names:
        data = build(name, cfg, cache)
        rows = {mode: (state, acc) for n, mode, state, acc in results if n == name}
        bundle = {
            "name": name, "config": asdict(cfg), "d": dims(name, cfg), "train_seed": TRAIN_SEED,
            "random_w_seed": RANDOM_W_SEED,
            "local_radius": LOCAL_RADIUS[domains.CANDIDATES[name].SPEC.layout],
            "models": {mode: rows[mode][0] for mode in MODES},
            "test_acc": {mode: rows[mode][1] for mode in MODES},
            "random_w": random_attention_weights(name, cfg),
            "display": {k: v for k, v in data.items() if k.endswith("_display") or k.startswith("display_")},
            "train": {k: data[f"{k}_train"] for k in ("X", "t", "y")},
        }
        torch.save(bundle, out_dir / f"{name}.pt")
        summary[name] = bundle["test_acc"]
    return summary
