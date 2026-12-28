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
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import domains
from .data import SPLITS, Config, build, dims
from .train import accuracy, fit, make_model

MARGIN = 15.0  # percentage points
SEEDS = (0, 1, 2)
EVAL = ("train", "val", "test")


def local_variants(spec) -> dict[str, int]:
    """Local-window radii to try: +-1 and +-2 in a sequence, 3x3 in the grid."""
    return {"local_r1": 1, "local_r2": 2} if spec.layout == "seq" else {"local_3x3": 1}


def train_one(args) -> dict:
    name, variant, seed, cfg, cache = args
    torch.set_num_threads(1)
    spec = domains.CANDIDATES[name].SPEC
    T = {k: torch.as_tensor(v) for k, v in build(name, cfg, cache).items() if not k.startswith("display_")}
    mode, radius = variant, None
    if variant.startswith("local"):
        mode, radius = "local", local_variants(spec)[variant]
    if variant == "attention_nopos":
        mode = "attention"
        for s in EVAL:
            T[f"X_{s}"] = T[f"X_{s}"].clone()
            T[f"X_{s}"][..., dims(name, cfg) - cfg.p :] = 0
    torch.manual_seed(seed)
    model = make_model(name, mode, cfg, radius)
    fit(model, T["X_train"], T["t_train"], T["y_train"], cfg, seed)
    res = {"candidate": name, "variant": variant, "seed": seed}
    with torch.no_grad():
        for s in EVAL:
            logits, _ = model(T[f"X_{s}"], T[f"t_{s}"])
            res[f"acc_{s}"] = accuracy(model, T[f"X_{s}"], T[f"t_{s}"], T[f"y_{s}"])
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

    report = {"margin_points": MARGIN, "seeds": list(SEEDS), "splits": {k: SPLITS[k][0] for k in EVAL},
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
