"""uv run attention gate | train | publish | verify"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import domains, export, gate, train
from .data import Config

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
MODELS = ROOT / "data" / "models"
SNAPSHOT = ROOT / "frontend" / "public" / "data"
FIXTURES = ROOT / "frontend" / "tests" / "fixtures"
STAGE0 = ROOT / "notes" / "stage0.json"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="attention")
    sub = ap.add_subparsers(dest="cmd", required=True)
    workers = max(1, (os.cpu_count() or 2) - 1)

    g = sub.add_parser("gate", help="Stage 0: does each candidate domain need attention?")
    g.add_argument("--only", nargs="+", choices=sorted(domains.CANDIDATES), help="candidates to run")
    g.add_argument("--epochs", type=int, default=Config.epochs)
    g.add_argument("--p", type=int, default=Config.p, help="position dims (0 or 2)")
    g.add_argument("--workers", type=int, default=workers)
    g.add_argument("--out", type=Path, default=STAGE0)

    t = sub.add_parser("train", help="train the shipped domains' models -> data/models")
    t.add_argument("--workers", type=int, default=workers)
    sub.add_parser("publish", help="data/models -> the committed snapshot and golden fixtures")
    sub.add_parser("verify", help="re-check the committed snapshot")
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        cfg = Config(epochs=args.epochs, p=args.p)
        names = args.only or list(domains.CANDIDATES)
        report = gate.run(names, cfg, ROOT / "data" / "stage0", args.out, args.workers)
        print(gate.summary(report))
        print(f"wrote {args.out} ({report['elapsed_s']} s)")
    elif args.cmd == "train":
        for name, acc in train.run(Config(), CACHE, MODELS, args.workers).items():
            print(f"{name:6s} " + "  ".join(f"{m} {a:5.1f}" for m, a in acc.items()))
        print(f"wrote {MODELS}")
    elif args.cmd == "publish":
        manifest = export.publish(MODELS, STAGE0, SNAPSHOT, FIXTURES)
        size = sum((SNAPSHOT / f).stat().st_size for f in manifest["files"])
        print(f"wrote {len(manifest['files'])} files to {SNAPSHOT} ({size / 1e6:.2f} MB) and fixtures to {FIXTURES}")
    elif args.cmd == "verify":
        errors = export.verify(SNAPSHOT, FIXTURES)
        for e in errors:
            print("FAIL", e)
        print("snapshot verified" if not errors else f"{len(errors)} failures")
        sys.exit(1 if errors else 0)
