"""uv run attention gate [--only NAME ...]"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from . import domains, gate

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="attention")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="Stage 0: does each candidate domain need attention?")
    g.add_argument("--only", nargs="+", choices=sorted(domains.CANDIDATES), help="candidates to run")
    g.add_argument("--epochs", type=int, default=gate.Config.epochs)
    g.add_argument("--p", type=int, default=gate.Config.p, help="position dims (0 or 2)")
    g.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    g.add_argument("--out", type=Path, default=ROOT / "notes" / "stage0.json")
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        cfg = gate.Config(epochs=args.epochs, p=args.p)
        names = args.only or list(domains.CANDIDATES)
        report = gate.run(names, cfg, ROOT / "data" / "stage0", args.out, args.workers)
        print(gate.summary(report))
        print(f"wrote {args.out} ({report['elapsed_s']} s)")
