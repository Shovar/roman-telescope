"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .pipeline import PipelineError, run_pipeline
from .report import contact_sheet


def _parse_crop(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--crop necesita x0,y0,w,h")
    try:
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--crop necesita enteros") from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rarezas")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="procesa una imagen")
    run.add_argument("--image", required=True)
    run.add_argument("--run-id", default=None)
    run.add_argument("--runs-dir", default=None)
    run.add_argument("--steps", default=None, help="lista separada por comas")
    run.add_argument("--crop", default=None, help="x0,y0,w,h")
    run.add_argument("--config", default=None)

    report = sub.add_parser("report", help="hoja de contactos del top N")
    report.add_argument("--run", required=True, help="run id o ruta")
    report.add_argument("--top", type=int, default=50)
    report.add_argument("--out", default=None)
    report.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "run":
            cfg = load_config(Path(args.config) if args.config else None)
            steps = [s.strip() for s in args.steps.split(",")] if args.steps else None
            run = run_pipeline(
                Path(args.image),
                cfg,
                run_id=args.run_id,
                steps=steps,
                crop=_parse_crop(args.crop),
                runs_dir=Path(args.runs_dir) if args.runs_dir else None,
            )
            print(f"ejecución escrita en {run.root}")
        elif args.command == "report":
            from .config import load_run

            cfg = load_config(Path(args.config) if args.config else None)
            candidate = Path(args.run)
            root = candidate if candidate.exists() else Path(cfg["paths"]["runs"]) / args.run
            run = load_run(root)
            out = Path(args.out) if args.out else run.root / f"top{args.top}.png"
            written = contact_sheet(run, args.top, out)
            print(f"hoja de contactos en {written}")
    except (ConfigError, PipelineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
