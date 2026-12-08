"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .pipeline import PipelineError, run_pipeline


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
    except (ConfigError, PipelineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
