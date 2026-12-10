"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .llm.base import ProviderError
from .pipeline import PipelineError, run_pipeline
from .report import contact_sheet
from .tables import SchemaError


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

    evaluate = sub.add_parser("eval", help="evalúa el corpus de consultas")
    evaluate.add_argument("--run", required=True, help="run id o ruta")
    evaluate.add_argument("--provider", default=None)
    evaluate.add_argument("--model", default=None)
    evaluate.add_argument("--results-dir", default=None)
    evaluate.add_argument("--config", default=None)
    evaluate.add_argument("--dry-run", action="store_true")
    evaluate.add_argument("--explanations", action="store_true")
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
        elif args.command == "eval":
            from .config import load_run
            from .eval import QUERIES_PATH, eval_queries, load_queries, planned_calls
            from .llm.registry import make_provider
            from .tables import read_objects

            cfg = load_config(Path(args.config) if args.config else None)
            candidate = Path(args.run)
            root = candidate if candidate.exists() else Path(cfg["paths"]["runs"]) / args.run
            run = load_run(root)
            results = (
                Path(args.results_dir)
                if args.results_dir
                else Path(cfg["paths"]["results"])
            )
            if args.explanations:
                from .llm.explain import eval_explanations

                provider = make_provider(cfg, args.provider, args.model)
                written = eval_explanations(run, provider, cfg, results)
                print(f"explicaciones en {written}")
            else:
                objects = read_objects(run)
                top_oid = int(objects.loc[objects["score"].idxmax(), "oid"])
                queries = load_queries(QUERIES_PATH, top_oid=top_oid)
                print(
                    f"Se harán hasta {planned_calls(queries)} llamadas "
                    f"({len(queries)} consultas × hasta 2 intentos)"
                )
                if not args.dry_run:
                    provider = make_provider(cfg, args.provider, args.model)
                    report = eval_queries(
                        run, provider, cfg, results, queries=queries
                    )
                    print(f"aciertos: {report['correct']}/{report['total']}")
    except (ConfigError, PipelineError, ProviderError, SchemaError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
