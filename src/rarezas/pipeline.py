"""Pipeline orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .config import RunPaths, new_run
from .cutout import cutout_all
from .detect import detect_all
from .filtering import apply_filters, assign_oids, dedupe
from .ingest import Tile, ingest
from .tables import read_objects, read_parquet, write_objects


class PipelineError(Exception):
    """A pipeline step cannot run."""


STEPS: tuple[str, ...] = ("ingest", "detect", "dedupe", "filter", "ids", "cutout")


def _image_size(run: RunPaths) -> tuple[int, int]:
    import yaml

    saved = yaml.safe_load(run.config.read_text())
    image = saved["image"]
    return int(image["width"]), int(image["height"])


def _read_tiles(run: RunPaths) -> list[Tile]:
    df = read_parquet(run.tiles)
    return [
        Tile(tile_id=int(r.tile_id), x0=int(r.x0), y0=int(r.y0), w=int(r.w), h=int(r.h))
        for r in df.itertuples(index=False)
    ]


def _log(run: RunPaths, step: str, seconds: float, note: str = "") -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = f"{stamp} step={step} seconds={seconds:.2f}"
    if note:
        line += f" {note}"
    with open(run.log, "a") as handle:
        handle.write(line + "\n")


def run_pipeline(
    image: Path,
    cfg: dict,
    run_id: str | None = None,
    steps: list[str] | None = None,
    crop: tuple[int, int, int, int] | None = None,
    runs_dir: Path | None = None,
) -> RunPaths:
    run = new_run(image, cfg, run_id=run_id, runs_dir=runs_dir)
    if steps is None:
        selected = list(STEPS)
    else:
        unknown = [s for s in steps if s not in STEPS]
        if unknown:
            raise PipelineError(f"pasos desconocidos: {', '.join(unknown)}")
        selected = [s for s in STEPS if s in steps]

    for step in selected:
        started = perf_counter()
        if step == "ingest":
            tiles = ingest(image, run, cfg, crop=crop)
            note = f"tiles={len(tiles)}"
        elif step == "detect":
            if not run.tiles.exists():
                raise PipelineError("ejecuta antes ingest")
            dets = detect_all(image, _read_tiles(run), cfg, crop=crop)
            dets = dets.copy()
            dets["area"] = dets["npix"].astype(float)
            dets["ellipticity"] = (1.0 - dets["b"] / dets["a"]).astype(float)
            write_objects(dets, run)
            note = f"objects={len(dets)}"
        elif step == "dedupe":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            current = read_objects(run)
            kept = dedupe(current, cfg["filter"]["dedupe_px"])
            write_objects(kept, run)
            note = f"objects={len(kept)} merged={len(current) - len(kept)}"
        elif step == "filter":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            width, height = _image_size(run)
            current = read_objects(run)
            kept = apply_filters(current, width, height, cfg)
            write_objects(kept, run)
            note = f"objects={len(kept)} dropped={len(current) - len(kept)}"
        elif step == "ids":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            kept = assign_oids(read_objects(run))
            write_objects(kept, run)
            note = f"objects={len(kept)}"
        elif step == "cutout":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            cutout_all(image, run, cfg)
            note = f"cutouts={len(read_objects(run))}"
        else:  # pragma: no cover - STEPS is closed
            raise PipelineError(f"paso no implementado: {step}")
        _log(run, step, perf_counter() - started, note)
    return run
