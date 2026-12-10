"""Pipeline orchestration."""

from __future__ import annotations

import csv
import resource
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .config import RunPaths, load_run, new_run
from .cutout import cutout_all
from .detect import detect_all
from .embed import embed_all
from .filtering import apply_filters, assign_oids, dedupe
from .grouping import add_group_scores, containment_groups
from .ingest import Tile, ingest
from .morph import morph_all
from .score import attach_interest, score_all
from .star import attach_p_star, load_reference, rerank_evidence, star_probability
from .tables import read_objects, read_parquet, write_objects


class PipelineError(Exception):
    """A pipeline step cannot run."""


STEPS: tuple[str, ...] = (
    "ingest",
    "detect",
    "dedupe",
    "filter",
    "ids",
    "group",
    "cutout",
    "embed",
    "morph",
    "score",
)

LOG_COLUMNS = ["timestamp", "step", "seconds", "rss_mb", "n_objects", "note"]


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


def _rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def _log(run: RunPaths, step: str, seconds: float, n_objects: int, note: str = "") -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fresh = not run.log.exists() or run.log.stat().st_size == 0
    with open(run.log, "a", newline="") as handle:
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([stamp, step, round(seconds, 2), round(_rss_mb(), 1), n_objects, note])


def run_pipeline(
    image: Path,
    cfg: dict,
    run_id: str | None = None,
    steps: list[str] | None = None,
    crop: tuple[int, int, int, int] | None = None,
    runs_dir: Path | None = None,
) -> RunPaths:
    base = Path(runs_dir) if runs_dir is not None else Path(cfg["paths"]["runs"])
    existing = base / run_id / "config.yaml" if run_id else None
    if existing is not None and existing.exists():
        run = load_run(existing.parent)
        import yaml

        saved = yaml.safe_load(run.config.read_text()) or {}
        saved_crop = saved.get("image", {}).get("crop")
        if crop is not None and saved_crop is not None and list(crop) != list(saved_crop):
            raise PipelineError(
                f"la ejecución {run_id} ya existe con otro recorte {saved_crop}"
            )
        if crop is None and saved_crop is not None:
            crop = tuple(saved_crop)
    else:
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
        n_objects = 0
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
            n_objects = len(dets)
            note = f"objects={n_objects}"
        elif step == "dedupe":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            current = read_objects(run)
            kept = dedupe(current, cfg["filter"]["dedupe_px"])
            write_objects(kept, run)
            n_objects = len(kept)
            note = f"objects={n_objects} merged={len(current) - len(kept)}"
        elif step == "filter":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            width, height = _image_size(run)
            current = read_objects(run)
            kept = apply_filters(current, width, height, cfg)
            write_objects(kept, run)
            n_objects = len(kept)
            fc = cfg["filter"]
            note = (
                f"objects={n_objects} dropped={len(current) - len(kept)} "
                f"star_fwhm_ratio={fc['star_fwhm_ratio']} "
                f"star_flux_peak_factor={fc['star_flux_peak_factor']}"
            )
        elif step == "ids":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            kept = assign_oids(read_objects(run))
            write_objects(kept, run)
            n_objects = len(kept)
            note = f"objects={n_objects}"
        elif step == "group":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes ids")
            current = read_objects(run)
            grouped = containment_groups(current, float(cfg["group"]["scale"]))
            write_objects(grouped, run)
            n_objects = len(grouped)
            n_groups = int(grouped["group_id"].nunique())
            n_children = int((grouped["child_of"] >= 0).sum())
            note = f"groups={n_groups} children={n_children}"
        elif step == "cutout":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            cutout_all(image, run, cfg)
            n_objects = len(read_objects(run))
            note = f"cutouts={n_objects} asinh_a={cfg['cutout']['asinh_a']}"
        elif step == "embed":
            if not run.cutouts.exists():
                raise PipelineError("ejecuta antes cutout")
            vectors = embed_all(run, cfg)
            n_objects = len(vectors)
            note = f"embeddings={vectors.shape[0]}x{vectors.shape[1]}"
        elif step == "morph":
            if not run.objects.exists():
                raise PipelineError("ejecuta antes detect")
            current = read_objects(run)
            measured = morph_all(image, run, cfg)
            merged = current.drop(
                columns=[c for c in ("C", "A", "S", "color_index") if c in current.columns]
            ).merge(measured, on="oid", how="left")
            write_objects(merged, run)
            n_objects = len(merged)
            note = f"morph={n_objects}"
        elif step == "score":
            if not run.embeddings.exists():
                raise PipelineError("ejecuta antes embed")
            current = read_objects(run)
            scored = score_all(current, np.load(run.embeddings), cfg)
            # Labels written from the app live in the run.  They are added to
            # the configured reference rather than replacing it: one review
            # click must not throw away a curated set (p_star needs at least
            # two stars and two galaxies to say anything at all).
            sources = []
            configured = cfg["star"].get("reference")
            if configured:
                sources.append(Path(configured))
            local_labels = run.root / "labels.csv"
            if local_labels.exists():
                sources.append(local_labels)
            labels = (
                pd.concat([load_reference(path) for path in sources], ignore_index=True)
                if sources
                else None
            )
            stars = 0.0
            if labels is not None and not labels.empty:
                p_star = star_probability(
                    scored,
                    np.load(run.embeddings),
                    labels,
                    k=int(cfg["star"]["k"]),
                    tau=float(cfg["star"]["tau"]),
                )
                scored = attach_p_star(scored, p_star)
                stars = float(np.mean(p_star))
            scored = add_group_scores(scored)
            scored = attach_interest(scored, cfg)
            if labels is not None and not labels.empty and bool(cfg["star"].get("penalty")):
                scored = rerank_evidence(
                    scored,
                    alpha=float(cfg["star"].get("alpha", 0.5)),
                    min_rank=int(cfg["star"].get("rerank_from", 51)),
                )
            write_objects(scored, run)
            n_objects = len(scored)
            note = (
                f"scored={n_objects} top_group_score={scored['group_score'].max():.3f} "
                f"mean_p_star={stars:.3f}"
            )
        else:  # pragma: no cover - STEPS is closed
            raise PipelineError(f"paso no implementado: {step}")
        _log(run, step, perf_counter() - started, n_objects, note)
    return run
