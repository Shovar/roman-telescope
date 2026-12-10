"""Configuration loading and run layout."""

from __future__ import annotations

import copy
import hashlib
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

import numpy
import pyarrow
import sklearn

try:  # torch/transformers are optional at import time for config-only use
    import torch
except Exception:  # pragma: no cover
    torch = None


class ConfigError(Exception):
    """Invalid configuration."""


DEFAULT_CONFIG: dict = {
    "tile": {"size": 512, "overlap": 64},
    "detect": {
        # Sigma units against SEP's local RMS map.  The old scalar-err path in
        # SEP compares ``thresh`` as an absolute level after the matched filter,
        # which on 8-bit noise was effectively ~3.5 sigma; keep that operating
        # point now that the threshold really is in sigma.
        "threshold_sigma": 3.5,
        "minarea": 5,
        "background_box": 64,
        "background_filter": 3,
        "deblend_cont": 0.005,
        "diffuse": {
            "enabled": True,
            "sigma": 2.0,
            "threshold_sigma": 5.0,
            "minarea": 16,
        },
        "nodata_dilate": 4,
        "reject_tile_span": 0.8,
    },
    "filter": {
        "dedupe_px": 3,
        "border_px": 8,
        "flag_border_px": 16,
        "star_fwhm_ratio": 1.2,
        "star_flux_peak_factor": 1.3,
        # Level in native units.  null means "fraction of the dtype ceiling";
        # 0.98 * 255 = 250 for 8-bit data, 0.98 * 65535 for uint16.
        "saturation_value": None,
        "saturation_frac": 0.98,
        # Fraction of the detection that must be clipped before it is dropped.
        # 1.0 keeps saturated cores and only flags them: in a stretched press
        # JPEG the nucleus of a bright galaxy sits at 255, and dropping it
        # deleted exactly the objects the app is meant to surface.
        "saturation_drop": 1.0,
        "saturation_flag": 0.01,
        "streak_ratio": 12.0,
        "streak_b_max": 8.0,
        "streak_a_min": 15.0,
        "max_objects": 20000,
    },
    "cutout": {"min_side": 64, "kron_scale": 3.0, "size": 96, "asinh_a": 0.1},
    "group": {"scale": 1.0},
    "star": {
        "reference": None,
        "k": 3,
        "tau": 0.05,
        "penalty": True,
        "alpha": 0.5,
        "rerank_from": 51,
    },
    "embed": {
        "model": "facebook/dinov2-small",
        "batch": 128,
        "device": "auto",
        # Full-frame resize, no center crop: the stock 256->224 crop lost
        # ~12 % of every border, which on a cutout is the object's outskirts.
        "input_size": 224,
    },
    "classify": {"batch": 32, "device": "auto"},
    "score": {
        "pca_dims": 32,
        "lof_k": 20,
        "iforest_estimators": 200,
        "iforest_seed": 42,
        "z_cap": 5.0,
        "weights": {"lof": 0.4, "iso": 0.4, "morph": 0.2},
        "neighbors": 8,
        "interest": {
            "extent": 0.45,
            "color": 0.25,
            "structure": 0.15,
            "group": 0.15,
            "star_penalty": 0.5,
        },
    },
    "color": {"threshold": 0.05},
    "preview": {"max_side": 1600},
    "seed": 42,
    "llm": {
        "provider": "openai_compat",
        "model": "llama3.2:3b",
        "base_url": "http://localhost:11434/v1",
        "temperature": 0,
        "timeout_s": 120,
        "api_key_env": None,
    },
    "paths": {"data": "data", "runs": "runs", "cache": "cache", "results": "results"},
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PATH = _REPO_ROOT / "config" / "default.yaml"


@dataclass(frozen=True)
class RunPaths:
    root: Path
    config: Path
    tiles: Path
    objects: Path
    embeddings: Path
    cutouts: Path
    preview: Path
    explanations: Path
    log: Path
    results: Path


def _merge(base: dict, override: dict, path: tuple[str, ...] = ()) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        key_path = path + (key,)
        if key not in out:
            raise ConfigError(f"clave desconocida: {'.'.join(key_path)}")
        if isinstance(out[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"se esperaba un mapa en {'.'.join(key_path)}")
            out[key] = _merge(out[key], value, key_path)
        else:
            if isinstance(value, dict):
                raise ConfigError(f"se esperaba un valor en {'.'.join(key_path)}")
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML inválido en {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"la configuración de {path} debe ser un mapa")
    return data


def validate(cfg: dict) -> None:
    weights = cfg["score"]["weights"]
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ConfigError("score.weights debe sumar 1")
    if cfg["tile"]["overlap"] >= cfg["tile"]["size"]:
        raise ConfigError("tile.overlap debe ser menor que tile.size")
    if cfg["filter"]["border_px"] > cfg["filter"]["flag_border_px"]:
        raise ConfigError("filter.border_px no puede superar flag_border_px")
    if not 0 <= cfg["detect"]["threshold_sigma"] <= 20:
        raise ConfigError("detect.threshold_sigma fuera de rango")
    if cfg["group"]["scale"] <= 0:
        raise ConfigError("group.scale debe ser positivo")
    if not 0 < float(cfg["filter"]["saturation_frac"]) <= 1:
        raise ConfigError("filter.saturation_frac debe estar en (0, 1]")
    if not 0 < float(cfg["filter"]["saturation_drop"]) <= 1:
        raise ConfigError("filter.saturation_drop debe estar en (0, 1] (1 = solo marcar)")
    diffuse = cfg["detect"].get("diffuse", {})
    if diffuse.get("enabled") and float(diffuse.get("sigma", 0)) <= 0:
        raise ConfigError("detect.diffuse.sigma debe ser positivo")
    if int(cfg["star"]["k"]) < 1:
        raise ConfigError("star.k debe ser >= 1")
    if not 0 < float(cfg["star"]["tau"]) <= 1:
        raise ConfigError("star.tau debe estar en (0, 1]")
    if not 0 < float(cfg["star"]["alpha"]) <= 1:
        raise ConfigError("star.alpha debe estar en (0, 1]")
    if int(cfg["star"]["rerank_from"]) < 1:
        raise ConfigError("star.rerank_from debe ser >= 1")
    if int(cfg["classify"]["batch"]) < 1:
        raise ConfigError("classify.batch debe ser >= 1")


def load_config(path: Path | None = None) -> dict:
    """Load defaults, then the default.yaml on disk, then the user's YAML."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if _DEFAULT_PATH.exists():
        cfg = _merge(cfg, _read_yaml(_DEFAULT_PATH))
    if path is not None:
        cfg = _merge(cfg, _read_yaml(Path(path)))
    validate(cfg)
    cfg["paths"] = {k: str((Path.cwd() / v).resolve()) for k, v in cfg["paths"].items()}
    return cfg


def load_vocab(path: Path | None = None) -> dict:
    path = Path(path) if path else _REPO_ROOT / "config" / "vocab.yaml"
    data = _read_yaml(path)
    return {str(k): dict(v) for k, v in data.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions() -> dict:
    from PIL import Image  # local import keeps config light

    return {
        "python": str(platform.python_version()),
        "numpy": str(numpy.__version__),
        "pyarrow": str(pyarrow.__version__),
        "sklearn": str(sklearn.__version__),
        "torch": str(getattr(torch, "__version__", None)),
        "pillow": str(Image.__version__),
    }


def run_paths(root: Path) -> RunPaths:
    root = Path(root)
    return RunPaths(
        root=root,
        config=root / "config.yaml",
        tiles=root / "tiles.parquet",
        objects=root / "objects.parquet",
        embeddings=root / "embeddings.npy",
        cutouts=root / "cutouts",
        preview=root / "preview.png",
        explanations=root / "explanations.parquet",
        log=root / "run.log",
        results=root.parent.parent / "results",
    )


def new_run(
    image: Path,
    cfg: dict,
    run_id: str | None = None,
    runs_dir: Path | None = None,
) -> RunPaths:
    image = Path(image)
    if not image.exists():
        raise ConfigError(f"no existe la imagen: {image}")
    from .imageio import image_size
    from .zoobot import MODEL_REPOSITORY, MODEL_REVISION, MODEL_SHA256

    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}-{image.stem}"
    base = Path(runs_dir) if runs_dir is not None else Path(cfg["paths"]["runs"])
    run = run_paths(base / run_id)
    run.root.mkdir(parents=True, exist_ok=True)
    run.cutouts.mkdir(parents=True, exist_ok=True)
    width, height = image_size(image)
    saved = copy.deepcopy(cfg)
    saved["run_id"] = run_id
    saved["classifier"] = "zoobot-euclid-v1"
    saved["classification_model"] = {
        "repository": MODEL_REPOSITORY,
        "revision": MODEL_REVISION,
        "sha256": MODEL_SHA256,
        "input": "RGB, resize 224x224, float32 [0,1]",
    }
    saved["created_at"] = datetime.now(timezone.utc).isoformat()
    saved["seed"] = cfg["seed"]
    saved["versions"] = _versions()
    saved["image"] = {
        "path": str(image.resolve()),
        "sha256": sha256_file(image),
        "width": width,
        "height": height,
        "crop": None,
        "wcs": None,
    }
    run.config.write_text(yaml.safe_dump(saved, sort_keys=False, allow_unicode=True))
    return run


def load_run(root: Path) -> RunPaths:
    root = Path(root)
    run = run_paths(root)
    if not run.config.exists():
        raise ConfigError(f"no es una ejecución válida: {root}")
    return run
