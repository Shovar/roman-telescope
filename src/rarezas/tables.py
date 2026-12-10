"""Parquet helpers with explicit dtypes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class SchemaError(Exception):
    """Artifact columns do not match what the code expects."""


OBJECT_SCHEMA: dict[str, str] = {
    "oid": "int64",
    "x": "float64",
    "y": "float64",
    "area": "float64",
    "flux": "float32",
    "peak": "float32",
    "npix": "int32",
    "a": "float32",
    "b": "float32",
    "theta": "float32",
    "ellipticity": "float32",
    "C": "float32",
    "A": "float32",
    "S": "float32",
    "score": "float32",
    "interest": "float32",
    "s_lof": "float32",
    "s_iso": "float32",
    "s_morph": "float32",
    "neighbors": "list<int64>",
    "flags": "int32",
    "x0": "int32",
    "y0": "int32",
    "size": "int32",
    "fwhm": "float32",
    "kron_radius": "float32",
    "saturation_frac": "float32",
    "p_star": "float32",
    "color_index": "float32",
    "neighbor_dist": "list<float32>",
    "tile_id": "int32",
    "child_of": "int64",
    "group_id": "int64",
    "group_size": "int32",
    "group_score": "float32",
    "group_best": "int64",
    "display_rank": "int32",
}

# Columns added after the first runs: their absence is not a stale schema, the
# app falls back to the score order.  Everything else must be present.
OPTIONAL_COLUMNS = {"interest"}

INT_DEFAULTS = {
    "child_of": -1,
    "group_id": -1,
    "group_best": -1,
    "group_size": 0,
    "display_rank": 0,
}


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_parquet(path: Path) -> pd.DataFrame:
    return pq.read_table(Path(path)).to_pandas()


def parquet_schema(path: Path) -> pa.Schema:
    return pq.read_schema(Path(path))


def _default(col: str, dtype: str, n: int, index: pd.Index):
    if dtype.startswith("list<"):
        inner = np.int64 if dtype == "list<int64>" else np.float32
        return [np.zeros(0, dtype=inner) for _ in range(n)]
    if dtype in {"int32", "int64"}:
        if col in INT_DEFAULTS:
            return np.full(n, INT_DEFAULTS[col], dtype=np.int64)
        if col == "oid":
            return np.arange(n, dtype=np.int64)
        return np.zeros(n, np.int32)
    return [np.nan] * n


def normalize_objects(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    n = len(df)
    for col, dtype in OBJECT_SCHEMA.items():
        if col in df.columns:
            values = df[col]
        else:
            values = pd.Series(_default(col, dtype, n, df.index), index=df.index)
        if dtype.startswith("list<"):
            inner = np.int64 if dtype == "list<int64>" else np.float32
            values = pd.Series(
                [np.asarray(v, dtype=inner) for v in values], index=df.index
            )
        elif dtype == "float32":
            values = pd.to_numeric(values, errors="coerce").astype("float32")
        elif dtype == "float64":
            values = pd.to_numeric(values, errors="coerce").astype("float64")
        elif dtype == "int64":
            values = pd.to_numeric(values, errors="coerce").fillna(-1).astype("int64")
        elif dtype == "int32":
            values = pd.to_numeric(values, errors="coerce").fillna(0).astype("int32")
        out[col] = values
    return out[list(OBJECT_SCHEMA)]


def write_objects(df: pd.DataFrame, run) -> None:
    write_parquet(normalize_objects(df), run.objects)


def read_objects(run) -> pd.DataFrame:
    df = read_parquet(run.objects)
    missing = [
        c for c in OBJECT_SCHEMA
        if c not in df.columns and c not in OPTIONAL_COLUMNS
    ]
    if missing:
        raise SchemaError(
            f"objects.parquet no tiene las columnas {missing}; reejecuta el pipeline"
        )
    return df
