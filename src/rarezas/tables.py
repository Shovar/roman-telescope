"""Parquet helpers with explicit dtypes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class SchemaError(Exception):
    """Artifact columns do not match what the code expects."""


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_parquet(path: Path) -> pd.DataFrame:
    return pq.read_table(Path(path)).to_pandas()


def parquet_schema(path: Path) -> pa.Schema:
    return pq.read_schema(Path(path))
