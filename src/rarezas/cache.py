import sqlite3
from pathlib import Path

import numpy as np


class EmbeddingCache:
    """Tiny SQLite cache mapping a content+model key to a float32 vector."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
        )
        self._conn.commit()

    def get(self, key: str) -> np.ndarray | None:
        row = self._conn.execute(
            "SELECT dim, vec FROM embeddings WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        dim, blob = row
        return np.frombuffer(blob, dtype=np.float32, count=dim).copy()

    def put(self, key: str, vec: np.ndarray) -> None:
        arr = np.asarray(vec, dtype=np.float32)
        self._conn.execute(
            "INSERT OR REPLACE INTO embeddings (key, dim, vec) VALUES (?, ?, ?)",
            (key, int(arr.size), arr.tobytes()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
