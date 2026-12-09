"""Soft star probability from a small reviewed reference set.

Classical morphology fails on this JPEG: the diffraction spikes inflate the
FWHM and the half-light radius, so the reviewed stars overlap the interesting
galaxies on every radial or angular feature that was measured.  The only
feature that separated them was the DINO embedding itself, so this module
builds a k-NN star probability from a handful of reviewed examples.

The penalty is deliberately soft (``score *= 1 - p_star``) and never drops an
object: an edge-on disk that merely looks point-like loses a little score but
can still surface.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .regression import is_positive, label_tokens

# Labels that describe a genuine, resolved object (used as the non-star side).
GALAXY_EXCLUDE = ("estrella", "ruido", "duplicado")


def _match(objects: pd.DataFrame, rows: pd.DataFrame, tol: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Indices in ``objects`` matching reference rows by position (oids drift)."""
    ox = objects["x"].to_numpy(dtype=float)
    oy = objects["y"].to_numpy(dtype=float)
    out_index = []
    row_index = []
    for i, row in enumerate(rows.itertuples(index=False)):
        d2 = (ox - float(row.x)) ** 2 + (oy - float(row.y)) ** 2
        j = int(np.argmin(d2))
        if d2[j] <= tol * tol:
            out_index.append(j)
            row_index.append(i)
    return np.asarray(out_index, dtype=int), np.asarray(row_index, dtype=int)


def _is_star(label: str) -> bool:
    return "estrella" in label_tokens(label)


def _is_galaxy(label: str) -> bool:
    tokens = label_tokens(label)
    return is_positive(label) and not any(t in tokens for t in GALAXY_EXCLUDE)


def reference_sets(
    objects: pd.DataFrame, labels: pd.DataFrame, tol: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    stars = labels[labels["label"].map(_is_star)]
    galaxies = labels[labels["label"].map(_is_galaxy)]
    star_idx, _ = _match(objects, stars, tol)
    galaxy_idx, _ = _match(objects, galaxies, tol)
    return star_idx, galaxy_idx


def star_probability(
    objects: pd.DataFrame,
    embeddings: np.ndarray,
    labels: pd.DataFrame,
    k: int = 3,
    tau: float = 0.05,
    tol: float = 5.0,
) -> np.ndarray:
    """Probability that each object is a star, from k-NN cosine similarity.

    Similarity to the reviewed stars is compared with similarity to the
    reviewed galaxies; the difference goes through a logistic.  A reference
    object never votes for itself.
    """
    x = np.asarray(embeddings, dtype=float)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norm, 1e-9)
    n = len(objects)
    p = np.zeros(n, dtype=np.float32)

    star_idx, galaxy_idx = reference_sets(objects, labels, tol)
    if len(star_idx) < 2 or len(galaxy_idx) < 2:
        return p

    sim = x @ x.T
    for i in range(n):
        s = sim[i, star_idx]
        g = sim[i, galaxy_idx]
        # Leave the object out of its own reference set.
        if i in star_idx:
            s = np.delete(s, int(np.where(star_idx == i)[0][0]))
        if i in galaxy_idx:
            g = np.delete(g, int(np.where(galaxy_idx == i)[0][0]))
        if s.size == 0 or g.size == 0:
            continue
        s_top = np.sort(s)[-min(k, s.size):].mean()
        g_top = np.sort(g)[-min(k, g.size):].mean()
        p[i] = 1.0 / (1.0 + np.exp(-(s_top - g_top) / tau))
    return p


def load_reference(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    missing = {"x", "y", "label"} - set(labels.columns)
    if missing:
        raise ValueError(f"faltan columnas en {path}: {sorted(missing)}")
    return labels


def apply_star_penalty(
    objects: pd.DataFrame, p_star: np.ndarray, penalty: bool = True
) -> pd.DataFrame:
    """Attach ``p_star`` and, optionally, apply the soft score penalty."""
    out = objects.copy()
    # Cap the penalty: the rule is soft, so a confident star keeps a small
    # non-zero score and can still surface if nothing else competes.
    out["p_star"] = np.minimum(np.asarray(p_star, dtype=np.float32), 0.95)
    if penalty:
        out["score"] = (
            out["score"].to_numpy(dtype=float) * (1.0 - out["p_star"])
        ).astype(np.float32)
    return out
