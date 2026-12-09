"""Star probability from a small reviewed reference set, plus a gated re-rank.

Classical morphology fails on this JPEG: the diffraction spikes inflate the
FWHM and the half-light radius, so the reviewed stars overlap the interesting
galaxies on every radial or angular feature that was measured.  The only
feature that separated them was the DINO embedding itself, so this module
builds a k-NN star probability from a handful of reviewed examples.

Applying ``score *= 1 - p_star`` to the whole ranking was measured to *lower*
precision@50: demoting a star on the first page only promotes an unlabelled
neighbour, because every reviewed positive is already on that page.  Below the
first page the opposite holds: on the 150 objects labelled in ranks 51-300 the
same demotion raised positive density from 0.26 to 0.40 at 20 rows (10/10
IForest seeds).  So the re-rank is gated: the first ``min_rank - 1`` groups
keep their order and the tail is ordered by ``score * (1 - alpha * p_star)``.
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


def attach_p_star(objects: pd.DataFrame, p_star: np.ndarray) -> pd.DataFrame:
    """Attach ``p_star`` without touching the score."""
    out = objects.copy()
    # Cap the penalty: the rule is soft, so a confident star keeps a small
    # non-zero score and can still surface if nothing else competes.
    out["p_star"] = np.minimum(np.asarray(p_star, dtype=np.float32), 0.95)
    return out


def rerank_evidence(
    objects: pd.DataFrame, alpha: float = 0.5, min_rank: int = 51
) -> pd.DataFrame:
    """Add ``display_rank`` demoting probable stars below the first page.

    The first ``min_rank - 1`` ranked units keep their order (the reviewed
    top-50 is the reference and does not move).  Everything after is ordered
    by ``score * (1 - alpha * p_star)``, where a group uses its best member's
    score and its most star-like ``p_star``.
    """
    out = objects.copy()
    if "p_star" not in out.columns or len(out) == 0:
        return out

    grouped = "group_id" in out.columns and bool((out["group_id"] >= 0).any())
    if grouped:
        score_col = "group_score" if "group_score" in out.columns else "score"
        key = (
            out.groupby("group_id", sort=False)
            .agg(
                score=(score_col, "max"),
                p_star=("p_star", "max"),
                oid=("oid", "min"),
            )
            .reset_index()
            .rename(columns={"group_id": "unit"})
        )
    else:
        key = out[["oid", "score", "p_star"]].rename(columns={"oid": "unit"})

    key = key.sort_values(["score", "unit"], ascending=[False, True]).reset_index(drop=True)
    cut = max(0, min_rank - 1)
    head = key.iloc[:cut].copy()
    tail = key.iloc[cut:].copy()
    tail["evidence"] = tail["score"].to_numpy(dtype=float) * (
        1.0 - alpha * tail["p_star"].to_numpy(dtype=float)
    )
    tail = tail.sort_values(
        ["evidence", "score", "unit"], ascending=[False, False, True]
    )
    ordered = pd.concat([head, tail], ignore_index=True)
    ordered["display_rank"] = np.arange(1, len(ordered) + 1, dtype=np.int32)

    unit_of_row = out["group_id"] if grouped else out["oid"]
    mapping = pd.Series(
        ordered["display_rank"].to_numpy(), index=ordered["unit"].to_numpy()
    )
    out["display_rank"] = unit_of_row.map(mapping).astype("int32")
    return out
