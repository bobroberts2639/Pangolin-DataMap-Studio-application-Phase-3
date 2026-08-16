"""Seeded UMAP 2D layout stage."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class LayoutParams:
    """UMAP parameters. random_state is mandatory and stored in the project file."""

    n_neighbors: int = 15
    min_dist: float = 0.1
    metric: str = "cosine"
    random_state: int = 42
    n_epochs: int | None = None  # None = umap default

    def to_dict(self) -> dict:
        return asdict(self)


def compute_layout(embeddings: np.ndarray, params: LayoutParams = LayoutParams()) -> np.ndarray:
    """Project embeddings to 2D with UMAP. Deterministic for a fixed random_state.

    Returns float32 array of shape (n_samples, 2).
    """
    import umap  # local import: keeps module import cheap and core GUI-free

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")
    n = embeddings.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 samples for a layout.")

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(params.n_neighbors, n - 1),
        min_dist=params.min_dist,
        metric=params.metric,
        random_state=params.random_state,  # forces deterministic (single-thread) path
        n_epochs=params.n_epochs,
    )
    coords = reducer.fit_transform(embeddings)
    return np.ascontiguousarray(coords, dtype=np.float32)
