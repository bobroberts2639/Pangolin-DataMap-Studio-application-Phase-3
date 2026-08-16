"""Multi-level HDBSCAN clustering of the 2D layout (sklearn implementation)."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

NOISE = -1  # HDBSCAN noise label


@dataclass(frozen=True)
class ClusterParams:
    """One HDBSCAN run per level; levels ordered coarse -> fine.

    ``min_cluster_sizes`` is expressed as a fraction of n_samples per level
    (falling back to ``min_cluster_size_floor`` absolute minimum), so the same
    project file behaves sensibly across dataset sizes.
    """

    min_cluster_size_fractions: tuple[float, ...] = (0.10, 0.02)
    min_cluster_size_floor: int = 5
    min_samples: int | None = None       # None = sklearn default (min_cluster_size)
    cluster_selection_method: str = "eom"
    cluster_selection_epsilon: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def sizes_for(self, n_samples: int) -> list[int]:
        return [
            max(self.min_cluster_size_floor, int(round(f * n_samples)))
            for f in self.min_cluster_size_fractions
        ]


@dataclass
class ClusterResult:
    """Per-level integer labels; -1 marks noise points."""

    labels_per_level: list[np.ndarray] = field(default_factory=list)

    @property
    def n_levels(self) -> int:
        return len(self.labels_per_level)

    def n_clusters(self, level: int) -> int:
        labels = self.labels_per_level[level]
        return int(len(set(labels[labels != NOISE])))


def cluster_layout(coords: np.ndarray, params: ClusterParams = ClusterParams()) -> ClusterResult:
    """Run HDBSCAN once per hierarchy level over the 2D coordinates."""
    from sklearn.cluster import HDBSCAN  # local import keeps import time low

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected (n, 2) coordinates, got shape {coords.shape}")

    n = coords.shape[0]
    result = ClusterResult()
    for size in params.sizes_for(n):
        size = min(size, max(2, n - 1))
        clusterer = HDBSCAN(
            min_cluster_size=size,
            min_samples=params.min_samples,
            cluster_selection_method=params.cluster_selection_method,
            cluster_selection_epsilon=params.cluster_selection_epsilon,
        )
        labels = clusterer.fit_predict(coords.astype(np.float64))
        result.labels_per_level.append(labels.astype(np.int32))
    return result
