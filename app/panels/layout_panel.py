"""UMAP layout parameters panel."""

from __future__ import annotations

from core.layout import LayoutParams

from .base import FormPanel

METRICS = ("cosine", "euclidean", "manhattan", "correlation", "chebyshev")


class LayoutPanel(FormPanel):
    def __init__(self, params: LayoutParams = LayoutParams(), parent=None):
        super().__init__(parent)
        self._n_neighbors = self._add_int("Neighbors", params.n_neighbors, 2, 200)
        self._min_dist = self._add_float("Min distance", params.min_dist, 0.0, 0.99)
        self._metric = self._add_combo("Metric", params.metric, METRICS)
        self._seed = self._add_int("Random seed", params.random_state, 0, 2**31 - 1)

    def params(self) -> LayoutParams:
        return LayoutParams(
            n_neighbors=self._n_neighbors.value(),
            min_dist=self._min_dist.value(),
            metric=self._metric.currentText(),
            random_state=self._seed.value(),
        )

    def set_params(self, p: LayoutParams) -> None:
        self._n_neighbors.setValue(p.n_neighbors)
        self._min_dist.setValue(p.min_dist)
        self._metric.setCurrentText(p.metric)
        self._seed.setValue(p.random_state)
