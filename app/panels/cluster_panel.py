"""HDBSCAN clustering parameters panel (two hierarchy levels exposed in UI)."""

from __future__ import annotations

from core.cluster import ClusterParams

from .base import FormPanel

METHODS = ("eom", "leaf")


class ClusterPanel(FormPanel):
    def __init__(self, params: ClusterParams = ClusterParams(), parent=None):
        super().__init__(parent)
        fracs = list(params.min_cluster_size_fractions) + [0.10, 0.02]
        self._coarse = self._add_float(
            "Coarse level size (fraction)", fracs[0], 0.001, 0.5, step=0.005
        )
        self._fine = self._add_float(
            "Fine level size (fraction)", fracs[1], 0.001, 0.5, step=0.005
        )
        self._floor = self._add_int(
            "Min cluster size floor", params.min_cluster_size_floor, 2, 1000
        )
        self._method = self._add_combo(
            "Selection method", params.cluster_selection_method, METHODS
        )
        self._epsilon = self._add_float(
            "Selection epsilon", params.cluster_selection_epsilon, 0.0, 5.0
        )

    def params(self) -> ClusterParams:
        return ClusterParams(
            min_cluster_size_fractions=(self._coarse.value(), self._fine.value()),
            min_cluster_size_floor=self._floor.value(),
            cluster_selection_method=self._method.currentText(),
            cluster_selection_epsilon=self._epsilon.value(),
        )

    def set_params(self, p: ClusterParams) -> None:
        fracs = list(p.min_cluster_size_fractions) + [0.10, 0.02]
        self._coarse.setValue(fracs[0])
        self._fine.setValue(fracs[1])
        self._floor.setValue(p.min_cluster_size_floor)
        self._method.setCurrentText(p.cluster_selection_method)
        self._epsilon.setValue(p.cluster_selection_epsilon)
