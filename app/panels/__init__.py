"""Parameter panels: one tab per pipeline stage, each bound to a params
dataclass from core/. Panels emit ``changed`` when any field is edited;
MainWindow collects panel values into the live Project."""

from .base import FormPanel
from .cluster_panel import ClusterPanel
from .label_panel import LabelPanel
from .layout_panel import LayoutPanel
from .style_panel import StylePanel

__all__ = ["FormPanel", "LayoutPanel", "ClusterPanel", "LabelPanel", "StylePanel"]
