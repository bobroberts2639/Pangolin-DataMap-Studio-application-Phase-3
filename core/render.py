"""Thin rendering wrapper over datamapplot (MIT).

DataMap Studio does NOT reimplement rendering: static PNGs come from
``datamapplot.create_plot`` and interactive HTML from
``datamapplot.create_interactive_plot``. This module only adapts pipeline
outputs to those calls and applies offline-safe defaults.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

PathLike = Union[str, Path]

# Locally-available font: avoids datamapplot fetching Google Fonts at runtime.
OFFLINE_FONT = "DejaVu Sans"


@dataclass(frozen=True)
class RenderParams:
    """Common render settings; ``extra`` passes through to datamapplot untouched.

    Styling fields default to ``None`` meaning "leave datamapplot's own default
    alone". This keeps renders byte-identical to the Phase 1 output unless a
    setting is explicitly changed — which is what makes the golden-image test
    stable across the addition of these controls.
    """

    darkmode: bool = False
    title: Optional[str] = None
    sub_title: Optional[str] = None
    font_family: str = OFFLINE_FONT
    figsize: tuple[float, float] = (10.0, 10.0)
    dpi: int = 150
    noise_label: str = "Unlabelled"

    # --- Phase 3 styling ---
    palette: Optional[str] = None          # categorical palette for cluster labels
    color_by_column: Optional[str] = None  # metadata column driving point colour
    point_size: Optional[float] = None
    point_alpha: Optional[float] = None
    label_font_size: Optional[float] = None
    label_outline: Optional[bool] = None
    show_density: Optional[bool] = None

    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def style_kwargs(self) -> dict[str, Any]:
        """Translate the styling fields into datamapplot keyword arguments.

        Only fields the user actually set are emitted, so unset styling never
        overrides a datamapplot default.
        """
        mapping = {
            "point_size": self.point_size,
            "alpha": self.point_alpha,
            "label_font_size": self.label_font_size,
            "add_glow": self.show_density,
        }
        kwargs = {k: v for k, v in mapping.items() if v is not None}
        if self.label_outline is not None:
            kwargs["label_over_points"] = self.label_outline
        return kwargs


def supported_kwargs(func, kwargs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Split ``kwargs`` into those ``func`` accepts and those it does not.

    datamapplot's styling keyword names vary across versions. Rather than crash
    on an unknown one, callers drop it and report it, so a render always
    produces a map and the user is told which setting had no effect.
    """
    import inspect

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return dict(kwargs), []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs), []  # **kwargs: everything is accepted

    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    dropped = sorted(set(kwargs) - set(accepted))
    return accepted, dropped


def _warn_dropped(dropped: list[str], func_name: str) -> None:
    if dropped:
        warnings.warn(
            f"{func_name} does not accept {dropped} in this datamapplot version; "
            f"those style settings were ignored.",
            RuntimeWarning,
            stacklevel=3,
        )


def render_static_png(
    coords: np.ndarray,
    point_labels: np.ndarray,
    out_path: PathLike,
    params: RenderParams = RenderParams(),
    label_colors: Optional[dict[str, str]] = None,
    point_colors: Optional[list[str]] = None,
) -> Path:
    """Render a static datamap PNG via datamapplot.create_plot."""
    import matplotlib

    matplotlib.use("Agg")  # headless-safe
    import datamapplot

    optional: dict[str, Any] = params.style_kwargs()
    if label_colors is not None:
        optional["label_color_map"] = label_colors
    if point_colors is not None:
        optional["marker_color_array"] = point_colors
    optional.update(params.extra)
    accepted, dropped = supported_kwargs(datamapplot.create_plot, optional)
    _warn_dropped(dropped, "datamapplot.create_plot")

    fig, _ax = datamapplot.create_plot(
        coords,
        point_labels,
        darkmode=params.darkmode,
        title=params.title,
        sub_title=params.sub_title,
        fontfamily=params.font_family,
        figsize=params.figsize,
        noise_label=params.noise_label,
        **accepted,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=params.dpi, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out_path


def render_interactive_html(
    coords: np.ndarray,
    point_labels: np.ndarray,
    out_path: PathLike,
    hover_text: Optional[list[str]] = None,
    params: RenderParams = RenderParams(),
    label_colors: Optional[dict[str, str]] = None,
    point_colors: Optional[list[str]] = None,
) -> Path:
    """Render a zoomable/searchable HTML datamap via create_interactive_plot.

    ``inline_data=True`` keeps everything in one self-contained file with no
    runtime network dependency for the data itself.
    """
    import datamapplot

    base: dict[str, Any] = dict(
        darkmode=params.darkmode,
        title=params.title or "",
        sub_title=params.sub_title or "",
        font_family=params.font_family,
        noise_label=params.noise_label,
        inline_data=True,
        enable_search=True,
    )

    optional: dict[str, Any] = params.style_kwargs()
    if hover_text is not None:
        optional["hover_text"] = hover_text
    if label_colors is not None:
        optional["label_color_map"] = label_colors
    if point_colors is not None:
        optional["marker_color_array"] = point_colors
    optional.update(params.extra)
    accepted, dropped = supported_kwargs(datamapplot.create_interactive_plot, optional)
    _warn_dropped(dropped, "datamapplot.create_interactive_plot")

    plot = datamapplot.create_interactive_plot(coords, point_labels, **{**base, **accepted})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot.save(str(out_path))
    return out_path
