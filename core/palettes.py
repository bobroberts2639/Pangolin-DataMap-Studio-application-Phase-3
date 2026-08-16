"""Colour palettes, with colourblind-safe options as the defaults.

Design notes
------------
Categorical palettes are **vendored as explicit hex lists** rather than pulled
from a library at runtime, so the app stays fully offline and the exact colours
are pinned (a palette that silently changes between library versions would break
the golden-image test). The vendored sets are published, widely-used
colour-vision-deficiency (CVD) safe schemes:

- ``okabe-ito``   — Okabe & Ito (2008), 8 colours, the standard CVD-safe set
- ``tol-bright``  — Paul Tol's "bright" qualitative scheme, 7 colours
- ``tol-muted``   — Paul Tol's "muted" qualitative scheme, 9 colours
- ``brewer-dark2``/``brewer-set2`` — ColorBrewer qualitative, CVD-safe

Continuous palettes are resolved through **matplotlib** colormaps rather than
vendored, since sampling a 256-entry map by hand would be error-prone;
``cividis`` (the default) is explicitly optimised for CVD viewers.

If ``colorcet`` is installed, its CBL/CBD ("colourblind linear/divergent") maps
become available by name too — but nothing here requires it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

#: Colour used for HDBSCAN noise / unlabelled points (neutral grey, both themes).
NOISE_COLOR_LIGHT = "#BFBFBF"
NOISE_COLOR_DARK = "#4D4D4D"


@dataclass(frozen=True)
class Palette:
    """A named colour set plus the metadata the UI needs to describe it."""

    name: str
    colors: tuple[str, ...]
    kind: str          # "categorical" | "continuous"
    colorblind_safe: bool
    description: str = ""

    def __len__(self) -> int:
        return len(self.colors)


CATEGORICAL: dict[str, Palette] = {
    p.name: p
    for p in (
        Palette(
            "okabe-ito",
            (
                "#E69F00", "#56B4E9", "#009E73", "#F0E442",
                "#0072B2", "#D55E00", "#CC79A7", "#000000",
            ),
            "categorical",
            True,
            "Okabe-Ito: the reference colourblind-safe qualitative set.",
        ),
        Palette(
            "tol-bright",
            (
                "#4477AA", "#EE6677", "#228833", "#CCBB44",
                "#66CCEE", "#AA3377", "#BBBBBB",
            ),
            "categorical",
            True,
            "Paul Tol 'bright': high contrast, CVD-safe.",
        ),
        Palette(
            "tol-muted",
            (
                "#CC6677", "#332288", "#DDCC77", "#117733", "#88CCEE",
                "#882255", "#44AA99", "#999933", "#AA4499",
            ),
            "categorical",
            True,
            "Paul Tol 'muted': 9 colours, gentler for dense maps.",
        ),
        Palette(
            "brewer-dark2",
            (
                "#1B9E77", "#D95F02", "#7570B3", "#E7298A",
                "#66A61E", "#E6AB02", "#A6761D", "#666666",
            ),
            "categorical",
            True,
            "ColorBrewer Dark2: saturated, good on light backgrounds.",
        ),
        Palette(
            "brewer-set2",
            (
                "#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3",
                "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3",
            ),
            "categorical",
            True,
            "ColorBrewer Set2: pastel, good on dark backgrounds.",
        ),
    )
}

#: Continuous colormap names resolved via matplotlib. cividis is CVD-optimised.
CONTINUOUS: dict[str, Palette] = {
    name: Palette(name, (), "continuous", cvd, desc)
    for name, cvd, desc in (
        ("cividis", True, "CVD-optimised perceptually uniform (default)."),
        ("viridis", True, "Perceptually uniform, widely legible."),
        ("magma", True, "Perceptually uniform, dark-friendly."),
        ("plasma", False, "Perceptually uniform, high chroma."),
    )
}

DEFAULT_CATEGORICAL = "okabe-ito"
DEFAULT_CONTINUOUS = "cividis"


class PaletteError(ValueError):
    """Raised for an unknown palette name or an unusable colour column."""


def available(kind: Optional[str] = None, colorblind_safe_only: bool = False) -> list[str]:
    """Palette names for the UI's picker, optionally filtered."""
    pools: Iterable[Palette] = []
    if kind in (None, "categorical"):
        pools = [*pools, *CATEGORICAL.values()]
    if kind in (None, "continuous"):
        pools = [*pools, *CONTINUOUS.values()]
    return [
        p.name for p in pools if not colorblind_safe_only or p.colorblind_safe
    ]


def get_palette(name: str) -> Palette:
    if name in CATEGORICAL:
        return CATEGORICAL[name]
    if name in CONTINUOUS:
        return CONTINUOUS[name]
    raise PaletteError(
        f"Unknown palette {name!r}. Available: {sorted(available())}"
    )


def categorical_colors(name: str, n: int) -> list[str]:
    """``n`` hex colours from a categorical palette, cycling if n exceeds it.

    Cycling keeps behaviour defined for very cluster-rich maps; the UI warns
    when it happens because repeated colours are ambiguous.
    """
    palette = get_palette(name)
    if palette.kind != "categorical":
        raise PaletteError(f"{name!r} is a continuous palette; expected categorical.")
    if n <= 0:
        return []
    base = list(palette.colors)
    return [base[i % len(base)] for i in range(n)]


def continuous_colors(name: str, values: Sequence[float]) -> list[str]:
    """Map numeric values onto a continuous colormap, returning hex strings.

    Constant input maps to the midpoint of the colormap rather than dividing
    by a zero range.
    """
    import matplotlib
    import matplotlib.colors as mcolors

    palette = get_palette(name)
    if palette.kind != "continuous":
        raise PaletteError(f"{name!r} is a categorical palette; expected continuous.")

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise PaletteError("Colour column has no finite values.")

    lo, hi = float(finite.min()), float(finite.max())
    norm = np.full(arr.shape, 0.5) if hi <= lo else (arr - lo) / (hi - lo)
    norm = np.clip(np.nan_to_num(norm, nan=0.5), 0.0, 1.0)

    # matplotlib >= 3.9 removed cm.get_cmap; matplotlib.colormaps is the modern API.
    try:
        cmap = matplotlib.colormaps[name]
    except (AttributeError, KeyError):  # pragma: no cover - older matplotlib
        import matplotlib.cm as cm

        cmap = cm.get_cmap(name)
    return [mcolors.to_hex(cmap(float(v))) for v in norm]


def label_color_map(
    labels: Sequence[str],
    palette: str = DEFAULT_CATEGORICAL,
    noise_label: str = "Unlabelled",
    darkmode: bool = False,
) -> dict[str, str]:
    """Deterministic {label: hex} mapping for cluster labels.

    Labels are sorted before assignment so the same clustering always yields
    the same colours — required for the golden-image test and for a map to look
    identical when a project is reopened. The noise label always takes a neutral
    grey rather than consuming a palette slot.
    """
    unique = sorted({str(l) for l in labels} - {noise_label})
    colors = categorical_colors(palette, len(unique))
    mapping = dict(zip(unique, colors))
    mapping[noise_label] = NOISE_COLOR_DARK if darkmode else NOISE_COLOR_LIGHT
    return mapping


def point_colors_from_column(
    values: Sequence,
    palette: Optional[str] = None,
    max_categories: int = 24,
) -> tuple[list[str], dict[str, str] | None]:
    """Per-point colours for "colour by metadata column".

    Numeric columns use a continuous palette; everything else is treated as
    categorical. Returns ``(colors, legend)`` where ``legend`` is the
    {category: hex} mapping for categorical columns and None for continuous.
    """
    import pandas as pd

    series = pd.Series(list(values))
    numeric = pd.to_numeric(series, errors="coerce")
    is_numeric = numeric.notna().sum() >= max(1, int(0.9 * len(series)))

    if is_numeric:
        name = palette or DEFAULT_CONTINUOUS
        return continuous_colors(name, numeric.fillna(numeric.median()).tolist()), None

    name = palette or DEFAULT_CATEGORICAL
    categories = sorted({str(v) for v in series.fillna("—")})
    if len(categories) > max_categories:
        raise PaletteError(
            f"Column has {len(categories)} distinct values (limit {max_categories}). "
            "Colour by a lower-cardinality column, or use it as the label column."
        )
    legend = dict(zip(categories, categorical_colors(name, len(categories))))
    return [legend[str(v)] for v in series.fillna("—")], legend
