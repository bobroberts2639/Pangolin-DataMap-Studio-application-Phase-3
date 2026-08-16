"""Render style presets ("themes") loaded from templates/*.json.

A preset is a partial set of RenderParams fields. Applying one overrides only
the keys it declares, leaving everything else — and never touching layout,
cluster, or labelling parameters, so switching themes cannot change the shape
of a map, only its appearance.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Optional, Union

from .render import RenderParams

PathLike = Union[str, Path]

#: Shipped presets live here; user presets can live anywhere and be passed by path.
TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"

#: Only appearance-related fields may be set by a theme.
ALLOWED_FIELDS = {
    "darkmode",
    "font_family",
    "figsize",
    "dpi",
    "palette",
    "point_size",
    "point_alpha",
    "label_font_size",
    "label_outline",
    "show_density",
    "noise_label",
}


class TemplateError(ValueError):
    """Raised for a malformed or unknown preset."""


def available(templates_dir: Optional[PathLike] = None) -> list[str]:
    """Names of shipped presets (filename stems), sorted."""
    d = Path(templates_dir or TEMPLATES_DIR)
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.json"))


def load_template(name_or_path: PathLike, templates_dir: Optional[PathLike] = None) -> dict:
    """Load a preset by shipped name or by explicit path; returns its field dict."""
    candidate = Path(name_or_path)
    if not candidate.suffix:
        candidate = Path(templates_dir or TEMPLATES_DIR) / f"{name_or_path}.json"
    if not candidate.exists():
        raise TemplateError(
            f"No such theme: {name_or_path!r}. Available: {available(templates_dir)}"
        )

    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TemplateError(f"{candidate.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise TemplateError(f"{candidate.name} must contain a JSON object.")

    params = data.get("params", data)
    unknown = set(params) - ALLOWED_FIELDS
    if unknown:
        raise TemplateError(
            f"{candidate.name} sets fields a theme may not control: {sorted(unknown)}. "
            f"Allowed: {sorted(ALLOWED_FIELDS)}"
        )
    if "figsize" in params:
        params["figsize"] = tuple(params["figsize"])
    return params


def apply_template(
    params: RenderParams,
    name_or_path: PathLike,
    templates_dir: Optional[PathLike] = None,
) -> RenderParams:
    """Return a copy of ``params`` with the preset's fields overridden."""
    return replace(params, **load_template(name_or_path, templates_dir))
