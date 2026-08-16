"""Tests for the render-layer helpers that need no datamapplot install."""

import json

from core.render import RenderParams, supported_kwargs


def test_style_kwargs_omits_unset_fields():
    """Unset styling must not override datamapplot's own defaults."""
    assert RenderParams().style_kwargs() == {}


def test_style_kwargs_emits_only_what_is_set():
    kwargs = RenderParams(point_size=3.0, point_alpha=0.5).style_kwargs()
    assert kwargs == {"point_size": 3.0, "alpha": 0.5}


def test_style_kwargs_full():
    kwargs = RenderParams(
        point_size=2.0,
        point_alpha=0.4,
        label_font_size=14.0,
        label_outline=False,
        show_density=True,
    ).style_kwargs()
    assert kwargs == {
        "point_size": 2.0,
        "alpha": 0.4,
        "label_font_size": 14.0,
        "add_glow": True,
        "label_over_points": False,
    }


def test_supported_kwargs_filters_unknown():
    def target(a, b=1, c=2):
        return a

    accepted, dropped = supported_kwargs(target, {"b": 1, "zzz": 9})
    assert accepted == {"b": 1}
    assert dropped == ["zzz"]


def test_supported_kwargs_passes_everything_to_var_keyword():
    def target(a, **kwargs):
        return a

    accepted, dropped = supported_kwargs(target, {"anything": 1, "else_": 2})
    assert accepted == {"anything": 1, "else_": 2}
    assert dropped == []


def test_supported_kwargs_empty():
    def target(a):
        return a

    assert supported_kwargs(target, {}) == ({}, [])


def test_render_params_still_json_serializable():
    """RenderParams must stay .dmproj-writable after the Phase 3 additions."""
    d = RenderParams(palette="okabe-ito", point_size=3.0, show_density=True).to_dict()
    json.dumps(d)
    assert d["palette"] == "okabe-ito"


def test_phase3_defaults_are_backward_compatible():
    """New fields default to None so existing renders are unchanged."""
    p = RenderParams()
    for field in (
        "palette",
        "color_by_column",
        "point_size",
        "point_alpha",
        "label_font_size",
        "label_outline",
        "show_density",
    ):
        assert getattr(p, field) is None, field
