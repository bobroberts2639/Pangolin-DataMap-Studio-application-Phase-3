import re

import pytest

from core.palettes import (
    CATEGORICAL,
    CONTINUOUS,
    DEFAULT_CATEGORICAL,
    NOISE_COLOR_DARK,
    NOISE_COLOR_LIGHT,
    PaletteError,
    available,
    categorical_colors,
    continuous_colors,
    get_palette,
    label_color_map,
    point_colors_from_column,
)

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def test_all_vendored_colors_are_valid_hex():
    for palette in CATEGORICAL.values():
        assert palette.colors, f"{palette.name} is empty"
        for c in palette.colors:
            assert HEX.match(c), f"{palette.name} has malformed colour {c!r}"


def test_vendored_palettes_have_no_duplicate_colors():
    for palette in CATEGORICAL.values():
        assert len(set(palette.colors)) == len(palette.colors), palette.name


def test_default_palette_is_colorblind_safe():
    assert get_palette(DEFAULT_CATEGORICAL).colorblind_safe


def test_available_filters():
    cvd_only = available(colorblind_safe_only=True)
    assert DEFAULT_CATEGORICAL in cvd_only
    assert "plasma" not in cvd_only          # the one non-CVD-safe entry
    assert set(available("categorical")) == set(CATEGORICAL)
    assert set(available("continuous")) == set(CONTINUOUS)


def test_categorical_cycles_when_exhausted():
    n = len(CATEGORICAL[DEFAULT_CATEGORICAL]) + 3
    colors = categorical_colors(DEFAULT_CATEGORICAL, n)
    assert len(colors) == n
    assert colors[0] == colors[len(CATEGORICAL[DEFAULT_CATEGORICAL])]  # wrapped


def test_categorical_zero_and_unknown():
    assert categorical_colors(DEFAULT_CATEGORICAL, 0) == []
    with pytest.raises(PaletteError):
        categorical_colors("no-such-palette", 3)
    with pytest.raises(PaletteError):
        categorical_colors("cividis", 3)  # continuous used as categorical


def test_continuous_maps_range():
    colors = continuous_colors("cividis", [0.0, 0.5, 1.0])
    assert len(colors) == 3
    assert all(HEX.match(c) for c in colors)
    assert colors[0] != colors[-1]


def test_continuous_constant_input_does_not_divide_by_zero():
    colors = continuous_colors("cividis", [5.0, 5.0, 5.0])
    assert len(set(colors)) == 1  # all midpoint


def test_continuous_empty_and_nonfinite():
    assert continuous_colors("cividis", []) == []
    with pytest.raises(PaletteError):
        continuous_colors("cividis", [float("nan"), float("inf")])


def test_label_color_map_is_deterministic_and_reserves_noise():
    labels = ["b", "a", "Unlabelled", "c", "a"]
    m1 = label_color_map(labels)
    m2 = label_color_map(list(reversed(labels)))
    assert m1 == m2, "label→colour assignment must not depend on input order"
    assert m1["Unlabelled"] == NOISE_COLOR_LIGHT
    # Noise must not consume a palette slot.
    assert NOISE_COLOR_LIGHT not in {m1["a"], m1["b"], m1["c"]}
    assert len({m1["a"], m1["b"], m1["c"]}) == 3


def test_label_color_map_darkmode_noise():
    m = label_color_map(["a", "Unlabelled"], darkmode=True)
    assert m["Unlabelled"] == NOISE_COLOR_DARK


def test_color_by_numeric_column():
    colors, legend = point_colors_from_column([1, 2, 3, 4, 5])
    assert legend is None                       # continuous → no discrete legend
    assert len(colors) == 5 and colors[0] != colors[-1]


def test_color_by_categorical_column():
    colors, legend = point_colors_from_column(["x", "y", "x", "z"])
    assert legend is not None and set(legend) == {"x", "y", "z"}
    assert colors[0] == colors[2] == legend["x"]


def test_color_by_column_rejects_high_cardinality():
    with pytest.raises(PaletteError):
        point_colors_from_column([f"id{i}" for i in range(50)], max_categories=24)
