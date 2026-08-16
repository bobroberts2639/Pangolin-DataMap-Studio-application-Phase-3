import json

import pytest

from core.palettes import CATEGORICAL
from core.render import RenderParams
from core.templates import (
    ALLOWED_FIELDS,
    TemplateError,
    apply_template,
    available,
    load_template,
)

SHIPPED = {"light", "dark", "presentation", "print"}


def test_all_shipped_templates_present():
    assert SHIPPED <= set(available())


@pytest.mark.parametrize("name", sorted(SHIPPED))
def test_shipped_template_loads_and_applies(name):
    params = load_template(name)
    assert set(params) <= ALLOWED_FIELDS
    applied = apply_template(RenderParams(), name)
    assert isinstance(applied, RenderParams)
    for key, value in params.items():
        assert getattr(applied, key) == value


@pytest.mark.parametrize("name", sorted(SHIPPED))
def test_shipped_templates_reference_real_palettes(name):
    params = load_template(name)
    if "palette" in params:
        assert params["palette"] in CATEGORICAL, params["palette"]


def test_template_cannot_change_map_structure():
    """A theme may only touch appearance — never layout/cluster/label params."""
    forbidden = {"random_state", "n_neighbors", "min_cluster_size_floor", "top_n_words"}
    assert not (ALLOWED_FIELDS & forbidden)


def test_apply_leaves_unrelated_fields_untouched():
    base = RenderParams(title="Keep me", sub_title="And me")
    applied = apply_template(base, "dark")
    assert applied.title == "Keep me" and applied.sub_title == "And me"
    assert applied.darkmode is True


def test_unknown_template_name():
    with pytest.raises(TemplateError):
        load_template("no-such-theme")


def test_rejects_disallowed_field(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"params": {"random_state": 1}}))
    with pytest.raises(TemplateError):
        load_template(bad)


def test_rejects_malformed_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(TemplateError):
        load_template(bad)


def test_figsize_becomes_tuple():
    params = load_template("presentation")
    assert isinstance(params["figsize"], tuple)
