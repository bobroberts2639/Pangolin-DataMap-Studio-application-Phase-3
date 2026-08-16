import json

import numpy as np
import pytest

from core.cache import StageCache, params_hash
from core.cluster import cluster_layout
from core.labeling import label_array
from core.project import Project
from core.render import RenderParams, render_interactive_html, render_static_png


@pytest.fixture(scope="module")
def labeled(layout_coords, synthetic):
    _, meta = synthetic
    clusters = cluster_layout(layout_coords)
    labels = label_array(meta["text"].tolist(), clusters.labels_per_level[-1])
    return layout_coords, labels


def test_static_png(labeled, tmp_path):
    coords, labels = labeled
    out = render_static_png(coords, labels, tmp_path / "map.png")
    assert out.exists() and out.stat().st_size > 10_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_interactive_html(labeled, synthetic, tmp_path):
    coords, labels = labeled
    _, meta = synthetic
    out = render_interactive_html(
        coords, labels, tmp_path / "map.html", hover_text=meta["text"].tolist()
    )
    assert out.exists() and out.stat().st_size > 10_000
    head = out.read_text(errors="ignore")[:2000].lower()
    assert "<html" in head


def test_project_roundtrip(tmp_path):
    p = Project(
        embeddings_path="a.npy",
        metadata_path="b.csv",
        text_column="text",
        label_level=0,
    )
    path = p.save(tmp_path / "test.dmproj")
    loaded = Project.load(path)
    assert loaded.to_dict() == p.to_dict()
    # Seed round-trips — reproducibility guarantee.
    assert loaded.layout.random_state == p.layout.random_state
    data = json.loads(path.read_text())
    assert data["format_version"] == 1


def test_project_rejects_unknown_version(tmp_path):
    path = tmp_path / "bad.dmproj"
    path.write_text(json.dumps({"format_version": 999}))
    with pytest.raises(ValueError):
        Project.load(path)


def test_cache_roundtrip_and_invalidation(tmp_path):
    cache = StageCache(tmp_path / ".dmcache")
    arr = np.arange(12, dtype=np.float32).reshape(4, 3)

    key = params_hash(arr, {"p": 1})
    assert cache.get("layout", key) is None
    cache.put("layout", key, coords=arr)
    hit = cache.get("layout", key)
    np.testing.assert_array_equal(hit["coords"], arr)

    # Changing params or input changes the key.
    assert params_hash(arr, {"p": 2}) != key
    assert params_hash(arr * 2, {"p": 1}) != key
    assert cache.clear() == 1


def test_render_params_serializable():
    d = RenderParams(darkmode=True, title="t").to_dict()
    json.dumps(d)  # must be JSON-safe for .dmproj
    assert d["darkmode"] is True
