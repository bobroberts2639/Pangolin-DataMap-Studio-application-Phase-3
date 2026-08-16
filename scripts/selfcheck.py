"""Dependency-light self-check: exercises every core module that runs on
numpy+pandas alone (io, cache, project, synthetic data). Used when the full
test suite's dependencies (sklearn/umap/datamapplot/pytest) are unavailable.

Run:  python scripts/selfcheck.py
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from core.cache import StageCache, params_hash  # noqa: E402
from core.io import DataFormatError, load_dataset, load_embeddings  # noqa: E402
from core.project import Project  # noqa: E402
from examples.make_synthetic import make_synthetic  # noqa: E402

PASS, FAIL = [], []


def check(name):
    def deco(fn):
        try:
            fn()
            PASS.append(name)
        except Exception:
            FAIL.append((name, traceback.format_exc()))
        return fn

    return deco


with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    emb, meta = make_synthetic(n_per_cluster=20, seed=7)
    np.save(tmp / "e.npy", emb)
    np.savez(tmp / "e.npz", other=np.zeros(2), embeddings=emb)
    meta.to_csv(tmp / "m.csv", index=False)

    @check("io: npy load + dtype")
    def _():
        a = load_embeddings(tmp / "e.npy")
        assert a.shape == emb.shape and a.dtype == np.float32

    @check("io: npz key resolution")
    def _():
        assert load_embeddings(tmp / "e.npz").shape == emb.shape

    @check("io: dataset + row validation + texts()")
    def _():
        ds = load_dataset(tmp / "e.npy", tmp / "m.csv")
        assert len(ds.texts("text")) == ds.n_samples
        try:
            ds.texts("nope")
            raise AssertionError("expected DataFormatError")
        except DataFormatError:
            pass

    @check("io: rejects NaN")
    def _():
        bad = emb.copy()
        bad[0, 0] = np.nan
        np.save(tmp / "bad.npy", bad)
        try:
            load_embeddings(tmp / "bad.npy")
            raise AssertionError("expected DataFormatError")
        except DataFormatError:
            pass

    @check("cache: roundtrip + key sensitivity")
    def _():
        c = StageCache(tmp / ".dmcache")
        k = params_hash(emb, {"p": 1})
        assert c.get("layout", k) is None
        c.put("layout", k, coords=emb[:, :2])
        np.testing.assert_array_equal(c.get("layout", k)["coords"], emb[:, :2])
        assert params_hash(emb, {"p": 2}) != k
        assert c.clear() == 1

    @check("project: .dmproj roundtrip preserves seeds")
    def _():
        p = Project(embeddings_path="a.npy", text_column="text")
        q = Project.load(p.save(tmp / "t.dmproj"))
        assert q.to_dict() == p.to_dict()
        assert q.layout.random_state == 42

    @check("synthetic: deterministic for fixed seed")
    def _():
        e2, m2 = make_synthetic(n_per_cluster=20, seed=7)
        np.testing.assert_allclose(emb, e2)
        assert m2["id"].tolist() == meta["id"].tolist()

    @check("palettes: defaults colourblind-safe, mapping deterministic")
    def _():
        from core.palettes import (
            DEFAULT_CATEGORICAL, get_palette, label_color_map,
        )

        assert get_palette(DEFAULT_CATEGORICAL).colorblind_safe
        labels = ["b", "a", "Unlabelled", "c"]
        assert label_color_map(labels) == label_color_map(list(reversed(labels)))

    @check("palettes: colour-by-column handles numeric and categorical")
    def _():
        from core.palettes import point_colors_from_column

        num, legend = point_colors_from_column([1, 2, 3])
        assert legend is None and len(num) == 3
        cat, legend = point_colors_from_column(["x", "y", "x"])
        assert legend is not None and cat[0] == cat[2]

    @check("templates: all shipped themes load and apply")
    def _():
        from core.render import RenderParams
        from core.templates import apply_template, available

        names = available()
        assert {"light", "dark", "presentation", "print"} <= set(names), names
        for name in names:
            applied = apply_template(RenderParams(title="keep"), name)
            assert applied.title == "keep"  # themes touch appearance only

    @check("render: Phase 3 fields default to None (renders unchanged)")
    def _():
        from core.render import RenderParams

        p = RenderParams()
        assert p.style_kwargs() == {}
        assert p.palette is None and p.point_size is None


print(f"PASSED {len(PASS)}:")
for n in PASS:
    print(f"  ok  {n}")
if FAIL:
    print(f"FAILED {len(FAIL)}:")
    for n, tb in FAIL:
        print(f"  FAIL {n}\n{tb}")
    sys.exit(1)
print("All dependency-light checks passed.")
