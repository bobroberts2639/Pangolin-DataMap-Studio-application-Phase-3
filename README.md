# DataMap Studio

A standalone desktop application for creating heavily customizable datamaps:
2D embedding maps of datasets with hierarchically labeled clusters, rendered
as static PNGs and zoomable/searchable interactive HTML via the
[datamapplot](https://github.com/TutteInstitute/datamapplot) library (MIT).

## Status: Phases 1–2 code complete (see BUILD_STATUS.md)

- `core/` — GUI-free pipeline library (embeddings input path implemented)
- `app/` — PySide6 GUI shell: dockable parameter panels, QWebEngineView map
  preview, threaded pipeline runs, `.dmproj` project lifecycle
- `templates/` — theme presets: `light`, `dark`, `presentation`, `print`
- `docs/` — MkDocs user guide (skeleton)
- `examples/` — synthetic dataset generator + demo run
- `tests/` — unit tests, golden-image regression test, headless GUI smoke tests
- `scripts/` — `selfcheck.py` (dependency-light) and `archcheck.py` (static
  architecture constraints; runs without Qt or sklearn installed)
- `notebooks/` — `phase2_control_panel.ipynb`, an interactive stand-in for the
  desktop GUI (same parameters, same `.dmproj`) for use without Qt installed
- `packaging/` — release/build scripts (later phase)

## Pipeline

```
.npy/.npz embeddings + CSV/parquet metadata
  → layout.py   seeded UMAP → 2D coordinates
  → cluster.py  sklearn HDBSCAN, multi-level
  → labeling.py offline c-TF-IDF keyword labels per cluster
  → render.py   datamapplot static PNG + interactive HTML
```

Every stage result is cached in `.dmcache/` keyed by a SHA-256 hash of
inputs + parameters (see `core/cache.py`), so parameter tweaks only recompute
downstream stages. All seeds and settings serialize to a `.dmproj` project
JSON (see `core/project.py`).

## Quick start

```bash
pip install -r requirements.txt
python -m app.main                   # launch the GUI
python examples/run_demo.py          # headless: builds examples/output/*.png/.html
pytest tests/                        # unit + golden-image + GUI smoke tests

python scripts/selfcheck.py          # no third-party deps needed
python scripts/archcheck.py          # enforces core/-stays-headless + offline rules
python scripts/minipytest.py         # runs the suite when pytest isn't installed
```

## Colour

Defaults are colourblind-safe. Cluster colours come from a vendored categorical
palette (Okabe-Ito by default; Tol bright/muted and ColorBrewer Dark2/Set2 also
available), assigned deterministically so a reopened project renders identically.
Noise points always take a neutral grey rather than consuming a palette slot.

"Colour by column" recolours points from a metadata column instead of by cluster:
numeric columns use a continuous map (`cividis`, CVD-optimised), categorical ones
use the categorical palette, with a cardinality limit to keep a legend readable.

Theme presets in `templates/` set appearance only — a theme can change how a map
looks but never its shape, since layout, cluster, and label parameters are off
limits to them by design.

## Using the app

1. **File → Import Embeddings…** (`.npy` / `.npz`), optionally
   **Import Metadata…** (`.csv` / `.parquet`).
2. In the **Labels** tab, set *Text column* to the metadata column holding the
   text to derive cluster keywords from.
3. Tune the **Layout**, **Clusters**, **Labels**, and **Style** tabs, then press
   **F5** to render. Unchanged upstream stages are served from cache.
4. **File → Export PNG…/HTML…**, and **Save Project** to persist every
   parameter and seed to a `.dmproj`.

## Constraints honored

- `core/` imports no GUI toolkit.
- Dependencies pinned in `requirements.txt`; all MIT/BSD/Apache licensed.
- No network calls at runtime (fonts fall back to locally installed families).
