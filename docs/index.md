# DataMap Studio Documentation

Skeleton for the MkDocs site (full prose lands in the docs phase).

## User guide

- **Installing** — `pip install -r requirements.txt`; PySide6 supplies the GUI,
  and QtWebEngine (in PySide6-Addons) supplies the interactive preview. Without
  QtWebEngine the app still runs and falls back to a static PNG preview.
- **Loading data** — File → Import Embeddings… accepts `.npy` and `.npz`. For a
  multi-array `.npz`, the loader looks for `embeddings`, `embedding`, `X`,
  `vectors`, or `arr_0`, and otherwise asks you to name the key. Metadata
  (`.csv`, `.tsv`, `.parquet`) must have exactly one row per embedding.
- **Tuning a map** — four parameter tabs map one-to-one onto pipeline stages:

  | Tab | Stage | Key controls |
  |---|---|---|
  | Layout | `core.layout` | neighbors, min distance, metric, **random seed** |
  | Clusters | `core.cluster` | coarse/fine size fractions, selection method |
  | Labels | `core.labeling` | keywords per cluster, n-gram length, text column |
  | Style | `core.render` | dark mode, titles, font, figure size, DPI |

  Rendering is threaded, so the window stays responsive; stage results are
  cached by a hash of their inputs and parameters, so changing a Style setting
  will not recompute the UMAP layout.
- **Reproducibility** — the layout seed is mandatory and is written into the
  `.dmproj`, so reopening a project and re-rendering reproduces the map exactly.

## Data format reference

Documented today in `core/io.py` docstrings; graph inputs (node tables, edge
lists, kNN `.npz`) land with the graph input path in a later phase.

## API reference

`core.io`, `core.layout`, `core.cluster`, `core.labeling`, `core.render`,
`core.pipeline`, `core.project`, `core.cache` — docstrings in place, autodoc
wiring TODO.

## Architecture

`core/` is a headless library with no GUI imports; `app/` depends on `core/`
and never the reverse. Both are forbidden from making network calls at runtime.
`scripts/archcheck.py` enforces all three rules mechanically.

## Worked examples

`examples/run_demo.py` builds a map from a synthetic four-topic dataset —
the fastest way to confirm an install works end to end.
