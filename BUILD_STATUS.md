# Build Status

**Location:** `C:\Data\Pangolin\New folder (2)\datamap-studio` (permanent — migrated
out of session-scoped storage at the start of Phase 2)

---

## Phase 1 — core pipeline: code complete, runtime verification pending

- `core/io.py` — .npy/.npz embeddings + CSV/TSV/parquet metadata, validation
- `core/layout.py` — seeded UMAP (random_state mandatory, stored in project)
- `core/cluster.py` — sklearn HDBSCAN, multi-level (coarse→fine fractions)
- `core/labeling.py` — offline c-TF-IDF keyword labels (no model downloads)
- `core/render.py` — thin wrapper over `datamapplot.create_plot` /
  `create_interactive_plot` (rendering is not reimplemented)
- `core/cache.py` — per-stage SHA-256-keyed artifact cache
- `core/project.py` — versioned `.dmproj` JSON (all params + seeds)
- `core/pipeline.py` — orchestration with cache reuse
- Synthetic dataset generated: `examples/data/` (240 × 32 + metadata)

## Phase 2 — GUI shell: code complete, runtime verification pending

Binding: **PySide6 (LGPL)**, chosen over PyQt6 (GPL) per Bob's decision, to keep
the dependency tree permissively licensed.

- `app/main.py` — entry point (`python -m app.main`)
- `app/main_window.py` — dock layout, menu bar, `.dmproj` new/open/save/save-as,
  embeddings + metadata import, PNG/HTML export, unsaved-changes prompt on close
- `app/preview.py` — `QWebEngineView` interactive map with automatic static-PNG
  fallback when QtWebEngine is unavailable
- `app/panels/` — parameter tabs bound to the core dataclasses:
  `base.py` (typed form helpers), `layout_panel.py`, `cluster_panel.py`,
  `label_panel.py`, `style_panel.py`
- `app/workers.py` — `PipelineWorker` on a `QThread`; the UI thread never blocks,
  errors surface as a formatted traceback via signal
- `tests/test_app_smoke.py` — headless (offscreen) GUI tests; auto-skip without Qt
- `notebooks/phase2_control_panel.ipynb` — interactive GUI stand-in: ipywidgets
  mirror of the four parameter tabs driving the real `core/` pipeline, inline PNG
  and interactive-HTML preview, cluster summary table, and `.dmproj` save. Lets
  the app be used before Qt is installable; verified to set every `Project` field
  the desktop app sets

## Verification performed

| Check | Result |
|---|---|
| `py_compile` — all core/, app/, tests/, examples/, scripts/ | pass |
| `scripts/selfcheck.py` — io, cache, .dmproj round-trip, data determinism | 7/7 pass |
| `scripts/archcheck.py` — 44 static architecture checks | pass |
| archcheck mutation test (3 injected faults) | all 3 caught |
| Notebook: JSON/nbformat valid, 8 code cells compile, 16 dataclass kwargs checked | pass |
| Notebook: data load + `build_project()` + `.dmproj` round-trip executed | pass |
| Notebook ↔ app `Project`-field parity | pass |

`scripts/archcheck.py` enforces, by AST inspection and without needing Qt or
sklearn installed:

1. `core/` imports no GUI toolkit
2. `core/` and `app/` make no network calls (offline-app constraint)
3. panels construct core dataclasses using real field names only
4. `main_window` calls only panel methods that actually exist

It was mutation-tested — a bad dataclass field, a GUI import in `core/`, and a
call to a nonexistent panel method were each injected and each detected — so a
pass is meaningful rather than vacuous.

## Still blocked (environment, not code)

The build sandbox's proxy returned **403 for every package index** across both
sessions, so `scikit-learn`, `umap-learn`, `datamapplot`, `pyarrow`, `pytest`,
and `PySide6` could not be installed. Consequently **not yet executed**:

1. Full pipeline run producing PNG + interactive HTML
2. `pytest tests/` (layout, cluster, labeling, render, pipeline, GUI smoke)
3. Golden reference image generation
4. Launching the GUI

Everything above is code-complete and statically verified; these steps need only
a machine with a reachable package index.

## To finish verification on your machine

```bash
cd "C:\Data\Pangolin\New folder (2)\datamap-studio"
pip install -r requirements.txt

python examples/run_demo.py                      # writes examples/output/datamap.{png,html}
python tests/test_golden_image.py --regenerate   # creates tests/golden/reference.png
pytest tests/                                    # full suite incl. golden diff + GUI smoke
python -m app.main                               # launch DataMap Studio
```

## Phase 3 — customization depth: code complete and **largely verified**

Unlike Phases 1–2, most of Phase 3 runs on the preinstalled stack (numpy /
pandas / matplotlib), so it was actually executed here rather than only
statically checked.

- `core/palettes.py` — five colourblind-safe categorical palettes (Okabe-Ito,
  Tol bright/muted, ColorBrewer Dark2/Set2) **vendored as explicit hex lists**,
  plus continuous maps via matplotlib (`cividis` default, CVD-optimised).
  Deterministic label→colour assignment (sorted, so a reopened project renders
  identically); noise takes a neutral grey instead of a palette slot;
  colour-by-column handles numeric (continuous) and categorical columns with a
  cardinality guard.
- `core/templates.py` + `templates/{light,dark,presentation,print}.json` — theme
  presets restricted to appearance fields, so a theme can never alter the shape
  of a map (enforced by `ALLOWED_FIELDS` and a test).
- `core/render.py` — `RenderParams` gains palette, colour-by, point size/opacity,
  label size/placement, and density fields. **All default to `None`**, meaning
  "leave datamapplot's default alone", which is what keeps the golden image
  valid across this change.
- `core/pipeline.py` — computes label colours and per-point colours, passes them
  to both renderers, and returns them on `PipelineResult` for legend display.
- `app/panels/style_panel.py` — theme picker, palette picker, colour-by-column,
  point/label sliders; notebook kept at full parity.

### Design decision worth knowing about

The plan called for colorcet's CBL/CBD palettes. Two problems: colorcet could not
be installed to read the actual values, and fabricating 256-entry colormap data
would have been guesswork. Instead the categorical palettes are published schemes
whose hex values are well established, vendored explicitly — which also pins them
against library drift (a palette that silently changed between colorcet versions
would break the golden-image test). colorcet remains an optional enhancement.

### Unverifiable assumption, handled defensively

The exact **datamapplot keyword names** for styling (`point_size`, `alpha`,
`label_font_size`, `add_glow`, `label_over_points`, `label_color_map`,
`marker_color_array`) could not be confirmed against the real library offline.
Rather than risk a crash, `core.render.supported_kwargs()` inspects the actual
function signature at call time, passes only what it accepts, and emits a
`RuntimeWarning` naming any setting that was ignored. So a render always
succeeds; a name mismatch degrades to "that slider had no effect" plus a warning,
and is a one-line fix in `RenderParams.style_kwargs()`. **Confirm these names on
the first networked run.**

## Verification performed (Phase 3)

| Check | Result |
|---|---|
| `scripts/minipytest.py` — full suite | 45 passed, 0 failed, 28 skipped (missing deps) |
| `tests/test_palettes.py` (14 tests) | pass — executed, not just compiled |
| `tests/test_templates.py` (15 cases) | pass — executed |
| `tests/test_render_helpers.py` (8 tests) | pass — executed |
| `scripts/selfcheck.py` | 11/11 pass |
| `scripts/archcheck.py` | 47 checks pass |
| Phase 3 `.dmproj` round-trip, all four themes | identical, `figsize` stays a tuple |
| Notebook ↔ GUI `RenderParams` field parity | pass (gap found and closed) |

`scripts/minipytest.py` is a new fallback runner implementing the subset of
pytest the suite uses (`raises`, `parametrize`, `tmp_path`, `monkeypatch`,
`importorskip`), so tests can run on a machine with no package index. Real
`pytest tests/` remains preferred and takes precedence when installed.

## Fixed

`Project.npz_key` had no GUI control, so an ambiguous multi-array `.npz` could
not be resolved from the desktop app. `import_embeddings()` now inspects the
archive and prompts with a `QInputDialog` only when the key is genuinely
ambiguous.

## Phase 4 preview

Security hardening (hash-pinned requirements, pip-audit + OSV scanning, SBOM,
checksummed vendored assets, code-signed executable), the MkDocs user guide, and
the graph input path (node tables, edge lists, kNN `.npz`).
