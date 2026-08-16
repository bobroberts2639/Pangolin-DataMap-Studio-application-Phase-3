"""GUI smoke tests. Skipped automatically when PySide6 isn't installed.

Runs headless (offscreen platform): builds the main window, checks
panel <-> Project round-trips, and exercises the preview widget stack.
"""

from __future__ import annotations

import os

import pytest

PySide6 = pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from core.project import Project  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def window(qapp):
    from app.main_window import MainWindow

    w = MainWindow()
    yield w
    w._dirty = False  # suppress the save prompt in closeEvent
    w.close()


def test_window_builds(window):
    assert window.windowTitle() == "DataMap Studio"
    assert window.preview is not None


def test_panels_roundtrip_project(window):
    p = Project(text_column="text", label_level=0)
    p.layout = type(p.layout)(n_neighbors=30, min_dist=0.25, random_state=7)
    p.render = type(p.render)(darkmode=True, title="T", dpi=200)

    window._project = p
    window._apply_project_to_panels()
    window._collect_panels_into_project()

    q = window._project
    assert q.layout.n_neighbors == 30
    assert q.layout.random_state == 7
    assert abs(q.layout.min_dist - 0.25) < 1e-9
    assert q.render.darkmode and q.render.title == "T" and q.render.dpi == 200
    assert q.text_column == "text" and q.label_level == 0


def test_panel_edits_mark_dirty(window):
    window._dirty = False
    window.layout_panel._seed.setValue(1234)
    assert window._dirty


def test_render_without_data_shows_error(window, monkeypatch):
    calls = []
    monkeypatch.setattr(window, "_error", lambda *a, **k: calls.append(a))
    window.render()
    assert calls, "render() with no dataset must surface an error"


def test_preview_placeholder_and_png(window, tmp_path):
    from PySide6.QtGui import QImage

    img = QImage(10, 10, QImage.Format.Format_RGB32)
    img.fill(0xFFFFFF)
    png = tmp_path / "x.png"
    img.save(str(png))

    window.preview.show_png(png)
    window.preview.show_placeholder("hi")
    window.preview.show_result(None, png)  # falls back to PNG view
