"""DataMap Studio main window: dock layout, menus, project lifecycle.

Layout:
  left dock   — parameter tabs (Layout / Clusters / Labels / Style)
  central     — MapPreview (interactive HTML via QWebEngineView, PNG fallback)
  status bar  — pipeline progress + dataset summary
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)

from app.panels import ClusterPanel, LabelPanel, LayoutPanel, StylePanel
from app.preview import MapPreview
from app.workers import PipelineWorker, WorkerHandle
from core.io import NPZ_EMBEDDING_KEYS, EmbeddingDataset, load_dataset
from core.pipeline import PipelineResult
from core.project import Project

DMPROJ_FILTER = "DataMap Studio project (*.dmproj)"
EMBEDDINGS_FILTER = "Embeddings (*.npy *.npz)"
METADATA_FILTER = "Metadata (*.csv *.tsv *.parquet *.pq)"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DataMap Studio")
        self.resize(1280, 840)

        self._project = Project()
        self._project_path: Optional[Path] = None
        self._dataset: Optional[EmbeddingDataset] = None
        self._handle: Optional[WorkerHandle] = None
        self._work_dir = Path(tempfile.mkdtemp(prefix="dmstudio-"))
        self._dirty = False

        # Central preview
        self.preview = MapPreview()
        self.setCentralWidget(self.preview)

        # Parameter dock
        self.layout_panel = LayoutPanel(self._project.layout)
        self.cluster_panel = ClusterPanel(self._project.cluster)
        self.label_panel = LabelPanel(self._project.labeling)
        self.style_panel = StylePanel(self._project.render)

        tabs = QTabWidget()
        tabs.addTab(self.layout_panel, "Layout")
        tabs.addTab(self.cluster_panel, "Clusters")
        tabs.addTab(self.label_panel, "Labels")
        tabs.addTab(self.style_panel, "Style")

        dock = QDockWidget("Parameters", self)
        dock.setWidget(tabs)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        for panel in (
            self.layout_panel,
            self.cluster_panel,
            self.label_panel,
            self.style_panel,
        ):
            panel.changed.connect(self._mark_dirty)

        self._build_menus()
        self.statusBar().showMessage("Ready — import embeddings to begin.")

    # ------------------------------------------------------------- menus

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._add_action(file_menu, "&New Project", QKeySequence.StandardKey.New,
                         self.new_project)
        self._add_action(file_menu, "&Open Project…", QKeySequence.StandardKey.Open,
                         self.open_project)
        self._add_action(file_menu, "&Save Project", QKeySequence.StandardKey.Save,
                         self.save_project)
        self._add_action(file_menu, "Save Project &As…",
                         QKeySequence.StandardKey.SaveAs, self.save_project_as)
        file_menu.addSeparator()
        self._add_action(file_menu, "Import &Embeddings…", "Ctrl+I",
                         self.import_embeddings)
        self._add_action(file_menu, "Import &Metadata…", "Ctrl+M",
                         self.import_metadata)
        file_menu.addSeparator()
        self._add_action(file_menu, "Export PN&G…", None, self.export_png)
        self._add_action(file_menu, "Export &HTML…", None, self.export_html)
        file_menu.addSeparator()
        self._add_action(file_menu, "&Quit", QKeySequence.StandardKey.Quit, self.close)

        map_menu = self.menuBar().addMenu("&Map")
        self._render_action = self._add_action(map_menu, "&Render", "F5", self.render)

    def _add_action(self, menu, text, shortcut, slot) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # ------------------------------------------------------- project I/O

    def new_project(self) -> None:
        self._project = Project()
        self._project_path = None
        self._dataset = None
        self._apply_project_to_panels()
        self.preview.show_placeholder()
        self._set_status("New project.")

    def open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Project", "", DMPROJ_FILTER)
        if not path:
            return
        try:
            self._project = Project.load(path)
        except (OSError, ValueError, TypeError) as exc:
            self._error("Could not open project", str(exc))
            return
        self._project_path = Path(path)
        self._apply_project_to_panels()
        self._dataset = None
        if self._project.embeddings_path:
            self._load_dataset_from_project()
        self._set_status(f"Opened {Path(path).name}.")

    def save_project(self) -> None:
        if self._project_path is None:
            self.save_project_as()
            return
        self._collect_panels_into_project()
        try:
            self._project.save(self._project_path)
        except OSError as exc:
            self._error("Could not save project", str(exc))
            return
        self._dirty = False
        self._set_status(f"Saved {self._project_path.name}.")

    def save_project_as(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Project", "", DMPROJ_FILTER)
        if not path:
            return
        if not path.endswith(".dmproj"):
            path += ".dmproj"
        self._project_path = Path(path)
        self.save_project()

    # ------------------------------------------------------- data import

    def import_embeddings(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Embeddings", "", EMBEDDINGS_FILTER
        )
        if not path:
            return
        self._project.embeddings_path = path
        self._project.npz_key = self._resolve_npz_key(path)
        self._load_dataset_from_project()

    def _resolve_npz_key(self, path: str) -> Optional[str]:
        """Ask which array to use when a multi-array .npz is ambiguous.

        Returns None for .npy files, and for .npz archives the loader can
        resolve on its own (single array, or a recognised conventional key).
        """
        if not path.lower().endswith(".npz"):
            return None
        try:
            with np.load(path, allow_pickle=False) as npz:
                keys = list(npz.files)
        except (OSError, ValueError):
            return None  # let load_dataset surface the real error

        if len(keys) <= 1 or any(k in NPZ_EMBEDDING_KEYS for k in keys):
            return None  # unambiguous — loader picks correctly

        key, accepted = QInputDialog.getItem(
            self,
            "Select array",
            f"{Path(path).name} contains several arrays.\n"
            "Which one holds the embeddings?",
            keys,
            0,
            False,
        )
        return key if accepted else None

    def import_metadata(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Metadata", "", METADATA_FILTER
        )
        if not path:
            return
        self._project.metadata_path = path
        if self._project.embeddings_path:
            self._load_dataset_from_project()

    def _load_dataset_from_project(self) -> None:
        try:
            self._dataset = load_dataset(
                self._project.embeddings_path,
                self._project.metadata_path,
                self._project.npz_key,
            )
        except Exception as exc:  # DataFormatError, FileNotFoundError, parser errors
            self._dataset = None
            self._error("Could not load data", str(exc))
            return
        n, d = self._dataset.n_samples, self._dataset.n_dims
        msg = f"Loaded {n} × {d} embeddings"
        if self._dataset.metadata is not None:
            cols = [str(c) for c in self._dataset.metadata.columns]
            msg += f" with metadata columns: {', '.join(cols[:6])}"
            self.label_panel.set_text_columns_hint(cols)
            self.style_panel.set_columns(cols)
        self._set_status(msg + ".")

    # ---------------------------------------------------------- pipeline

    def render(self) -> None:
        if self._dataset is None:
            self._error("No data", "Import embeddings before rendering.")
            return
        if self._handle is not None and self._handle.is_running():
            self._set_status("A render is already running.")
            return

        self._collect_panels_into_project()
        worker = PipelineWorker(self._project, self._work_dir, self._dataset)
        worker.progress.connect(self._set_status)
        worker.finished.connect(self._on_render_done)
        worker.failed.connect(self._on_render_failed)
        self._handle = WorkerHandle(worker)
        self._render_action.setEnabled(False)
        self._handle.start()

    def _on_render_done(self, result: PipelineResult) -> None:
        self._render_action.setEnabled(True)
        self._last_result = result
        self.preview.show_result(result.html_path, result.png_path)

    def _on_render_failed(self, tb: str) -> None:
        self._render_action.setEnabled(True)
        self._error("Pipeline failed", tb.splitlines()[-1] if tb else "Unknown error",
                    details=tb)
        self._set_status("Render failed.")

    # ------------------------------------------------------------ export

    def export_png(self) -> None:
        self._export("datamap.png", "PNG image (*.png)")

    def export_html(self) -> None:
        self._export("datamap.html", "Interactive map (*.html)")

    def _export(self, artifact_name: str, file_filter: str) -> None:
        src = self._work_dir / artifact_name
        if not src.exists():
            self._error("Nothing to export", "Render the map first (F5).")
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Export", artifact_name, file_filter)
        if not dest:
            return
        try:
            Path(dest).write_bytes(src.read_bytes())
        except OSError as exc:
            self._error("Export failed", str(exc))
            return
        self._set_status(f"Exported {Path(dest).name}.")

    # ----------------------------------------------------------- helpers

    def _collect_panels_into_project(self) -> None:
        self._project.layout = self.layout_panel.params()
        self._project.cluster = self.cluster_panel.params()
        self._project.labeling = self.label_panel.params()
        self._project.render = self.style_panel.params()
        self._project.text_column = self.label_panel.text_column()
        self._project.label_level = self.label_panel.label_level()

    def _apply_project_to_panels(self) -> None:
        self.layout_panel.set_params(self._project.layout)
        self.cluster_panel.set_params(self._project.cluster)
        self.label_panel.set_params(
            self._project.labeling,
            self._project.text_column,
            self._project.label_level,
        )
        self.style_panel.set_params(self._project.render)
        self._dirty = False

    def _mark_dirty(self) -> None:
        self._dirty = True

    def _set_status(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def _error(self, title: str, text: str, details: str = "") -> None:
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self)
        if details:
            box.setDetailedText(details)
        box.exec()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._dirty:
            answer = QMessageBox.question(
                self,
                "Unsaved changes",
                "The project has unsaved parameter changes. Save before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Save:
                self.save_project()
            elif answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
        event.accept()
