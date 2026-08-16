"""Background execution of the core pipeline, keeping the UI thread responsive.

The worker owns no widgets; it communicates exclusively through signals.
core/ stays GUI-free — this module imports core, never the reverse.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QThread, Signal

from core.io import EmbeddingDataset
from core.pipeline import PipelineResult, run_pipeline
from core.project import Project


class PipelineWorker(QObject):
    """Runs run_pipeline() on a QThread. One-shot: create, start, discard."""

    progress = Signal(str)              # human-readable stage updates
    finished = Signal(object)           # PipelineResult
    failed = Signal(str)                # formatted traceback

    def __init__(
        self,
        project: Project,
        out_dir: Path,
        dataset: Optional[EmbeddingDataset] = None,
    ):
        super().__init__()
        self._project = project
        self._out_dir = Path(out_dir)
        self._dataset = dataset

    def run(self) -> None:
        try:
            self.progress.emit("Running pipeline (layout → cluster → label → render)…")
            result: PipelineResult = run_pipeline(
                self._project, self._out_dir, dataset=self._dataset
            )
            hits = ", ".join(result.cache_hits) or "none"
            self.progress.emit(f"Done. Cache hits: {hits}.")
            self.finished.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class WorkerHandle:
    """Pairs a PipelineWorker with its QThread and manages lifetime."""

    def __init__(self, worker: PipelineWorker):
        self.worker = worker
        self.thread = QThread()
        worker.moveToThread(self.thread)
        self.thread.started.connect(worker.run)
        # Ensure the thread exits whichever way the worker ends.
        worker.finished.connect(self._stop)
        worker.failed.connect(self._stop)

    def _stop(self, *_args) -> None:
        self.thread.quit()

    def start(self) -> None:
        self.thread.start()

    def is_running(self) -> bool:
        return self.thread.isRunning()
