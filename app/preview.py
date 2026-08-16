"""Map preview widget.

Prefers QWebEngineView (interactive HTML with zoom/search). Falls back to a
static-PNG QLabel view if QtWebEngine is unavailable on this install.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QScrollArea, QStackedWidget, QWidget

try:  # QtWebEngine is a separate wheel component; degrade gracefully.
    from PySide6.QtWebEngineWidgets import QWebEngineView

    HAS_WEBENGINE = True
except ImportError:  # pragma: no cover
    QWebEngineView = None  # type: ignore[assignment]
    HAS_WEBENGINE = False

PLACEHOLDER = (
    "No map yet.\n\n"
    "Load embeddings (File → Import Embeddings…), then press Render (F5)."
)


class MapPreview(QStackedWidget):
    """Shows placeholder text, an interactive HTML map, or a static PNG."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._placeholder = QLabel(PLACEHOLDER)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setWordWrap(True)
        self.addWidget(self._placeholder)

        self._png_label = QLabel()
        self._png_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._png_scroll = QScrollArea()
        self._png_scroll.setWidget(self._png_label)
        self._png_scroll.setWidgetResizable(True)
        self.addWidget(self._png_scroll)

        self._web: Optional[QWebEngineView] = None
        if HAS_WEBENGINE:
            self._web = QWebEngineView()
            self.addWidget(self._web)

        self.setCurrentWidget(self._placeholder)

    # ------------------------------------------------------------------ API

    def show_placeholder(self, text: str = PLACEHOLDER) -> None:
        self._placeholder.setText(text)
        self.setCurrentWidget(self._placeholder)

    def show_html(self, html_path: Path) -> bool:
        """Load the interactive map; returns False if WebEngine is missing."""
        if self._web is None:
            return False
        self._web.load(QUrl.fromLocalFile(str(Path(html_path).resolve())))
        self.setCurrentWidget(self._web)
        return True

    def show_png(self, png_path: Path) -> None:
        self._png_label.setPixmap(QPixmap(str(png_path)))
        self.setCurrentWidget(self._png_scroll)

    def show_result(self, html_path: Optional[Path], png_path: Optional[Path]) -> None:
        """Best available view: interactive HTML, else PNG, else placeholder."""
        if html_path is not None and self.show_html(html_path):
            return
        if png_path is not None:
            self.show_png(png_path)
            return
        self.show_placeholder("Render produced no output files.")
