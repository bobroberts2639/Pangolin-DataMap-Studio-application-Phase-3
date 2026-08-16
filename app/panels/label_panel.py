"""c-TF-IDF labeling parameters panel."""

from __future__ import annotations

from core.labeling import LabelParams

from .base import FormPanel


class LabelPanel(FormPanel):
    def __init__(self, params: LabelParams = LabelParams(), parent=None):
        super().__init__(parent)
        self._top_n = self._add_int("Keywords per cluster", params.top_n_words, 1, 10)
        self._ngram_max = self._add_int(
            "Max n-gram length", params.ngram_range[1], 1, 3
        )
        self._stopwords = self._add_check(
            "Filter English stop words", params.stop_words == "english"
        )
        self._text_column = self._add_text("Text column", "")
        self._label_level = self._add_int(
            "Cluster level to label (-1 = finest)", -1, -1, 7
        )

    def params(self) -> LabelParams:
        return LabelParams(
            top_n_words=self._top_n.value(),
            ngram_range=(1, self._ngram_max.value()),
            stop_words="english" if self._stopwords.isChecked() else None,
        )

    def text_column(self) -> str | None:
        return self._text_column.text().strip() or None

    def label_level(self) -> int:
        return self._label_level.value()

    def set_params(self, p: LabelParams, text_column: str | None, level: int) -> None:
        self._top_n.setValue(p.top_n_words)
        self._ngram_max.setValue(p.ngram_range[1])
        self._stopwords.setChecked(p.stop_words == "english")
        self._text_column.setText(text_column or "")
        self._label_level.setValue(level)

    def set_text_columns_hint(self, columns: list[str]) -> None:
        """Called after metadata loads, to help users pick a valid column."""
        self._text_column.setPlaceholderText(", ".join(columns[:8]))
