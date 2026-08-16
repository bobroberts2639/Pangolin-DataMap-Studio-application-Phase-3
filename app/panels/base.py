"""Small form-building base class shared by all parameter panels."""

from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QWidget,
)


class FormPanel(QWidget):
    """A QFormLayout of typed fields; emits ``changed`` on any edit.

    Subclasses build fields in __init__ via the _add_* helpers, then
    implement params() / set_params() against a core dataclass.
    """

    changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._form = QFormLayout(self)

    # ----------------------------------------------------------- helpers

    def _add_int(
        self, label: str, value: int, lo: int, hi: int, step: int = 1
    ) -> QSpinBox:
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setValue(value)
        w.valueChanged.connect(self.changed)
        self._form.addRow(label, w)
        return w

    def _add_float(
        self,
        label: str,
        value: float,
        lo: float,
        hi: float,
        step: float = 0.01,
        decimals: int = 3,
    ) -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(decimals)
        w.setValue(value)
        w.valueChanged.connect(self.changed)
        self._form.addRow(label, w)
        return w

    def _add_combo(self, label: str, value: str, options: Sequence[str]) -> QComboBox:
        w = QComboBox()
        w.addItems(list(options))
        if value in options:
            w.setCurrentText(value)
        w.currentTextChanged.connect(self.changed)
        self._form.addRow(label, w)
        return w

    def _add_check(self, label: str, value: bool) -> QCheckBox:
        w = QCheckBox()
        w.setChecked(value)
        w.toggled.connect(self.changed)
        self._form.addRow(label, w)
        return w

    def _add_text(self, label: str, value: str) -> QLineEdit:
        w = QLineEdit(value)
        w.editingFinished.connect(self.changed)
        self._form.addRow(label, w)
        return w
