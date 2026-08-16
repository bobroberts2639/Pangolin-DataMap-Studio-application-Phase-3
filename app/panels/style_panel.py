"""Render style panel: theme presets, palette, point/label styling, colour-by."""

from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import QComboBox, QPushButton

from core.palettes import DEFAULT_CATEGORICAL, available
from core.render import RenderParams
from core.templates import TemplateError, apply_template
from core.templates import available as available_themes

from .base import FormPanel

NO_COLUMN = "(none — colour by cluster)"
PALETTE_DEFAULT = "(datamapplot default)"


class StylePanel(FormPanel):
    def __init__(self, params: RenderParams = RenderParams(), parent=None):
        super().__init__(parent)

        # --- theme presets ---
        themes = available_themes()
        self._theme = QComboBox()
        self._theme.addItems(["(custom)"] + themes)
        self._form.addRow("Theme preset", self._theme)
        self._apply_theme_btn = QPushButton("Apply preset")
        self._apply_theme_btn.clicked.connect(self._apply_theme)
        self._form.addRow("", self._apply_theme_btn)

        # --- colour ---
        palettes = available("categorical")
        self._palette = self._add_combo(
            "Palette", params.palette or PALETTE_DEFAULT, [PALETTE_DEFAULT] + palettes
        )
        self._color_by = self._add_combo("Colour by column", NO_COLUMN, [NO_COLUMN])

        # --- theme / text ---
        self._dark = self._add_check("Dark mode", params.darkmode)
        self._title = self._add_text("Title", params.title or "")
        self._subtitle = self._add_text("Subtitle", params.sub_title or "")
        self._font = self._add_text("Font family", params.font_family)

        # --- points and labels ---
        self._point_size = self._add_float(
            "Point size", params.point_size if params.point_size is not None else 4.0,
            0.5, 40.0, 0.5, 1,
        )
        self._point_alpha = self._add_float(
            "Point opacity",
            params.point_alpha if params.point_alpha is not None else 0.85,
            0.05, 1.0, 0.05, 2,
        )
        self._label_size = self._add_float(
            "Label font size",
            params.label_font_size if params.label_font_size is not None else 12.0,
            4.0, 48.0, 1.0, 1,
        )
        self._label_outline = self._add_check(
            "Labels over points",
            params.label_outline if params.label_outline is not None else True,
        )
        self._density = self._add_check(
            "Density glow", params.show_density if params.show_density is not None else False
        )

        # --- output ---
        self._fig_w = self._add_float("Figure width (in)", params.figsize[0], 4, 40, 0.5, 1)
        self._fig_h = self._add_float("Figure height (in)", params.figsize[1], 4, 40, 0.5, 1)
        self._dpi = self._add_int("PNG DPI", params.dpi, 50, 600, 25)
        self._noise = self._add_text("Noise label", params.noise_label)

    # ------------------------------------------------------------ themes

    def _apply_theme(self) -> None:
        name = self._theme.currentText()
        if name == "(custom)":
            return
        try:
            themed = apply_template(self.params(), name)
        except TemplateError:
            return
        self.set_params(themed)
        self.changed.emit()

    def set_columns(self, columns: list[str]) -> None:
        """Populate the colour-by picker once metadata is loaded."""
        current = self._color_by.currentText()
        self._color_by.blockSignals(True)
        self._color_by.clear()
        self._color_by.addItems([NO_COLUMN] + columns)
        if current in columns:
            self._color_by.setCurrentText(current)
        self._color_by.blockSignals(False)

    # ------------------------------------------------------------ params

    def params(self) -> RenderParams:
        palette = self._palette.currentText()
        column = self._color_by.currentText()
        return RenderParams(
            darkmode=self._dark.isChecked(),
            title=self._title.text().strip() or None,
            sub_title=self._subtitle.text().strip() or None,
            font_family=self._font.text().strip() or RenderParams().font_family,
            figsize=(self._fig_w.value(), self._fig_h.value()),
            dpi=self._dpi.value(),
            noise_label=self._noise.text().strip() or "Unlabelled",
            palette=None if palette == PALETTE_DEFAULT else palette,
            color_by_column=None if column == NO_COLUMN else column,
            point_size=self._point_size.value(),
            point_alpha=self._point_alpha.value(),
            label_font_size=self._label_size.value(),
            label_outline=self._label_outline.isChecked(),
            show_density=self._density.isChecked(),
        )

    def set_params(self, p: RenderParams) -> None:
        self._dark.setChecked(p.darkmode)
        self._title.setText(p.title or "")
        self._subtitle.setText(p.sub_title or "")
        self._font.setText(p.font_family)
        self._fig_w.setValue(p.figsize[0])
        self._fig_h.setValue(p.figsize[1])
        self._dpi.setValue(p.dpi)
        self._noise.setText(p.noise_label)
        self._palette.setCurrentText(p.palette or PALETTE_DEFAULT)
        self._color_by.setCurrentText(p.color_by_column or NO_COLUMN)
        if p.point_size is not None:
            self._point_size.setValue(p.point_size)
        if p.point_alpha is not None:
            self._point_alpha.setValue(p.point_alpha)
        if p.label_font_size is not None:
            self._label_size.setValue(p.label_font_size)
        if p.label_outline is not None:
            self._label_outline.setChecked(p.label_outline)
        if p.show_density is not None:
            self._density.setChecked(p.show_density)
