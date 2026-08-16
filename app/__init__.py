"""DataMap Studio GUI (PySide6 + QWebEngineView).

Structure:
  main.py        entry point (`python -m app.main`)
  main_window.py dock layout, menus, .dmproj open/save, import/export
  preview.py     QWebEngineView interactive map (PNG fallback)
  panels/        parameter tabs bound to core dataclasses
  workers.py     pipeline runs on a QThread, never the UI thread

Rule: this package imports core/; core/ never imports this package.
Binding: PySide6 (LGPL) — chosen over PyQt6 (GPL) for license compatibility.
"""
