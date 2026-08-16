"""DataMap Studio entry point.

Run:  python -m app.main   (from the project root)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a script from the project root as well as `-m app.main`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("DataMap Studio")
    app.setOrganizationName("DataMapStudio")

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
