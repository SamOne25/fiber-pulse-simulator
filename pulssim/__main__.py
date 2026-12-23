"""Start with ``pulssim`` or ``python -m pulssim``."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> int:
    """Open the window."""
    try:
        from PySide6.QtCore import QStandardPaths
        from PySide6.QtWidgets import QApplication

        from pulssim.widgets import GuiGarbageCollector
        from pulssim.window import MainWindow
    except ImportError as exc:
        print(f"A package is missing or cannot be loaded: {exc}")
        print("Install the packages with:  python -m pip install -e .")
        return 1
    app = QApplication(sys.argv)
    app.setApplicationName("Fiber Pulse Simulator")
    place = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppConfigLocation)
    folder = Path(place)
    old = folder.with_name("Puls-Simulation")  # name of the first versions
    if old.is_dir() and not folder.exists():
        shutil.copytree(old, folder)
    collector = GuiGarbageCollector(app)
    window = MainWindow(folder / "simulation.json", lab="--lab" in sys.argv[1:])
    window.resize(1500, 900)
    window.show()
    code = app.exec()
    del collector
    return code


if __name__ == "__main__":
    sys.exit(main())
