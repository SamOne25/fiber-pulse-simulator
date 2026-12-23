"""Stored curves of the averaged OSA spectrum: show, hide, rename and delete them."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pulssim.widgets import pen, set_tip

if TYPE_CHECKING:
    from pathlib import Path

    from pulssim.model import Array

__all__ = ["Snapshot", "SnapshotList", "read_snapshots", "write_snapshots"]

log = logging.getLogger(__name__)

COLORS = ("#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#7b4fb3", "#8c564b", "#666666")


@dataclass
class Snapshot:
    """One stored curve."""

    name: str
    lam: list[float]
    """Wavelength [nm]."""
    dbm: list[float]
    color: str
    shown: bool = True


def read_snapshots(path: Path) -> list[Snapshot]:
    """Stored curves; broken ones are left out."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        log.warning("%s cannot be read: %s", path.name, exc)
        return []
    out = []
    for d in data if isinstance(data, list) else ():
        try:
            lam, dbm = [float(x) for x in d["lam"]], [float(x) for x in d["dbm"]]
            if len(lam) != len(dbm):
                raise ValueError("different lengths")
            out.append(Snapshot(str(d["name"]), lam, dbm, str(d["color"]), bool(d["shown"])))
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("A snapshot in %s is left out: %s", path.name, exc)
    return out


def write_snapshots(path: Path, shots: list[Snapshot]) -> None:
    """Store all curves.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps([asdict(x) for x in shots], ensure_ascii=False), encoding="utf-8")
    new.replace(path)


class SnapshotList(QWidget):
    """List of the stored curves with a tick for each; hidden while it is empty.

    Args:
        path: File in which they are kept; ``None`` = only until the program ends.
    """

    changed = Signal()

    def __init__(self, path: Path | None) -> None:
        """Read the stored curves."""
        super().__init__()
        self.path = path
        self.shots = read_snapshots(path) if path is not None else []
        self.list = QListWidget()
        self.list.setMaximumWidth(230)
        set_tip(self.list, "osa_snapshots")
        self.list.itemChanged.connect(self._edited)
        self.delete = QPushButton("Delete")
        self.delete.clicked.connect(self.remove_selected)
        self.hide_all = QPushButton("Hide all")
        self.hide_all.clicked.connect(lambda: self.show_all(False))
        row = QHBoxLayout()
        row.addWidget(self.hide_all)
        row.addWidget(self.delete)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel("Snapshots"))
        lay.addWidget(self.list, 1)
        lay.addLayout(row)
        self._fill()

    def add(self, name: str, lam: Array, dbm: Array) -> None:
        """Store a curve."""
        used = [x.color for x in self.shots]
        color = min(COLORS, key=used.count)
        names = {x.name for x in self.shots}
        full, n = name, 2
        while full in names:
            full, n = f"{name} ({n})", n + 1
        x, y = np.round(lam, 4).tolist(), np.round(dbm, 2).tolist()
        self.shots.append(Snapshot(full, x, y, color))
        self._fill()
        self._store()

    def remove_selected(self) -> None:
        """Delete the selected curve."""
        i = self.list.currentRow()
        if 0 <= i < len(self.shots):
            del self.shots[i]
            self._fill()
            self._store()

    def show_all(self, on: bool) -> None:
        """Show or hide every curve."""
        for x in self.shots:
            x.shown = on
        self._fill()
        self._store()

    def draw(self, plot: Any) -> None:
        """Draw the ticked curves."""
        for x in self.shots:
            if x.shown:
                plot.plot(x.lam, x.dbm, pen=pen(x.color, 1.3), name=x.name)

    def _fill(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for x in self.shots:
            item = QListWidgetItem(x.name)
            item.setForeground(QColor(x.color))
            item.setFlags(
                item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable
            )
            item.setCheckState(Qt.CheckState.Checked if x.shown else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.setCurrentRow(len(self.shots) - 1)
        self.list.blockSignals(False)
        self.setVisible(bool(self.shots))

    def _edited(self, item: QListWidgetItem) -> None:
        shot = self.shots[self.list.row(item)]
        shot.name = item.text().strip() or shot.name
        shot.shown = item.checkState() == Qt.CheckState.Checked
        self._store()

    def _store(self) -> None:
        if self.path is not None:
            try:
                write_snapshots(self.path, self.shots)
            except OSError as exc:
                log.warning("%s cannot be written: %s", self.path.name, exc)
        self.changed.emit()
