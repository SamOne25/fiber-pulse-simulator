"""Page "Pulse power": peak, duration, energy and mean power of the pulse at every connection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pulssim.power import inner_port, pulse_numbers
from pulssim.widgets import dbm_text, energy_text, power_text, set_tip

if TYPE_CHECKING:
    from pulssim.bench import Bench, BenchResult

__all__ = ["PowerPage"]


class PowerPage(QWidget):
    """Table with one row per connection and direction."""

    def __init__(self) -> None:
        """Create the empty table."""
        super().__init__()
        self._shown: object = None
        self.parts: list[tuple[str, str]] = []
        """Parts of every row: from, to."""
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["From", "To", "Peak power", "Duration (FWHM)", "Energy per pulse", "Mean power"]
            + ["Strongest wavelength"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        set_tip(self.table, "power_table")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(
            QLabel(
                "Whole pulse with all wavelengths and the ASE, simulated for the chosen drive pulse"
            )
        )
        lay.addWidget(self.table, 1)

    def draw(self, r: BenchResult, bench: Bench, shot: int, names: dict[str, str]) -> None:
        """Fill the table, from the left to the right on the bench."""
        key = (id(r), shot, tuple(names.items()))
        if key == self._shown:
            return
        self._shown = key
        known = r.net.bench.parts
        ways = [(a, b) for x, y in bench.wires for a, b in ((x, y), (y, x))]
        ways = [w for w in ways if w[0][0] in known and w[1][0] in known]
        ways.sort(key=lambda w: (bench.parts[w[0][0]].y > 200, bench.parts[w[0][0]].x))
        rows, self.parts = [], []
        for a, b in ways:
            p = pulse_numbers(r, inner_port(r, b), shot)
            if p is None:
                continue
            self.parts.append((a[0], b[0]))
            best = f"{r.lines[p.channel]:.6g} nm" if p.channel < len(r.lines) else "other light"
            rows.append(
                (
                    f"{names[a[0]]}, port {a[1]}",
                    f"{names[b[0]]}, port {b[1]}",
                    f"{power_text(p.peak_w)} ({dbm_text(p.peak_w)})",
                    f"{p.width_ns:.1f} ns",
                    energy_text(p.energy_j),
                    f"{power_text(p.mean_w)} ({dbm_text(p.mean_w)})",
                    f"{best}: {power_text(p.line_w)} peak",
                )
            )
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, cell in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(cell))

    def select(self, part_id: str) -> None:
        """Mark the first row of a part."""
        for i, pair in enumerate(self.parts):
            if part_id in pair:
                self.table.selectRow(i)
                return
