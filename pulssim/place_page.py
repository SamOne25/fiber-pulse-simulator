"""Page "Along the fiber": what an OSA and a photodiode would see at any place of a fiber."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pulssim.bench import BenchResult
from pulssim.model import C0, Array, pulse_width
from pulssim.widgets import make_plot, pen, set_tip

__all__ = ["PlacePage"]

STEPS = 1000


def _dbm(power_w: Array) -> Array:
    return np.asarray(10 * np.log10(np.maximum(power_w * 1e3, 1e-15)))


class PlacePage(QWidget):
    """Spectrum, pulses and pulse distances at a place inside a fiber."""

    def __init__(self) -> None:
        """Create the empty page."""
        super().__init__()
        self.result: BenchResult | None = None
        self.shot = 0
        self.names: list[str] = []
        self.colors: list[str] = []
        self.fiber = QComboBox()
        self.way = QComboBox()
        self.way.addItem("from port a to b", "a")
        self.way.addItem("from port b to a", "b")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, STEPS)
        self.slider.setValue(STEPS // 2)
        self.place = QLabel("")
        self.place.setStyleSheet("font-weight: bold;")
        self.place.setMinimumWidth(170)
        set_tip(self.fiber, "place_fiber")
        set_tip(self.way, "place_way")
        set_tip(self.slider, "place_slider")
        self.fiber.currentIndexChanged.connect(self.draw)
        self.way.currentIndexChanged.connect(self.draw)
        self.slider.valueChanged.connect(self.draw)
        row = QHBoxLayout()
        row.addWidget(QLabel("Fiber:"))
        row.addWidget(self.fiber)
        row.addWidget(QLabel("Light:"))
        row.addWidget(self.way)
        row.addWidget(QLabel("Place:"))
        row.addWidget(self.slider, 1)
        row.addWidget(self.place)
        self.osa = make_plot("Wavelength [nm]", "Level [dBm]", "OSA at this place")
        self.pulses = make_plot("Time after the drive pulse [ns]", "Power [mW]", "Photodiode here")
        self.pulses.addLegend(offset=(-5, 5))
        for axis in ("left", "bottom"):
            self.pulses.getAxis(axis).enableAutoSIPrefix(False)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Wavelength", "Mean power", "Centre", "To the last one", "In the fiber", "FWHM"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        set_tip(self.table, "place_table")
        both = QSplitter(Qt.Orientation.Horizontal)
        for w in (self.osa, self.pulses, self.table):
            both.addWidget(w)
        both.setSizes([420, 420, 420])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addWidget(both, 1)

    def show_result(
        self, r: BenchResult | None, shot: int, names: list[str], colors: list[str]
    ) -> None:
        """Show a drive pulse of a simulation."""
        if r is not self.result:
            shown = self.fiber.currentData()
            self.fiber.blockSignals(True)
            self.fiber.clear()
            fibers = [
                p
                for p in (r.net.bench.parts.values() if r is not None else ())
                if p.kind in ("spool", "fiber", "pc") and p.length_m > 0
            ]
            for p in sorted(fibers, key=lambda p: -p.length_m):
                km = p.length_m / 1000
                size = f"{km:.4g} km" if km >= 1 else f"{p.length_m:.4g} m"
                self.fiber.addItem(f"{p.title} ({size})", p.id)
            self.fiber.setCurrentIndex(max(self.fiber.findData(shown), 0))
            self.fiber.blockSignals(False)
        self.result, self.shot, self.names, self.colors = r, shot, names, colors
        self.draw()

    def draw(self, *_: object) -> None:
        """Draw everything for the chosen place."""
        r, part_id = self.result, self.fiber.currentData()
        self.osa.clear()
        self.pulses.clear()
        self.table.setRowCount(0)
        if r is None or part_id is None or not self.isVisible():
            return
        length = r.net.bench.parts[part_id].length_m
        place = length * self.slider.value() / STEPS
        side = str(self.way.currentData())
        km = length >= 1000
        text = (
            f"{place / 1e3:.3f} of {length / 1e3:.3f} km"
            if km
            else f"{place:.2f} of {length:.2f} m"
        )
        self.place.setText(f"{text} from a")
        t, power, energy = r.at_place(
            part_id, side, self.shot, place if side == "a" else length - place
        )
        if not t.size:
            self.place.setText("No light in this direction")
            return
        lam = np.arange(float(r.lines.min()) - 10, float(r.lines.max()) + 40, 0.02)
        level = _dbm(r.spectrum_of(energy, 0.1, np.unique(np.concatenate([lam, r.lines]))))
        self.osa.plot(
            np.unique(np.concatenate([lam, r.lines])), level, pen=pen(self.colors[0], 1.4)
        )
        self.osa.setYRange(float(level.max()) - 50, float(level.max()) + 3)
        total = power.sum(axis=0)
        self.pulses.plot(t, total * 1e3, pen=pen("#666666", 2.2), name="together")
        self.table.setRowCount(len(r.lines))
        before: float | None = None
        ns_per_m = r.net.bench.parts[part_id].n_g / C0 * 1e9
        centres: list[float] = []
        mean = r.merge(energy[:, None])[:, 0] / (r.period_ns * 1e-9)
        for k, name in enumerate(self.names):
            y = power[k]
            if y.max() > 0.003 * total.max():
                self.pulses.plot(t, y * 1e3, pen=pen(self.colors[k], 1.3), name=name)
            if k >= len(r.lines):
                continue
            seen = bool(y.sum() > 0)
            centre = float((t * y).sum() / y.sum()) if seen else float("nan")
            cells: list[Any] = [
                name,
                f"{_dbm(mean[k]):.1f} dBm",
                f"{centre:.2f} ns" if seen else "-",
                f"{centre - before:+.2f} ns" if seen and before is not None else "-",
                f"{(centre - before) / ns_per_m:+.3f} m" if seen and before is not None else "-",
                f"{pulse_width(t, y):.2f} ns" if seen else "-",
            ]
            if seen:
                before = centre
                centres.append(centre)
            for j, cell in enumerate(cells):
                self.table.setItem(k, j, QTableWidgetItem(cell))
            if seen:
                line = pg.InfiniteLine(
                    centre,
                    angle=90,
                    pen=pen(self.colors[k], 1.0, dashed=True),
                    label=f"{r.lines[k]:.6g}",
                    labelOpts={"position": 0.95 - 0.07 * (k % 3), "color": self.colors[k]},
                )
                self.pulses.addItem(line)
        spread = max(centres, default=0.0) - min(centres, default=0.0)
        self.pulses.setTitle(
            f"Photodiode here; first to last centre {spread:.2f} ns = {spread / ns_per_m:.3f} m"
        )

    def select(self, part_id: str) -> None:
        """Show this fiber."""
        i = self.fiber.findData(part_id)
        if i >= 0:
            self.fiber.setCurrentIndex(i)

    def showEvent(self, event: Any) -> None:  # Qt API
        """Draw when the page is opened."""
        super().showEvent(event)
        self.draw()
