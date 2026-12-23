"""Time window: a short piece of the time that is played slowly, forwards and backwards."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QWidget,
)

from pulssim.focus import visits
from pulssim.power import inner_port
from pulssim.widgets import set_tip

if TYPE_CHECKING:
    from pulssim.bench import BenchResult

__all__ = ["PICTURES", "TimeWindow", "return_time"]

PICTURES = 400
"""Pictures for the whole window at normal speed, about 16 seconds."""
STEPS = 2000
LEAD = 0.05
"""Share of the window before the chosen event."""


def return_time(r: BenchResult, boa: str, side: str, shot: int) -> float | None:
    """When the strongest light from outside begins to arrive at a port of a BOA [ns]."""
    port = inner_port(r, (boa, side))
    t, power = r.signal(port[0], shot, port[1])
    y = np.nan_to_num(power.sum(axis=0))
    if not y.any():
        return None
    top = int(np.argmax(y))
    dark = np.flatnonzero(y[:top] < 0.01 * y[top])
    return float(t[dark[-1] + 1]) if dark.size else float(t[0])


class TimeWindow(QWidget):
    """Choice of the window and its own slider."""

    moved = Signal(int, float)
    """Show this drive pulse and time [ns]."""
    play = Signal()
    toggled = Signal(bool)

    def __init__(self) -> None:
        """Create the row; the inputs are visible while the window is in use."""
        super().__init__()
        self.result: BenchResult | None = None
        self.shot = 0
        self.first = 0.0
        """Start of the period after the drive pulse [ns]."""
        self.begin = 0.0
        """Start of the window after the first drive pulse [ns]."""
        self.way = 1
        self._now = 0.0
        self._own = False
        self.on = QCheckBox("Time window")
        self.on.toggled.connect(self._switched)
        self.start = QComboBox()
        self.start.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.start.activated.connect(self.place)
        self.visit = QSpinBox()
        self.visit.setRange(1, 1)
        self.visit.setPrefix("time ")
        self.visit.valueChanged.connect(self.place)
        self.length = QDoubleSpinBox()
        self.length.setRange(0.5, 1e6)
        self.length.setDecimals(1)
        self.length.setValue(50.0)
        self.length.setSuffix(" ns")
        self.length.setKeyboardTracking(False)
        self.length.valueChanged.connect(self.place)
        self.back, self.forth = QPushButton("◀ Back"), QPushButton("Forth ▶")
        self.back.clicked.connect(lambda: self._run(-1))
        self.forth.clicked.connect(lambda: self._run(1))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, STEPS)
        self.slider.setMinimumWidth(160)
        self.slider.valueChanged.connect(self._dragged)
        self.info = QLabel("")
        for w, tip in (
            (self.on, "window_on"),
            (self.start, "window_start"),
            (self.visit, "window_visit"),
            (self.length, "window_length"),
            (self.back, "window_play"),
            (self.forth, "window_play"),
            (self.slider, "window_slider"),
        ):
            set_tip(w, tip)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.on)
        self.inputs = [
            QLabel("from:"),
            self.start,
            self.visit,
            QLabel("length:"),
            self.length,
            self.back,
            self.slider,
            self.forth,
            self.info,
        ]
        for w in self.inputs:
            row.addWidget(w, 1 if w is self.slider else 0)
            w.hide()

    @property
    def active(self) -> bool:
        """Whether the window is in use."""
        return self.on.isChecked() and self.result is not None

    def show_result(
        self, r: BenchResult | None, shot: int, first: float, names: dict[str, str]
    ) -> None:
        """Another simulation or drive pulse.

        Args:
            r: The simulation.
            shot: Drive pulse.
            first: Start of the shown period after the drive pulse [ns].
            names: Id and name of the parts that light can be watched at.
        """
        if self._own and r is self.result:
            return
        new = r is not self.result
        self.result, self.shot, self.first = r, shot, first
        if new and r is not None:
            chosen = self.start.currentData()
            self.start.clear()
            self.start.addItem("drive pulse", ("drive", ""))
            for p in r.net.boas:
                name = names.get(p.id, p.title)
                for side in "ab":
                    self.start.addItem(f"light back at {name}, port {side}", (side, p.id))
            self.start.addItem("this moment", ("now", ""))
            for part_id, name in names.items():
                self.start.addItem(f"light at {name}", ("part", part_id))
            i = next((i for i in range(self.start.count()) if self.start.itemData(i) == chosen), 0)
            self.start.setCurrentIndex(i)
        if self.active:
            self.place()

    def _event(self) -> float:
        """Time of the chosen event after the drive pulse [ns]."""
        r = self.result
        assert r is not None
        what, part_id = self.start.currentData()
        many, time = 1, 0.0
        if what == "now":
            time = self._now
        elif what == "part":
            known = part_id in r.net.bench.parts
            found = visits(r, part_id, self.shot, self.first) if known else []
            many = max(len(found), 1)
            if found:
                time = found[min(self.visit.value(), many) - 1].start_ns
        elif what != "drive":
            found_time = return_time(r, part_id, what, self.shot)
            if found_time is not None:
                time = self.first + (found_time - self.first) % r.period_ns
        self.visit.blockSignals(True)
        self.visit.setRange(1, many)
        self.visit.setSuffix(f" of {many}")
        self.visit.blockSignals(False)
        self.visit.setVisible(self.on.isChecked() and what == "part" and many > 1)
        return time

    def remember(self, t_ns: float) -> None:
        """Moment that is shown now, for "this moment"."""
        if not self._own:
            self._now = t_ns

    def place(self, *_: object) -> None:
        """Put the window at the chosen event and show its start."""
        r = self.result
        if r is None or not self.on.isChecked():
            return
        length = self.length.value()
        start = self._event() - LEAD * length
        shot = self.shot
        # the light after the last calculated drive pulse is not known: take the period before
        if start + length > self.first + r.period_ns and shot == r.shots - 1 and shot > 0:
            shot -= 1
        self.begin = max(shot * r.period_ns + start, self.first)
        self.go(0.0)

    def go(self, share: float) -> None:
        """Show a place of the window, 0 … 1."""
        self.slider.blockSignals(True)
        self.slider.setValue(round(share * STEPS))
        self.slider.blockSignals(False)
        self._share = min(max(share, 0.0), 1.0)
        self._show()

    def step(self, speed: float) -> bool:
        """Next picture; ``False`` at the end of the window."""
        share = self._share + self.way * speed / PICTURES
        self.go(min(max(share, 0.0), 1.0))
        return 0.0 < share < 1.0

    def _run(self, way: int) -> None:
        self.way = way
        self.play.emit()

    def rewind(self) -> None:
        """Before playing: start from the other end if the window is over."""
        if self.way > 0 and self._share >= 1.0:
            self.go(0.0)
        elif self.way < 0 and self._share <= 0.0:
            self.go(1.0)

    def _dragged(self, value: int) -> None:
        self._share = value / STEPS
        self._show()

    _share = 0.0

    def _show(self) -> None:
        r = self.result
        if r is None:
            return
        length = self.length.value()
        now = self.begin + self._share * length
        shot = min(max(math.floor((now - self.first) / r.period_ns), 0), r.shots - 1)
        self.info.setText(f"{self._share * length:.2f} of {length:.4g} ns")
        self._own = True
        try:
            self.moved.emit(shot, now - shot * r.period_ns)
        finally:
            self._own = False

    def _switched(self, on: bool) -> None:
        for w in self.inputs:
            w.setVisible(on)
        self.place()
        self.toggled.emit(on)
