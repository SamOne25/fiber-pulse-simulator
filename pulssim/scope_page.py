"""Page "Oscilloscope": the drive pulse and all photodiodes on one time axis."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from pulssim.bench import COAX_NS_PER_M, level
from pulssim.widgets import SERIES_COLORS, make_plot, pen, set_tip

if TYPE_CHECKING:
    from pulssim.bench import BenchResult
    from pulssim.model import Array

__all__ = ["ScopePage"]

DIVISIONS = 10
STEPS_NS = tuple(m * 10.0**e for e in range(7) for m in (1, 2, 5) if m * 10**e <= 1e6)
"""Time per division."""
MAX_PERIODS = 40
"""More drive pulses are not drawn at once."""


class Pulse(NamedTuple):
    """The strongest pulse of a channel after the chosen drive pulse."""

    peak_ns: float
    start_ns: float
    """First time with half of the peak."""
    height: float
    """mA or mW."""


def _name_of(ns: float) -> str:
    for unit, size in (("ms", 1e6), ("µs", 1e3)):
        if ns >= size:
            return f"{ns / size:g} {unit}"
    return f"{ns:g} ns"


class ScopePage(QWidget):
    """Drive pulse and photodiodes one above the other or on top of each other."""

    channels_changed = Signal()

    def __init__(self, side: QWidget | None = None) -> None:
        """Create the empty page; ``side`` can be shown beside the signals."""
        super().__init__()
        self.hidden: set[str] = set()
        """Channels that are switched off."""
        self.switches: dict[str, QCheckBox] = {}
        self.result: BenchResult | None = None
        self.shot = 0
        self.titles: dict[str, str] = {}
        self._pieces: dict[tuple[str, int], tuple[Array, Array]] = {}
        self._pulses: dict[str, Pulse] = {}
        self._curves: list[tuple[Any, Array, Array]] = []
        self._fresh = True
        self.scale = QComboBox()
        for ns in STEPS_NS:
            self.scale.addItem(f"{_name_of(ns)} / div", ns)
        self.scale.setCurrentIndex(self.scale.findData(20.0))
        self.scale.activated.connect(self._scaled)
        self.left = QPushButton("◀")
        self.right = QPushButton("▶")
        for button, way in ((self.left, -1), (self.right, 1)):
            button.setFixedWidth(34)
            button.setAutoRepeat(True)
            button.clicked.connect(lambda _=False, w=way: self.shift(w))
            set_tip(button, "scope_shift")
        self.jump = QComboBox()
        self.jump.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.jump.activated.connect(self._jumped)
        self.layout_choice = QComboBox()
        for name, key in (
            ("On top of each other", "over"),
            ("Below each other", "below"),
            ("True power", "power"),
        ):
            self.layout_choice.addItem(name, key)
        self.layout_choice.currentIndexChanged.connect(self.draw)
        self.light = QComboBox()
        self.light.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.light.currentIndexChanged.connect(self._other_light)
        self.align = QCheckBox("Align the pulses")
        self.align.toggled.connect(self._aligned)
        self.cursors = QCheckBox("Cursors")
        self.cursors.toggled.connect(self._show_cursors)
        for widget, tip in (
            (self.scale, "scope_scale"),
            (self.jump, "scope_jump"),
            (self.layout_choice, "scope_layout"),
            (self.light, "scope_light"),
            (self.align, "scope_align"),
            (self.cursors, "scope_cursors"),
        ):
            set_tip(widget, tip)
        self.info = QLabel("")
        self.info.setStyleSheet("font-weight: bold;")
        row = QHBoxLayout()
        for item in (self.left, self.scale, self.right, QLabel("Go to:"), self.jump):
            row.addWidget(item)
        for item in (self.layout_choice, QLabel("Light:"), self.light, self.align, self.cursors):
            row.addWidget(item)
        row.addWidget(self.info, 1)
        self.plot = make_plot("", "")
        self.plot.setLabel("bottom", "Time on the oscilloscope after the drive pulse", units="s")
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.addLegend(
            offset=(-5, 5), labelTextColor="#222222", brush=pg.mkBrush(255, 255, 255, 210)
        )
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.sigXRangeChanged.connect(self._range_changed)
        self.now = pg.InfiniteLine(0, angle=90, pen=pen("#d55e00", 1.2))
        self.marks = [
            pg.InfiniteLine(0, angle=90, movable=True, pen=pen("#7b4fb3", 1.6, dashed=True))
            for _ in range(2)
        ]
        for mark in self.marks:
            mark.sigPositionChanged.connect(self._show_info)
        self._wait = QTimer(self)
        self._wait.setSingleShot(True)
        self._wait.setInterval(60)
        self._wait.timeout.connect(self.draw)
        self.channel_row = QHBoxLayout()
        self.channel_row.addWidget(QLabel("Channels:"))
        self.channel_row.addStretch(1)
        self.beside = QCheckBox("OSA beside it")
        set_tip(self.beside, "scope_beside")
        self.live = QCheckBox("Draw live")
        self.live.toggled.connect(self.draw)
        set_tip(self.live, "scope_live")
        self.channel_row.addWidget(self.live)
        self.channel_row.addWidget(self.beside)
        both = QSplitter(Qt.Orientation.Horizontal)
        both.addWidget(self.plot)
        self.side = side
        self.beside.setVisible(side is not None)
        if side is not None:
            both.addWidget(side)
            both.setSizes([600, 400])
            side.hide()
            self.beside.toggled.connect(side.setVisible)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addLayout(self.channel_row)
        lay.addWidget(both, 1)

    # ------------------------------------------------------------------ content
    def show_result(
        self,
        result: BenchResult | None,
        shot: int,
        titles: dict[str, str],
        names: list[str],
    ) -> None:
        """Show another simulation or drive pulse; the time window stays.

        Args:
            result: The simulated setup.
            shot: Drive pulse at time 0.
            titles: Id and name of every photodiode.
            names: Names of the wavelengths and the other light.
        """
        self.result, self.shot, self.titles = result, shot, titles
        self._pieces, self._pulses = {}, {}
        texts = ["all", *names]
        if [self.light.itemText(i) for i in range(self.light.count())] != texts:
            self.light.blockSignals(True)
            self.light.clear()
            for i, name in enumerate(texts):
                self.light.addItem(name, i - 1 if i else None)
            self.light.blockSignals(False)
        self._fill_switches()
        chosen = self.jump.currentData()
        self.jump.clear()
        self.jump.addItem("Drive pulse", "")
        for part_id, title in titles.items():
            self.jump.addItem(title, part_id)
        self.jump.setCurrentIndex(max(self.jump.findData(chosen), 0))
        if self.isVisible():
            self.draw()

    def showEvent(self, event: object) -> None:  # Qt API
        """Draw when the page is opened."""
        super().showEvent(event)  # type: ignore[arg-type]
        if self._fresh and self.result is not None:
            self._fresh = False
            self.set_window(-20.0, STEPS_NS[STEPS_NS.index(20.0)] * DIVISIONS)
        self.draw()

    def color(self, channel: str) -> str:
        """Colour of a channel, the same as the one of its cable."""
        if not channel:
            return "#8a8a8a"
        return SERIES_COLORS[self.channels().index(channel) % len(SERIES_COLORS)]

    def _fill_switches(self) -> None:
        """One check box for every channel."""
        names = {c: self.titles.get(c, "Drive pulse") for c in self.channels()}
        if {c: box.text() for c, box in self.switches.items()} == names:
            return
        for box in self.switches.values():
            self.channel_row.removeWidget(box)
            box.deleteLater()
        self.switches = {}
        for i, (channel, name) in enumerate(names.items(), 1):
            box = QCheckBox(name)
            box.setChecked(channel not in self.hidden)
            box.setStyleSheet(f"color: {self.color(channel)}; font-weight: bold;")
            box.toggled.connect(lambda on, c=channel: self.show_channel(c, on))
            set_tip(box, "scope_channel")
            self.channel_row.insertWidget(i, box)
            self.switches[channel] = box

    def show_channel(self, channel: str, on: bool) -> None:
        """Switch a channel on or off."""
        if on == (channel not in self.hidden):
            return
        if on:
            self.hidden.discard(channel)
        else:
            self.hidden.add(channel)
        if channel in self.switches:
            self.switches[channel].setChecked(on)
        self.draw()
        self.channels_changed.emit()

    def channels(self) -> list[str]:
        """The drive pulse ("") and the photodiodes."""
        return ["", *self.titles]

    def _piece(self, channel: str, shot: int) -> tuple[Array, Array]:
        """Times after drive pulse ``shot`` [ns] and height [mA or mW], NaN between the pieces."""
        key = (channel, shot)
        if key not in self._pieces:
            r = self.result
            assert r is not None
            if channel:
                t, power = r.signal(channel, shot)
                k = self.light.currentData()
                y = power.sum(axis=0) if k is None else power[k]
                self._pieces[key] = (t, y * 1e3)
            else:
                self._pieces[key] = self.drive(r)
        return self._pieces[key]

    @staticmethod
    def drive(r: BenchResult) -> tuple[Array, Array]:
        """Drive pulse behind its cable: times [ns] and current [mA]."""
        gen = r.net.bench.generator
        long = float(gen["pulse_ns"]) + (int(gen["count"]) - 1) * float(gen["gap_ns"])
        if gen["shape"] == "measured":
            long += 500.0
        pad = 3 * max(float(gen["rise_ns"]), float(gen["fall_ns"])) + long / 2
        t = np.linspace(-pad, long + pad, 3000)
        y = level(gen, t, r.period_ns) * float(gen["current_ma"])
        return t + float(gen["cable_m"]) * COAX_NS_PER_M, y

    def pulse(self, channel: str) -> Pulse | None:
        """The strongest pulse of a channel after the chosen drive pulse."""
        if channel not in self._pulses:
            t, y = self._piece(channel, self.shot)
            if not t.size or not np.nan_to_num(y).any():
                return None
            top = int(np.nanargmax(y))
            before = np.flatnonzero(~(y[:top] >= y[top] / 2))
            start = float(t[before[-1] + 1]) if before.size else float(t[0])
            self._pulses[channel] = Pulse(float(t[top]), start, float(y[top]))
        return self._pulses[channel]

    def trace(self, channel: str, first: float, last: float) -> tuple[Array, Array]:
        """Signal between two times after the chosen drive pulse, 0 where no light arrives."""
        r = self.result
        assert r is not None
        t0, _y = self._piece(channel, self.shot)
        if not t0.size:
            return np.array([first, last]), np.zeros(2)
        low, high = float(np.nanmin(t0)), float(np.nanmax(t0))
        a = math.ceil((first - high) / r.period_ns)
        b = math.floor((last - low) / r.period_ns)
        b = min(b, a + MAX_PERIODS)
        spans = []
        for n in range(a, b + 1):
            if self.shot + n < 0:
                continue
            # the last calculated pulse is repeated
            t, y = self._piece(channel, min(self.shot + n, r.shots - 1))
            for piece in np.split(np.arange(t.size), np.flatnonzero(np.isnan(t))):
                use = piece[np.isfinite(t[piece])]
                if use.size > 1:
                    spans.append((t[use] + n * r.period_ns, y[use]))
        spans.sort(key=lambda x: float(x[0][0]))
        xs, ys, end = [np.array([first])], [np.zeros(1)], first
        for t, y in spans:
            use = t > end  # light of two drive pulses at the same time is already in the sum
            if not use.any():
                continue
            t, y = t[use], y[use]
            if float(t[0]) - end > 1.0:
                xs.append(np.array([end, float(t[0])]))
                ys.append(np.zeros(2))
            xs.append(t)
            ys.append(y)
            end = float(t[-1])
        if end < last:
            xs.append(np.array([end, last]))
            ys.append(np.zeros(2))
        return np.concatenate(xs), np.concatenate(ys)

    # ------------------------------------------------------------------ time axis
    def window(self) -> tuple[float, float]:
        """First time and length of the window [ns]."""
        a, b = self.plot.viewRange()[0]
        return a * 1e9, (b - a) * 1e9

    def set_window(self, first_ns: float, length_ns: float) -> None:
        """Show another part of the time."""
        self.plot.setXRange(first_ns * 1e-9, (first_ns + length_ns) * 1e-9, padding=0)

    def shift(self, divisions: float) -> None:
        """Move the window to the right (or left)."""
        first, length = self.window()
        self.set_window(first + divisions * length / DIVISIONS, length)

    def _scaled(self, index: int) -> None:
        first, length = self.window()
        new = float(self.scale.itemData(index)) * DIVISIONS
        # the drive pulse stays if it is in the window, otherwise the middle
        fixed = 0.0 if first <= 0 <= first + length else first + length / 2
        self.set_window(fixed - (fixed - first) / length * new, new)

    def _jumped(self, index: int) -> None:
        pulse = self.pulse(self.jump.itemData(index))
        if pulse is not None:
            _first, length = self.window()
            start = 0.0 if self.align.isChecked() else pulse.start_ns
            self.set_window(start - 0.2 * length, length)

    def _range_changed(self, *_: object) -> None:
        if self.isVisible():
            self._wait.start()

    def _other_light(self, *_: object) -> None:
        self._pieces, self._pulses = {}, {}
        self.draw()

    def _aligned(self, *_: object) -> None:
        if self.align.isChecked():
            _first, length = self.window()
            self.set_window(-0.2 * length, length)
        self.draw()

    # ------------------------------------------------------------------ picture
    def draw(self, *_: object) -> None:
        """All channels in the present window."""
        self.plot.clear()
        self._curves = []
        r = self.result
        if r is None or not self.isVisible():
            return
        first, length = self.window()
        first, last = first - length / 2, first + 1.5 * length  # a little more for dragging
        mode = self.layout_choice.currentData()
        channels = [c for c in self.channels() if c not in self.hidden]
        heights = [p.height for c in channels if c and (p := self.pulse(c)) is not None]
        top = max(heights, default=1.0) or 1.0
        for i, channel in enumerate(channels):
            pulse = self.pulse(channel)
            name = self.titles[channel] if channel else "Drive pulse"
            if pulse is None:
                self.plot.plot([], [], pen=pen("#999999", 1), name=f"{name}: no light")
                continue
            back = pulse.start_ns if self.align.isChecked() else 0.0
            t, y = self.trace(channel, first + back, last + back)
            unit = "mW" if channel else "mA"
            size = top if mode == "power" and channel else pulse.height
            y = y / size * (top if mode == "power" else 1.0)
            if mode == "below":
                y = y * 0.85 + (len(channels) - 1 - i)
            text = f"{name}: {pulse.height:.3g} {unit}, starts at {self._time(pulse.start_ns)}"
            color = self.color(channel)
            curve = self.plot.plot((t - back) * 1e-9, y, pen=pen(color, 1.8), name=text)
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
            self._curves.append((curve, (t - back) * 1e-9, y))
        self.plot.setLabel("left", "Power [mW]" if mode == "power" else "")
        self.plot.getAxis("left").setStyle(showValues=mode == "power")
        high = {"below": float(len(channels)), "power": top * 1.08}.get(mode, 1.08)
        self.plot.setYRange(-0.04 * high, high, padding=0)
        if not self.align.isChecked():
            self.plot.addItem(self.now, ignoreBounds=True)
        if self.cursors.isChecked():
            for mark in self.marks:
                self.plot.addItem(mark, ignoreBounds=True)
        self._show_info()
        self._draw_until_now()

    def _draw_until_now(self) -> None:
        """With Draw live every signal ends at the moment of the animation."""
        if not self.live.isChecked() or self.align.isChecked():
            return
        for curve, x, y in self._curves:
            now = self.now.value()
            n = int(np.searchsorted(x, now, side="right"))
            if 0 < n < x.size:
                curve.setData(np.append(x[:n], now), np.append(y[:n], np.interp(now, x, y)))
            else:
                curve.setData(x[:n], y[:n])

    @staticmethod
    def _time(ns: float) -> str:
        return f"{ns:.1f} ns" if abs(ns) < 1e4 else f"{ns / 1e3:.4f} µs"

    def _show_cursors(self, on: bool) -> None:
        if on:
            first, length = self.window()
            for mark, share in zip(self.marks, (0.3, 0.6), strict=True):
                mark.setValue((first + share * length) * 1e-9)
        self.draw()

    def _show_info(self, *_: object) -> None:
        _first, length = self.window()
        text = f"{_name_of(float(f'{length / DIVISIONS:.3g}'))} / div"
        if self.cursors.isChecked():
            a, b = sorted(m.value() * 1e9 for m in self.marks)
            text += f"   Δt = {self._time(b - a)}"
            if b > a:
                text += f" (1/Δt = {1e9 / (b - a):.6g} Hz)"
        self.info.setText(text)

    def set_time(self, t_ns: float) -> None:
        """Moment of the animation."""
        self.now.setValue(t_ns * 1e-9)
        self._draw_until_now()
