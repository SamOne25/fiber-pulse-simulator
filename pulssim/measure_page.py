"""Page "Simulate measurement" of the construction kit: a fast frequency scan."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from pulssim.bench import Bench
from pulssim.layers import MODES, draw_layers, wanted
from pulssim.measure import (
    MAX_SHARE,
    Echo,
    Scan,
    changes,
    echoes,
    frequency_scan,
    scan_range,
    with_reflection,
)
from pulssim.model import Array, pulse_width
from pulssim.widgets import make_plot, pen, run_async, set_tip

__all__ = ["MeasurePage"]

log = logging.getLogger(__name__)
OPEN_END = 3.4
"""Reflectivity of an open flat fiber end [%]."""


def _dbm(power_w: Array) -> Array:
    return np.asarray(10 * np.log10(np.maximum(power_w * 1e3, 1e-15)))


class MeasurePage(QWidget):
    """Sweeps the drive frequency and shows what the detector would see.

    Args:
        bench: Gives the setup of the bench.
        colors: Gives the colour of every followed wavelength.
    """

    use_frequency = Signal(float)
    """The frequency at the marker shall be set at the function generator."""
    _progress = Signal(int)

    def __init__(self, bench: Callable[[], Bench], colors: Callable[[Array], list[str]]) -> None:
        """Create the inputs and the empty plots."""
        super().__init__()
        self._bench, self._colors = bench, colors
        self.scan: Scan | None = None
        self.without: Scan | None = None
        """The same scan without the reflection that is tested."""
        self.running = False
        self._stop = threading.Event()
        self.detector = QComboBox()
        self.auto = QCheckBox("Around the resonances")
        self.auto.setChecked(True)
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for box in (self.start, self.end):
            box.setRange(1, 1e8)
            box.setDecimals(4)
            box.setSuffix(" Hz")
            box.setEnabled(False)
            box.setKeyboardTracking(False)
        self.points, self.rounds = QSpinBox(), QSpinBox()
        self.points.setRange(3, 1001)
        self.points.setValue(61)
        self.rounds.setRange(2, 200)
        self.rounds.setValue(25)
        self.go = QPushButton("Start scan")
        self.go.clicked.connect(self._clicked)
        self.bar = QProgressBar()
        self.bar.setMaximumWidth(140)
        self.bar.hide()
        self.use = QPushButton("Set generator to ...")
        self.use.setEnabled(False)
        self.use.clicked.connect(lambda: self.use_frequency.emit(self.frequency()))
        self.mirror = QComboBox()
        self.mirror.addItem("off", "")
        self.mirror.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.share = QDoubleSpinBox()
        self.share.setRange(0.0001, MAX_SHARE * 100)
        self.share.setDecimals(4)
        self.share.setValue(OPEN_END)
        self.share.setSuffix(" %")
        self.share.setKeyboardTracking(False)
        self.share_db = QLabel("")
        self.share.valueChanged.connect(self._share_changed)
        self.mirror.currentIndexChanged.connect(self._share_changed)
        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.verdict.hide()
        self.info = QLabel(
            "Every point is a separate simulation with a fixed frequency that starts in the dark."
        )
        self.info.setWordWrap(True)
        for widget, tip in (
            (self.detector, "scan_detector"),
            (self.auto, "scan_auto"),
            (self.points, "scan_points"),
            (self.rounds, "scan_rounds"),
            (self.go, "scan_go"),
            (self.use, "scan_use"),
            (self.mirror, "scan_mirror"),
            (self.share, "scan_share"),
        ):
            set_tip(widget, tip)
        self.auto.toggled.connect(self._auto_changed)
        self._progress.connect(self.bar.setValue)
        row = QHBoxLayout()
        for item in (
            QLabel("Detector:"),
            self.detector,
            self.auto,
            self.start,
            QLabel("to"),
            self.end,
            QLabel("Points:"),
            self.points,
            QLabel("Round trips per point:"),
            self.rounds,
            self.go,
            self.bar,
            self.use,
        ):
            row.addWidget(item)
        row.addStretch(1)
        self.curves = make_plot("Frequency [Hz]", "Mean power [dBm]", "Power per wavelength")
        self.curves.addLegend(offset=(-5, 5))
        self.map = make_plot("Frequency [Hz]", "Wavelength [nm]", "Spectrum over the frequency")
        self.map.showGrid(x=False, y=False)
        for plot in (self.curves, self.map):
            plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.map.setXLink(self.curves)
        self.image = pg.ImageItem()
        self.image.setColorMap(pg.colormap.get("viridis"))
        self.map.addItem(self.image)
        self.line = pg.InfiniteLine(0, angle=90, movable=True, pen=pen("#d55e00", 2.0))
        self.line.sigPositionChanged.connect(self._show_marker)
        self.hover = QCheckBox("Follow the mouse")
        self.hover.setChecked(True)
        self.layers = QComboBox()
        for name, mode in MODES:
            self.layers.addItem(name, mode)
        self.layers.setCurrentIndex(1)
        self.layers.currentIndexChanged.connect(self._show_marker)
        set_tip(self.hover, "scan_hover")
        set_tip(self.layers, "kit_pd_layers")
        self.spectrum = make_plot("Wavelength [nm]", "Level [dBm]", "OSA at this frequency")
        self.pulse = make_plot("Time after the drive pulse [ns]", "Power [mW]", "Photodiode")
        self.pulse.addLegend(offset=(-5, 5))
        self.pulse.getAxis("left").enableAutoSIPrefix(False)
        for plot in (self.curves, self.map):
            plot.scene().sigMouseMoved.connect(lambda pos, p=plot: self._mouse(p, pos))
            plot.scene().sigMouseClicked.connect(self._mouse_clicked)
        self._drawn: tuple[int, int, object] | None = None
        both = QSplitter(Qt.Orientation.Horizontal)
        both.addWidget(self.curves)
        both.addWidget(self.map)
        both.addWidget(self.spectrum)
        both.addWidget(self.pulse)
        both.setSizes([420, 260, 300, 380])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        test = QHBoxLayout()
        for item in (QLabel("Test a reflection at:"), self.mirror, self.share, self.share_db):
            test.addWidget(item)
        test.addWidget(self.verdict, 1)
        test.addStretch(0)
        lay.addLayout(test)
        self._share_changed()
        second = QHBoxLayout()
        second.addWidget(self.info, 1)
        second.addWidget(self.hover)
        second.addWidget(QLabel("Photodiode:"))
        second.addWidget(self.layers)
        lay.addLayout(second)
        lay.addWidget(both, 1)

    def set_reflectors(self, names: list[tuple[str, str]]) -> None:
        """Offer the parts that can throw light back: (id, name)."""
        shown = self.mirror.currentData()
        self.mirror.blockSignals(True)
        self.mirror.clear()
        self.mirror.addItem("off", "")
        for part_id, name in names:
            self.mirror.addItem(name, part_id)
        self.mirror.setCurrentIndex(max(self.mirror.findData(shown), 0))
        self.mirror.blockSignals(False)
        self._share_changed()

    def test_reflection(self, part_id: str) -> None:
        """Choose the part for the reflection test."""
        self.mirror.setCurrentIndex(max(self.mirror.findData(part_id), 0))

    def _share_changed(self, *_: object) -> None:
        """Show the same value as a return loss."""
        on = bool(self.mirror.currentData())
        self.share.setEnabled(on)
        loss = -10 * math.log10(self.share.value() / 100)
        self.share_db.setText(f"= {loss:.1f} dB return loss" if on else "")

    def set_detectors(self, names: list[tuple[str, str]]) -> None:
        """Offer the detectors of the bench: (id, name)."""
        shown = self.detector.currentData()
        self.detector.clear()
        for part_id, name in names:
            self.detector.addItem(name, part_id)
        self.detector.setCurrentIndex(max(self.detector.findData(shown), 0))
        if not self.running:
            self.go.setEnabled(bool(names))
        self._auto_changed()

    def _auto_changed(self, *_: object) -> None:
        """Show the range around the resonances."""
        auto = self.auto.isChecked()
        self.start.setEnabled(not auto)
        self.end.setEnabled(not auto)
        if auto:
            try:
                low, high = scan_range(self._bench())
            except ValueError as exc:
                self.info.setText(str(exc) + ".")
                return
            self.start.setValue(low)
            self.end.setValue(high)

    def stop(self) -> None:
        """End a running scan after the current frequency."""
        self._stop.set()

    def _clicked(self) -> None:
        if self.running:
            self.stop()
        else:
            self.run()

    def run(self) -> None:
        """Start the scan in a worker thread."""
        self._auto_changed()
        low, high = sorted((self.start.value(), self.end.value()))
        detector = self.detector.currentData()
        if detector is None or low == high:
            self.info.setText("A detector and two different frequencies are needed.")
            return
        bench = Bench.from_dict(self._bench().to_dict())
        frequencies = np.linspace(low, high, self.points.value())
        rounds = self.rounds.value()
        part_id, share = str(self.mirror.currentData() or ""), self.share.value() / 100
        setups = [bench]
        if part_id:
            setups = [with_reflection(bench, part_id, x) for x in (0.0, share)]
        stop = self._stop = threading.Event()
        self.running = True
        self.go.setText("Stop")
        self.bar.setRange(0, frequencies.size * len(setups))
        self.bar.setValue(0)
        self.bar.show()
        self.info.setText("Scanning ...")

        def step(done: int) -> bool:
            try:
                self._progress.emit(done)
            except RuntimeError:  # the window was closed
                return False
            return not stop.is_set()

        def work() -> tuple[list[Scan], list[Echo]]:
            scans: list[Scan] = []
            for setup in setups:
                before = len(scans) * frequencies.size
                scans.append(
                    frequency_scan(
                        setup, detector, frequencies, rounds, lambda n, b=before: step(b + n)
                    )
                )
                if stop.is_set():
                    break
            return scans, echoes(bench, part_id, share) if part_id else []

        run_async(work, self._done, self._failed)

    def _ended(self) -> None:
        self.running = False
        self.go.setText("Start scan")
        self.bar.hide()

    def _failed(self, exc: BaseException, trace: str) -> None:
        self._ended()
        if not isinstance(exc, ValueError):
            log.error("Frequency scan failed: %s", trace)
        self.info.setText(f"<b>Not possible:</b> {exc}")

    def _done(self, found: tuple[list[Scan], list[Echo]]) -> None:
        self._ended()
        scans, over = found
        scan = self.scan = scans[-1]
        self.without = scans[0] if len(scans) > 1 else None
        self.curves.clear()
        f = scan.frequency_hz
        names = [*(f"{x:.6g} nm" for x in scan.lines_nm), "other light"]
        for k, (name, color) in enumerate(zip(names, self._colors(scan.lines_nm), strict=True)):
            self.curves.plot(
                f,
                _dbm(scan.power_w[:, k]),
                pen=pen(color, 1.8),
                name=name,
                symbol="o",
                symbolSize=3,
                symbolBrush=color,
                symbolPen=None,
            )
        if self.without is not None:
            self._draw_without(self.without)
        self._explain(over)
        whole = _dbm(scan.power_w.sum(axis=1))
        self.curves.plot(f, whole, pen=pen("#444444", 1.6, dashed=True), name="all light")
        self._drawn = None
        self.spectrum.setXRange(scan.wavelength_nm[0], scan.wavelength_nm[-1], padding=0)
        high = float(_dbm(scan.spectrum_w).max())
        self.spectrum.setYRange(high - 60, high + 3)  # the same for all frequencies
        top = float(whole.max())
        self.curves.setYRange(top - 45, top + 3)
        self.curves.addItem(self.line)
        lam = np.linspace(scan.wavelength_nm[0], scan.wavelength_nm[-1], 700)
        level = np.array([_dbm(np.interp(lam, scan.wavelength_nm, x)) for x in scan.spectrum_w])
        # a line is narrower than a step of the picture: draw it at least one step wide
        for k, line in enumerate(scan.lines_nm):
            i = int(np.argmin(np.abs(lam - line)))
            j = int(np.argmin(np.abs(scan.wavelength_nm - line)))
            level[:, i - 2 : i + 3] = np.maximum(
                level[:, i - 2 : i + 3], _dbm(scan.spectrum_w[:, j])[:, None]
            )
        self.image.setImage(level, levels=(float(level.max()) - 45, float(level.max())))
        half = float(f[1] - f[0]) / 2 if f.size > 1 else 0.5
        width = float(f[-1] - f[0]) + 2 * half
        self.image.setRect(float(f[0]) - half, float(lam[0]), width, float(lam[-1] - lam[0]))
        self.use.setEnabled(True)
        best = int(np.argmax(scan.power_w[:, :-1].max(axis=1)))
        self.line.setBounds((float(f[0]), float(f[-1])))
        self.line.setValue(float(f[best]))
        self._show_marker()

    def _draw_without(self, scan: Scan) -> None:
        """Dashed curves of the scan without the reflection."""
        for k, color in enumerate(self._colors(scan.lines_nm)[:-1]):
            self.curves.plot(
                scan.frequency_hz, _dbm(scan.power_w[:, k]), pen=pen(color, 1.2, dashed=True)
            )
        # one entry for all of them in the legend
        self.curves.plot([], [], pen=pen("#444444", 1.2, dashed=True), name="without reflection")

    def _explain(self, over: list[Echo]) -> None:
        """Say in words what the reflection does and mark the resonances over it."""
        self.verdict.setVisible(self.without is not None)
        scan, without = self.scan, self.without
        if scan is None or without is None:
            return
        low, high = float(scan.frequency_hz[0]), float(scan.frequency_hz[-1])
        near = [e for e in over if any(low <= f <= high for f in e.frequency_hz)][:2]
        colors = self._colors(scan.lines_nm)
        for e in near:
            for f, color in zip(e.frequency_hz, colors, strict=False):
                if low <= f <= high:
                    mark = pg.InfiniteLine(f, angle=90, pen=pen(color, 1.0, dotted=True))
                    self.curves.addItem(mark, ignoreBounds=True)
        text = []
        for e in near:
            when = f"{abs(e.later_ns):.1f} ns {'later' if e.later_ns > 0 else 'earlier'}"
            text.append(f"{when} and {e.weaker_db:.0f} dB weaker")
        part = "Light over this reflection comes back " + " or ".join(text) + ". " if text else ""
        wrong = changes(without, scan)
        if wrong:
            wrong.sort(key=lambda c: -c.stronger_db)
            c = wrong[0]
            place = f"{c.first_hz:.4f} Hz"
            if c.last_hz > c.first_hz:
                place = f"{c.first_hz:.4f} to {c.last_hz:.4f} Hz"
            instead = (
                f"instead of {c.before_nm:.6g} nm"
                if math.isfinite(c.before_nm)
                else "where no line was before"
            )
            points = "place" if len(wrong) == 1 else "places"
            part += (
                f"<b>The strongest line changes at {len(wrong)} {points}</b>, most at {place}: "
                f"{c.after_nm:.6g} nm {instead} (+{c.stronger_db:.0f} dB)."
            )
        else:
            part += "<b>The strongest line stays the same at every frequency.</b>"
        self.verdict.setText(part)

    def frequency(self) -> float:
        """Simulated frequency next to the orange line."""
        assert self.scan is not None
        f = self.scan.frequency_hz
        return float(f[int(np.argmin(np.abs(f - self.line.value())))])

    def _mouse(self, plot: Any, pos: Any) -> None:
        """Move the line with the mouse."""
        box = plot.getPlotItem().vb
        if (
            self.scan is None
            or not self.hover.isChecked()
            or not box.sceneBoundingRect().contains(pos)
        ):
            return
        low, high = self.scan.frequency_hz[[0, -1]]
        self.line.setValue(min(max(box.mapSceneToView(pos).x(), float(low)), float(high)))

    def _mouse_clicked(self, event: Any) -> None:
        """A click keeps the frequency, the next one lets the line go again."""
        if self.scan is not None and event.button() == Qt.MouseButton.LeftButton:
            self.hover.setChecked(not self.hover.isChecked())

    def _draw_detector(self, scan: Scan, i: int) -> None:
        """Spectrum and pulse at one frequency."""
        key = (i, self.layers.currentIndex(), scan)
        if self._drawn is not None and self._drawn[:2] == key[:2] and self._drawn[2] is scan:
            return
        self._drawn = key
        self.spectrum.clear()
        if self.without is not None and i < self.without.frequency_hz.size:
            old = self.without
            self.spectrum.plot(
                old.wavelength_nm, _dbm(old.spectrum_w[i]), pen=pen("#888888", 1.2, dashed=True)
            )
        self.spectrum.plot(scan.wavelength_nm, _dbm(scan.spectrum_w[i]), pen=pen("#2f6fb3", 1.5))
        self.pulse.clear()
        t, power = scan.signals[i]
        names = [*(f"{x:.6g} nm" for x in scan.lines_nm), "other light"]
        colors, mode = self._colors(scan.lines_nm), self.layers.currentData()
        y = power * 1e3
        total = np.nan_to_num(y).sum(axis=0)
        if mode == "lines":
            self.pulse.plot(t, total, pen=pen("#666666", 2.0), name="photodiode")
            for k, name in enumerate(names):
                if np.nanmax(y[k]) > 0.003 * total.max():
                    self.pulse.plot(t, y[k], pen=pen(colors[k], 1.3), name=name, connect="finite")
        else:
            draw_layers(self.pulse, t, y, names, colors, wanted(mode, scan.lasing[i]))
        lit = np.flatnonzero(total > 0.01 * total.max())
        if lit.size:
            top = int(np.argmax(total))
            gaps = np.flatnonzero(np.isnan(t))
            a = int(gaps[gaps < top].max(initial=-1)) + 1
            b = int(gaps[gaps > top].min(initial=t.size))
            near = lit[(lit >= a) & (lit < b)]
            low, high = float(t[near[0]]), float(t[near[-1]])
            self.pulse.setXRange(low, high + 0.35 * (high - low))  # room for the legend
            width = pulse_width(t[a:b], total[a:b])
            self.pulse.setTitle(f"Photodiode: peak {total.max():.3g} mW, {width:.1f} ns (FWHM)")

    def _show_marker(self, *_: object) -> None:
        """Values at the marker."""
        scan = self.scan
        if scan is None:
            return
        i = int(np.argmin(np.abs(scan.frequency_hz - self.line.value())))
        k = int(np.argmax(scan.power_w[i, :-1]))
        self.use.setText(f"Set generator to {scan.frequency_hz[i]:.4f} Hz")
        self.info.setText(
            f"{scan.frequency_hz[i]:.4f} Hz: strongest grating {scan.lines_nm[k]:.6g} nm with "
            f"{_dbm(scan.power_w[i, k]):.1f} dBm mean power, peak of the pulse "
            f"{scan.peak_w[i] * 1e3:.3g} mW. Every point is the state after the chosen number of "
            "round trips, without noise. A click into the first or second plot keeps the frequency."
        )
        self._draw_detector(scan, i)
