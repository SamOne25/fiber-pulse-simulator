"""Plot, tooltip and worker helpers of the window."""

from __future__ import annotations

import gc
import html
import logging
import math
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFormLayout,
    QMenu,
    QTabBar,
    QToolButton,
    QWidget,
    QWidgetAction,
)

from pulssim.tips import TIPS

Array = npt.NDArray[np.float64]
_log = logging.getLogger(__name__)

SERIES_COLORS = ("#2f6fb3", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#7f7f7f")
BAND_COLORS = {
    1530.0: "#7a4fd0",
    1535.0: "#a05a2c",
    1540.0: "#1f5fd6",
    1545.0: "#17becf",
    1550.0: "#2ca02c",
    1555.0: "#ff7f0e",
    1560.0: "#d62728",
    1565.0: "#c2328a",
}


DB_FLOOR, DB_TOP = -50.0, 25.0
LANE = 2.4
"""Distance of two lanes (every pulse is at most 1 high, in both directions)."""


def pen(color: str, width: float = 1.5, dashed: bool = False, dotted: bool = False) -> Any:
    """Pen of a curve."""
    p = pg.mkPen(color=color, width=width)
    if dashed:
        p.setStyle(Qt.PenStyle.DashLine)
    if dotted:
        p.setStyle(Qt.PenStyle.DotLine)
    return p


def make_plot(x_label: str = "", y_label: str = "", title: str | None = None) -> Any:
    """Plot widget with grid and the colours of the system theme."""
    app = QApplication.instance()
    pal = app.palette() if isinstance(app, QApplication) else QPalette()
    w = pg.PlotWidget()
    w.setBackground(pal.color(QPalette.ColorRole.Base))
    fg = pal.color(QPalette.ColorRole.Text)
    item = w.getPlotItem()
    for name in ("left", "bottom", "top", "right"):
        ax = item.getAxis(name)
        ax.setPen(fg)
        ax.setTextPen(fg)
    item.showGrid(x=True, y=True, alpha=0.25)
    if x_label:
        item.setLabel("bottom", x_label)
    if y_label:
        item.setLabel("left", y_label)
    if title:
        item.setTitle(title)
    return w


class Lanes:
    """One part of the fiber with a lane per wavelength."""

    def __init__(self, title: str, x_label: str) -> None:
        self.plot = make_plot(x_label, "", title)
        self.plot.showGrid(x=True, y=False, alpha=0.2)
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.curves: list[tuple[Any, Any]] = []
        self.extra: list[Any] = []

    def build(self, labels: list[tuple[str, str]], x_range: tuple[float, float]) -> None:
        """Create the lanes (label, colour)."""
        for pair in self.curves:
            for c in pair:
                self.plot.removeItem(c)
        for e in self.extra:
            self.plot.removeItem(e)
        self.curves, self.extra = [], []
        n = len(labels)
        for i, (_label, color) in enumerate(labels):
            base = (n - 1 - i) * LANE
            strong, weak = QColor(color), QColor(color)
            strong.setAlpha(190)
            weak.setAlpha(90)
            line = pg.InfiniteLine(base, angle=0, pen=pg.mkPen(color, width=1))
            self.plot.addItem(line)
            self.extra.append(line)
            pair = tuple(
                self.plot.plot([], [], pen=pg.mkPen(color, width=1.2), fillLevel=base, brush=b)
                for b in (strong, weak)
            )
            self.curves.append((pair[0], pair[1]))
        ticks = [((n - 1 - i) * LANE, lab) for i, (lab, _c) in enumerate(labels)]
        self.plot.getAxis("left").setTicks([ticks])
        self.plot.setYRange(-1.2, (n - 1) * LANE + 2.6, padding=0)
        self.plot.setXRange(*x_range, padding=0)

    def marker(self, x: float, text: str, row: int = 0, color: str = "#888888") -> None:
        """Vertical line of a component with its name at the top."""
        line = pg.InfiniteLine(x, angle=90, pen=pen(color, 1.0, dashed=True))
        label = pg.TextItem(text, color=color, anchor=(0.5, 0))
        top = (len(self.curves) - 1) * LANE + 2.55 - 0.65 * row
        self.plot.addItem(line)
        self.plot.addItem(label)
        label.setPos(x, top)
        self.extra += [line, label]

    def show(self, x: Array, up: Array, down: Array) -> None:
        """Draw heights 0 … 1 [lane, position] in both directions."""
        n = len(self.curves)
        for i, (cu, cd) in enumerate(self.curves):
            base = (n - 1 - i) * LANE
            cu.setData(x, base + up[i])
            cd.setData(x, base - down[i])


class ChoiceTabs(QTabBar):
    """Tabs to choose one of several things, used like a combo box."""

    def __init__(self) -> None:
        """Create an empty row of tabs."""
        super().__init__()
        self.setExpanding(False)
        self.setDrawBase(False)
        self.setUsesScrollButtons(True)

    def clear(self) -> None:
        """Remove all tabs."""
        while self.count():
            self.removeTab(self.count() - 1)

    def add_item(self, text: str, data: object) -> None:
        """Add a tab with its value."""
        self.setTabData(self.addTab(text), data)

    def find(self, data: object) -> int:
        """Index of the tab with this value, -1 if there is none."""
        return next((i for i in range(self.count()) if self.tabData(i) == data), -1)

    def value(self) -> Any:
        """Value of the chosen tab, ``None`` without tabs."""
        return self.tabData(self.currentIndex()) if self.count() else None


SPEEDS = (
    ("1/50×", 0.02),
    ("1/20×", 0.05),
    ("1/10×", 0.1),
    ("1/4×", 0.25),
    ("1/2×", 0.5),
    ("1×", 1.0),
    ("2×", 2.0),
    ("4×", 4.0),
    ("8×", 8.0),
    ("20×", 20.0),
    ("50×", 50.0),
)
"""Speeds of the animation: steps of the time slider per picture."""


# --------------------------------------------------------------------------- tooltips
def set_tip(widget: QWidget, name: str) -> None:
    """Give a widget the tooltip ``name``: one bold line, then the explanation."""
    tip = TIPS[name]
    text = f"<b>{html.escape(tip.short, quote=False)}</b>"
    if tip.extended:
        text += f"<p>{html.escape(tip.extended, quote=False)}</p>"
    widget.setToolTip(text)


def label_tips(form: QFormLayout) -> None:
    """Give the labels of a form the tooltips of their fields."""
    for row in range(form.rowCount()):
        field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
        label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
        if field is None or label is None:
            continue
        fw, lw = field.widget(), label.widget()
        if fw is not None and lw is not None:
            lw.setToolTip(fw.toolTip())


# --------------------------------------------------------------------------- worker
class _Signals(QObject):
    done = Signal(object)
    failed = Signal(object, str)


class _Task(QRunnable):
    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.fn = fn
        self.signals = _Signals()

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as exc:  # noqa: BLE001 - shown in the window
            self._emit(self.signals.failed, exc, traceback.format_exc())
        else:
            self._emit(self.signals.done, result)

    @staticmethod
    def _emit(signal: Any, *args: Any) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:  # the program was closed while the simulation was running
            _log.debug("Result after the end of the program")


_RUNNING: set[_Task] = set()


def _unless_deleted(callback: Callable[..., None]) -> Callable[..., None]:
    """Ignore a result that arrives after the window was closed."""

    def call(*args: Any) -> None:
        try:
            callback(*args)
        except RuntimeError as exc:
            if "deleted" not in str(exc):
                raise

    return call


def run_async(
    fn: Callable[[], Any],
    on_done: Callable[[Any], None],
    on_error: Callable[[BaseException, str], None],
) -> None:
    """Run ``fn`` in a worker thread; the callbacks are called in the GUI thread."""
    task = _Task(fn)
    task.setAutoDelete(False)
    _RUNNING.add(task)

    def finish(*_: Any) -> None:
        _RUNNING.discard(task)

    task.signals.done.connect(_unless_deleted(on_done))
    task.signals.failed.connect(_unless_deleted(on_error))
    task.signals.done.connect(finish)
    task.signals.failed.connect(finish)
    QThreadPool.globalInstance().start(task)


def pending_tasks() -> int:
    """Number of tasks that have not finished yet."""
    return len(_RUNNING)


class GuiGarbageCollector(QObject):
    """Runs Python's garbage collection only in the GUI thread.

    Otherwise the worker thread could delete Qt objects, which can block both threads.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        """Switch the automatic collection off and start the timer."""
        super().__init__(parent)
        gc.disable()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.check)
        self._timer.start(1000)

    def check(self) -> None:
        """Collect the generations that are due."""
        counts, limits = gc.get_count(), gc.get_threshold()
        for generation in (2, 1, 0):
            if counts[generation] > limits[generation] > 0:
                gc.collect(generation)
                return


class CheckMenu(QToolButton):
    """Button with a list of boxes to tick; shows the chosen entries.

    Args:
        nothing: Text of the button and of the entry that clears all ticks.
    """

    changed = Signal()

    def __init__(self, nothing: str) -> None:
        super().__init__()
        self.nothing = nothing
        self._menu = QMenu(self)
        self.setMenu(self._menu)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.boxes: list[QCheckBox] = []
        self.fill([])

    def fill(self, entries: list[tuple[str, str]]) -> None:
        """New entries (text, colour); the ticks of the texts that are still there stay."""
        before = {x.text() for x in self.boxes if x.isChecked()}
        self._menu.clear()
        self._menu.addAction(self.nothing, self.clear)
        self._menu.addSeparator()
        self.boxes = []
        for text, color in entries:
            box = QCheckBox(text)  # a widget in the menu: the menu stays open on a click
            dot = QPixmap(12, 12)
            dot.fill(QColor(color))
            box.setIcon(QIcon(dot))
            box.setContentsMargins(8, 3, 12, 3)
            box.setChecked(text in before)
            box.toggled.connect(self._toggled)
            action = QWidgetAction(self._menu)
            action.setDefaultWidget(box)
            self._menu.addAction(action)
            self.boxes.append(box)
        self._show_text()

    def chosen(self) -> tuple[int, ...]:
        """Numbers of the ticked entries."""
        return tuple(i for i, x in enumerate(self.boxes) if x.isChecked())

    def choose(self, *numbers: int) -> None:
        """Tick these entries only."""
        for i, x in enumerate(self.boxes):
            x.blockSignals(True)
            x.setChecked(i in numbers)
            x.blockSignals(False)
        self._toggled()

    def clear(self) -> None:
        """Remove all ticks."""
        self.choose()

    def _toggled(self, *_: object) -> None:
        self._show_text()
        self.changed.emit()

    def _show_text(self) -> None:
        names = [x.text() for x in self.boxes if x.isChecked()]
        self.setText(", ".join(names) if names else self.nothing)


def power_text(watts: float) -> str:
    """Power with a fitting unit."""
    for unit, size in (("W", 1.0), ("mW", 1e-3), ("µW", 1e-6), ("nW", 1e-9)):
        if watts >= size:
            return f"{watts / size:.3g} {unit}"
    return f"{watts / 1e-12:.2g} pW"


def dbm_text(watts: float) -> str:
    """Power in dBm."""
    return f"{10 * math.log10(max(watts, 1e-18) * 1e3):.1f} dBm"


def energy_text(joules: float) -> str:
    """Energy with a fitting unit."""
    for unit, size in (("µJ", 1e-6), ("nJ", 1e-9), ("pJ", 1e-12)):
        if joules >= size:
            return f"{joules / size:.3g} {unit}"
    return f"{joules / 1e-15:.3g} fJ"
