"""Construction kit: put a setup together from parts and watch the pulse run through it.

The parts lie on a canvas (:class:`Canvas`). Ports are connected by dragging from one to the
other. Every change is simulated in the background with :func:`pulssim.bench.run_bench`; the
fibers on the canvas then show the light that is in them.
"""

from __future__ import annotations

import html
import itertools
import json
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QContextMenuEvent,
    QFont,
    QHelpEvent,
    QHideEvent,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
    QShortcut,
    QShowEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyleOptionGraphicsItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolTip,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pulssim import local
from pulssim.bench import (
    COAX_NS_PER_M,
    DETECTORS,
    FIBERS,
    GENERATOR,
    GENERATORS,
    GLASS_KEYS,
    GRATINGS,
    KINDS,
    PIGTAILS,
    TEMPLATES,
    Bench,
    BenchResult,
    Moment,
    Param,
    Part,
    Port,
    Section,
    level,
    run_bench,
    run_until_steady,
    sections_text,
    template,
)
from pulssim.catalog import DEVICES, Device, devices_for
from pulssim.focus import Visit, next_moment, visits
from pulssim.follow import Follower, Leg, MarkerItem, distance_text
from pulssim.layers import MODES, draw_layers, lasing, wanted
from pulssim.local import local_setup
from pulssim.magnifier import Magnifier
from pulssim.measure import reflectors
from pulssim.measure_page import MeasurePage
from pulssim.model import C0, Array, SimParams, pulse_width, read_driver_pulse
from pulssim.otdr import OtdrTrace, read_otdr
from pulssim.place_page import PlacePage
from pulssim.power import (
    connection_energy,
    inner_port,
    kerr_warning,
    part_ports,
    part_ways,
    port_power,
    pulse_numbers,
)
from pulssim.power_page import PowerPage
from pulssim.reels import CONNECTOR_DB, add_reel, join, reels_of, reels_text, split
from pulssim.reflect import Meeting, meetings
from pulssim.route import Hop, Route, destinations, find_route
from pulssim.scope_page import ScopePage
from pulssim.snapshots import SnapshotList
from pulssim.time_window import TimeWindow
from pulssim.timing import reaction
from pulssim.widgets import (
    BAND_COLORS,
    DB_FLOOR,
    DB_TOP,
    LANE,
    SERIES_COLORS,
    SPEEDS,
    CheckMenu,
    ChoiceTabs,
    Lanes,
    dbm_text,
    energy_text,
    make_plot,
    pen,
    power_text,
    run_async,
    set_tip,
)

__all__ = ["Canvas", "KitView"]

log = logging.getLogger(__name__)

GRID = 10.0
REST_COLOR = "#8a8a8a"
BOA_ON, BOA_OFF = "#1fa83c", "#e07b00"
"""Colours of a BOA with and without current."""
GROUP_COLORS = {
    "Light": "#d55e00",
    "Fiber": "#2f6fb3",
    "Reflectors": "#6b6b6b",
    "Routing": "#7b4fb3",
    "Detectors": "#009e73",
}
SIDE_LIGHT = (
    ("not shown", None),
    ("down to 1 µW (-30 dBm)", 1e-6),
    ("down to 100 nW (-40 dBm)", 1e-7),
    ("down to 10 nW (-50 dBm)", 1e-8),
    ("down to 1 nW (-60 dBm)", 1e-9),
    ("down to 1 pW (-90 dBm)", 1e-12),
)
"""How far light beside the followed way is shown."""
SIZES = {
    "boa": (70, 0),
    "source": (90, 50),
    "fiber": (140, 0),
    "spool": (160, 0),
    "pc": (140, 0),
    "loss": (26, 26),
    "fbg": (90, 0),
    "array": (240, 0),
    "mirror": (24, 0),
    "coupler": (90, 90),
    "circulator": (60, 60),
    "isolator": (56, 36),
    "filter": (60, 40),
    "photodiode": (120, 64),
    "osa": (120, 64),
}
"""Usual width and height; a height of 0 follows from the number of lanes."""
SMALLEST = (26.0, 20.0)
LANE_PX = 13.0
PIGTAIL_PX = 100.0
"""Drawn length of a fiber that belongs to a BOA or a mirror."""


def line_colors(lams: Array) -> list[str]:
    """One colour per wavelength, blue to red, and grey for the other light."""
    out = []
    for k, lam in enumerate(lams):
        hue = round(225 * (1 - k / max(len(lams) - 1, 1))) if len(lams) > 1 else 120
        out.append(
            BAND_COLORS.get(5.0 * round(float(lam) / 5.0)) or QColor.fromHsv(hue, 210, 215).name()
        )
    return [*out, REST_COLOR]


def _unique_names(parts: list[Part]) -> dict[str, str]:
    """Name of every part; equal names get a number."""
    titles = [p.title for p in parts]
    out: dict[str, str] = {}
    for i, p in enumerate(parts):
        many = titles.count(p.title) > 1
        out[p.id] = f"{p.title} {titles[: i + 1].count(p.title)}" if many else p.title
    return out


def _reel_count(part: Part) -> int:
    try:
        return len(reels_of(part))
    except ValueError:
        return 0


def _row(name: str, color: str, *cells: str) -> str:
    """Row of a table in a tooltip."""
    mark = f"<span style='color:{color}'>■</span> " if color else ""
    return f"<tr><td>{mark}{name}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def heights(power_w: Array, top: float | None) -> Array:
    """Height 0 … 1 of the light: dBm scale, or linear relative to ``top``."""
    if top is None:
        dbm = 10 * np.log10(np.maximum(power_w * 1e3, 1e-20))
        return np.asarray(np.clip((dbm - DB_FLOOR) / (DB_TOP - DB_FLOOR), 0, 1))
    return np.asarray(np.clip(power_w / max(top, 1e-300), 0, 1))


# --------------------------------------------------------------------------- canvas
FOCUS_MODES = (("Slow here, fast elsewhere", "slow"), ("Pause here, fast elsewhere", "pause"))
"""What happens at the part in focus."""


def _tempo_text(tempo: float) -> str:
    """Name of a speed of the animation."""
    return next((name for name, x in SPEEDS if x == tempo), f"{tempo:g}×")


class PartItem(QGraphicsItem):
    """A part on the canvas; position = left edge, vertical centre."""

    def __init__(self, part: Part, canvas: Canvas) -> None:
        super().__init__()
        self.part, self.canvas = part, canvas
        self.light: dict[str, tuple[Array, Array]] = {}
        """Heights of the light away from the start of the fiber and back, per piece of fiber.

        "" = the fiber itself, otherwise the port of a fiber that belongs to a BOA or mirror.
        """
        self.dots: list[tuple[int, int, float, float]] = []
        self.picture: list[tuple[float, float, str]] = []
        """Spectrum on the screen of an OSA: (place, height, colour), both 0 … 1."""
        self.trace: tuple[Array, Array, float] | None = None
        """Pulse on the screen of a photodiode: places, heights and the place of now."""
        self.level_text = ""
        """Highest level on the screen of an OSA, written below it."""
        self.on = 0.0
        flags = QGraphicsItem.GraphicsItemFlag
        self.setFlags(flags.ItemIsMovable | flags.ItemIsSelectable | flags.ItemSendsGeometryChanges)
        self.setZValue(1)
        self.setPos(part.x, part.y)
        tip = KINDS[part.kind].tip
        self.setToolTip(f"<b>{part.title}</b><p>{tip}</p>")

    @property
    def size(self) -> tuple[float, float]:
        """Width and height."""
        w, h = SIZES[self.part.kind]
        w += PIGTAIL_PX * len(self.pigtails)
        h = h or max(34.0, LANE_PX * len(self.canvas.colors) + 6)
        return self.part.width or w, self.part.height or h

    def resize(self, width: float, height: float) -> None:
        """Give the symbol another size; 0 = usual size."""
        self.prepareGeometryChange()
        smallest = SMALLEST[0]
        if self.pigtails:
            smallest = SIZES[self.part.kind][0] + 30.0 * len(self.pigtails)
        self.part.width = max(round(width / GRID) * GRID, smallest) if width else 0.0
        self.part.height = max(round(height / GRID) * GRID, SMALLEST[1]) if height else 0.0
        self.canvas.update_wires(self.part.id)
        self.update()

    @property
    def tail(self) -> float:
        """Drawn length of a fiber that belongs to the part."""
        n = len(self.pigtails)
        return (self.size[0] - SIZES[self.part.kind][0]) / n if n else 0.0

    @property
    def cross(self) -> QPointF:
        """Middle of the button that deletes the selected part."""
        w, h = self.size
        return QPointF(w + 9, -h / 2 - 9)

    @property
    def grip(self) -> QPointF:
        """Middle of the corner that changes the size of the selected part."""
        w, h = self.size
        return QPointF(w + 7, h / 2 + 7)

    @property
    def pigtails(self) -> list[str]:
        """Ports with a fiber that belongs to the part."""
        lengths = PIGTAILS.get(self.part.kind, {})
        return [port for port, key in lengths.items() if self.part[key] > 0]

    @property
    def body(self) -> QRectF:
        """The part without its fibers."""
        w, h = self.size
        left = right = 0.0
        for port in self.pigtails:
            if self.port_pos(port)[0].x() < 1:
                left = self.tail
            else:
                right = self.tail
        return QRectF(left, -h / 2, w - left - right, h)

    @property
    def fiber(self) -> bool:
        """Whether light can be shown in this part."""
        return self.part.kind in (*FIBERS, *GRATINGS)

    def port_pos(self, name: str) -> tuple[QPointF, QPointF]:
        """Position of a port in the item and its direction."""
        w, h = self.size
        side, share = KINDS[self.part.kind].ports[name]
        if self.part.flipped and side in ("left", "right"):
            side = "right" if side == "left" else "left"
        if side == "top":
            return QPointF(w * share, -h / 2), QPointF(0, -1)
        x = 0.0 if side == "left" else w
        return QPointF(x, h * (share - 0.5)), QPointF(-1 if side == "left" else 1, 0)

    def port_at(self, pos: QPointF, reach: float = 9.0) -> str | None:
        """Port next to a position in the item."""
        for name in KINDS[self.part.kind].ports:
            d = self.port_pos(name)[0] - pos
            if math.hypot(d.x(), d.y()) <= reach:
                return name
        return None

    def boundingRect(self) -> QRectF:  # Qt API
        """Box with ports and texts."""
        w, h = self.size
        return QRectF(-45, -h / 2 - 24, w + 90, h + 48)

    def shape(self) -> QPainterPath:  # Qt API
        """Clickable area: the box and the ports."""
        w, h = self.size
        path = QPainterPath()
        path.addRect(QRectF(0, -h / 2, w, h))
        for name in KINDS[self.part.kind].ports:
            path.addEllipse(self.port_pos(name)[0], 8, 8)
        path.setFillRule(Qt.FillRule.WindingFill)
        return path

    def itemChange(self, change: Any, value: Any) -> Any:  # Qt API
        """Keep to the grid and take the connections along."""
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            return QPointF(round(value.x() / GRID) * GRID, round(value.y() / GRID) * GRID)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.part.x, self.part.y = self.pos().x(), self.pos().y()
            self.canvas.update_wires(self.part.id)
        return super().itemChange(change, value)

    @property
    def color(self) -> QColor:
        """Colour of the group; a BOA is green while current flows and orange without."""
        if self.part.kind == "boa":
            return QColor(BOA_ON if self.on > 0.02 else BOA_OFF)
        return QColor(GROUP_COLORS[KINDS[self.part.kind].group])

    def caption(self) -> str:
        """Second line of text: the most important value."""
        p = self.part
        if p.kind in FIBERS:
            km = p.length_m / 1000
            return f"{km:.4g} km" if km >= 1 else f"{p.length_m:.4g} m"
        if p.kind == "loss":
            return f"{p['loss_db']:g} dB"
        if p.kind == "coupler":
            return f"{p['ratio']:g} : {100 - p['ratio']:g}"
        if p.kind in ("fbg", "filter", "source"):
            return f"{p['wavelength_nm']:g} nm"
        if p.kind == "array":
            n = len([x for x in str(p["wavelengths_nm"]).replace(";", ",").split(",") if x.strip()])
            return f"{n} gratings"
        return self.level_text

    def paint(
        self, q: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:  # Qt API
        """Box, light, name and ports."""
        del option, widget
        w, h = self.size
        part = self.part
        color = self.color
        text = self.canvas.palette().color(self.canvas.foregroundRole())
        fill = QColor(color)
        fill.setAlpha(12 if self.fiber else round(40 + 190 * self.on))
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.setPen(QPen(color, 2.6 if self.isSelected() else 1.3))
        q.setBrush(fill)
        box = self.body
        for port in self.pigtails:
            start = self.port_pos(port)[0].x()
            away = self.tail if start < 1 else -self.tail
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(QColor(47, 111, 179, 16))
            q.drawRect(QRectF(min(start, start + away), -h / 2, self.tail, h))
            self._paint_light(q, start, away, h, self.light.get(port))
        q.setPen(QPen(color, 2.6 if self.isSelected() else 1.3))
        q.setBrush(fill)
        if part.kind == "circulator":
            q.drawEllipse(box)
        else:
            q.drawRoundedRect(box, 5, 5)
        if self.fiber:
            start, way = (w, -w) if part.flipped else (0.0, w)
            self._paint_light(q, start, way, h, self.light.get(""))
        q.save()
        q.translate(box.left(), 0)
        self._symbol(q, box.width(), h, color)
        q.restore()
        q.setPen(text)
        font = QFont(self.canvas.font())
        font.setPointSizeF(8.0)
        q.setFont(font)
        center = Qt.AlignmentFlag.AlignHCenter
        wide = QRectF(-44, 0, w + 88, 16)
        name = "C" if part.kind == "loss" and not part.name else part.title
        middle = box.center().x() - w / 2
        if part.tempo != 1:
            name += f"  ▶ {_tempo_text(part.tempo)}"
        if self.canvas.focus == part.id:
            name = f"◎ {name}"
        q.drawText(wide.translated(middle, -h / 2 - 18), center, name)
        for port in self.pigtails:
            start = self.port_pos(port)[0].x()
            left = start if start < 1 else start - self.tail
            length = float(part[PIGTAILS[part.kind][port]])
            r = QRectF(left, h / 2 + 3, self.tail, 16)
            q.drawText(r, center, f"{length:.4g} m")
        below = part.kind not in ("source", "circulator")
        caption = self.caption()
        if part.kind in GRATINGS:
            self._paint_gratings(q, w, h, text)
        elif part.kind == "boa" and caption:  # above its name
            q.drawText(wide.translated(middle, -h / 2 - 32), center, caption)
        elif caption and below:
            q.drawText(wide.translated(0, h / 2 + 3), center, caption)
        elif caption:
            q.drawText(wide.translated(0, -8), center, caption)
        if part.kind == "spool":
            self._paint_reels(q, w, h, text)
        self._paint_ports(q, color)
        if self.isSelected():
            self._paint_handles(q)

    def _paint_reels(self, q: QPainter, w: float, h: float, text: QColor) -> None:
        """Connectors between the reels of a line and the length of every reel."""
        try:
            reels = reels_of(self.part)
        except ValueError:
            return
        if len(reels) < 2:
            return
        total = sum(r.km for r in reels)
        done = 0.0
        wide = w / len(reels) >= 62
        for i, r in enumerate(reels):
            middle = (done + r.km / 2) / total * w
            done += r.km
            end = done / total * w
            if self.part.flipped:
                middle, end = w - middle, w - end
            if wide:
                q.setPen(text)
                box = QRectF(middle - 40, -h / 2 + 1, 80, 14)
                q.drawText(box, Qt.AlignmentFlag.AlignCenter, f"{r.km:.4g} km")
            if i < len(reels) - 1:
                q.setPen(QPen(QColor(GROUP_COLORS["Fiber"]), 1.2))
                q.drawLine(QPointF(end, -h / 2), QPointF(end, h / 2))
                q.setBrush(QColor("#dce9f7"))
                plug = QRectF(end - 6, -7, 12, 14)
                q.drawRoundedRect(plug, 3, 3)
                q.setPen(QColor("#1d3f66"))
                q.drawText(plug, Qt.AlignmentFlag.AlignCenter, "C")

    def _paint_handles(self, q: QPainter) -> None:
        """Button to delete the part and corner to change its size."""
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor("#d62728"))
        q.drawEllipse(self.cross, 8, 8)
        q.setPen(QPen(QColor("#ffffff"), 1.8))
        for d in (QPointF(3, 3), QPointF(3, -3)):
            q.drawLine(self.cross - d, self.cross + d)
        q.setPen(QPen(QColor("#6b6b6b"), 1.6))
        for d in (2.0, 6.0, 10.0):
            q.drawLine(self.grip + QPointF(4 - d, 4), self.grip + QPointF(4, 4 - d))

    def grating_x(self, index: int) -> float:
        """Place of a grating in the item."""
        gratings = self.part.gratings
        length = gratings[-1][0]
        lead = gratings[1][0] / 2 if len(gratings) > 1 and gratings[1][0] > 0 else 0.05
        share = (gratings[index][0] + lead) / (length + 2 * lead)
        return self.size[0] * (1 - share if self.part.flipped else share)

    def _paint_gratings(self, q: QPainter, w: float, h: float, text: QColor) -> None:
        """Every grating at its place, strong in the lane of its wavelength."""
        try:
            gratings = self.part.gratings
        except ValueError:
            return
        colors, lines = self.canvas.colors, self.canvas.lines
        shift = self.canvas.shifts.get(self.part.id, 0.0)
        lane = (h - 6) / len(colors)
        room = w / len(gratings)
        for i, (_x, lam) in enumerate(gratings):
            x0 = self.grating_x(i)
            q.setPen(QPen(QColor(130, 130, 130, 110), 1.0))
            for d in (-4, 0, 4):
                q.drawLine(QPointF(x0 + d, -h / 2 + 3), QPointF(x0 + d, h / 2 - 3))
            near = [abs(x - lam - shift) for x in lines]
            if near and min(near) < 1e-6:
                k = near.index(min(near))
                y = -h / 2 + 3 + k * lane
                q.setPen(QPen(QColor(colors[k]).darker(130), 2.2))
                for d in (-4, 0, 4):
                    q.drawLine(QPointF(x0 + d, y + 1), QPointF(x0 + d, y + lane - 1))
            if room >= 34 or lam in (gratings[0][1], gratings[-1][1]):
                q.setPen(text)
                r = QRectF(x0 - 30, h / 2 + 3, 60, 16)
                q.drawText(r, Qt.AlignmentFlag.AlignHCenter, f"{lam:g}")

    def _paint_ports(self, q: QPainter, color: QColor) -> None:
        numbered = self.part.kind in ("coupler", "circulator")
        for name in KINDS[self.part.kind].ports:
            pos, out = self.port_pos(name)
            q.setPen(QPen(color, 1.4))
            busy = self.canvas.connected((self.part.id, name))
            q.setBrush(QBrush(color) if busy else QBrush(QColor("#ffffff")))
            q.drawEllipse(pos, 4.5, 4.5)
            if numbered:
                q.setPen(self.canvas.palette().color(self.canvas.foregroundRole()))
                r = QRectF(pos.x() - 20 - out.x() * 11, pos.y() - 8 - out.y() * 13, 40, 16)
                q.drawText(r, Qt.AlignmentFlag.AlignCenter, name)

    def _symbol(self, q: QPainter, w: float, h: float, color: QColor) -> None:
        """Small drawing that shows what the part does."""
        q.setPen(QPen(color, 1.6))
        q.setBrush(Qt.BrushStyle.NoBrush)
        kind = self.part.kind
        if kind == "boa":
            q.setBrush(QColor(color))
            q.drawPolygon(
                QPolygonF([QPointF(w * x, h * y) for x, y in ((0.3, -0.25), (0.3, 0.25), (0.7, 0))])
            )
        elif kind == "isolator":
            a, b = (0.25, 0.75) if not self.part.flipped else (0.75, 0.25)
            q.drawLine(QPointF(w * a, 0), QPointF(w * b, 0))
            step = 7 if b > a else -7
            for dy in (-6, 6):
                q.drawLine(QPointF(w * b, 0), QPointF(w * b - step, dy))
        elif kind == "coupler":
            self._coupler(q, w, h, color)
        elif kind == "osa":
            q.drawRect(QRectF(8, -h / 2 + 6, w - 16, h - 12))
            for x, high, name in self.picture:
                q.setPen(QPen(QColor(name), 1.6))
                x0 = 11 + x * (w - 22)
                q.drawLine(QPointF(x0, h / 2 - 7), QPointF(x0, h / 2 - 7 - high * (h - 16)))
        elif kind == "photodiode":
            q.drawRect(QRectF(8, -h / 2 + 6, w - 16, h - 12))
            if self.trace is not None:
                x, y, now = self.trace
                points = [
                    QPointF(11 + float(a) * (w - 22), h / 2 - 9 - float(b) * (h - 20))
                    for a, b in zip(x, y, strict=True)
                ]
                q.setPen(QPen(QColor(150, 150, 150, 120), 1.0))
                q.drawPolyline(QPolygonF(points))
                seen = [p for p, a in zip(points, x, strict=True) if a <= now]
                q.setPen(QPen(color, 2.0))
                q.drawPolyline(QPolygonF(seen))
        elif kind == "filter":
            path = QPainterPath(QPointF(8, h * 0.25))
            path.cubicTo(w * 0.45, h * 0.25, w * 0.4, -h * 0.3, w / 2, -h * 0.3)
            path.cubicTo(w * 0.6, -h * 0.3, w * 0.55, h * 0.25, w - 8, h * 0.25)
            q.drawPath(path)

    def _coupler(self, q: QPainter, w: float, h: float, color: QColor) -> None:
        """Ways through the coupler: thick = the larger share, with the share at every port."""
        share = float(self.part["ratio"])
        y = h / 4
        for a, b, part in (
            (-y, -y, share),
            (y, y, share),
            (-y, y, 100 - share),
            (y, -y, 100 - share),
        ):
            if part <= 0:
                continue
            path = _coupler_path(w, a, b)
            c = QColor(color)
            c.setAlpha(255 if part >= 50 else 130)
            q.setPen(QPen(c, 1.0 + 2.2 * part / 100))
            q.drawPath(path)
        q.setPen(self.canvas.palette().color(self.canvas.foregroundRole()))
        for x, side in ((5.0, Qt.AlignmentFlag.AlignLeft), (w - 45, Qt.AlignmentFlag.AlignRight)):
            for high, part in ((-y - 18, share), (y + 6, 100 - share)):
                q.drawText(QRectF(x, high, 40, 12), side, f"{part:g} %")

    def _paint_light(
        self,
        q: QPainter,
        start: float,
        way: float,
        h: float,
        light: tuple[Array, Array] | None,
    ) -> None:
        """Lanes per wavelength from ``start`` (port a of the fiber) over the width ``way``.

        Above the line = light away from port a, below = back.
        """
        colors = self.canvas.colors
        lane = (h - 6) / len(colors)
        followed = self.canvas.followed
        for i, name in enumerate(colors):
            base = -h / 2 + 3 + (i + 0.5) * lane
            c = QColor(name)
            pale = 1.0 if not followed or i in followed else 0.2
            c.setAlphaF(pale)
            q.setPen(QPen(c, 0.7))
            q.drawLine(QPointF(start, base), QPointF(start + way, base))
            for data, sign, alpha in zip(light or (), (-1, 1), (200, 110), strict=False):
                if i >= data.shape[0] or not data[i].any():
                    continue
                c.setAlpha(round(alpha * pale))
                n = data.shape[1]
                points = [QPointF(start, base)]
                points += [
                    QPointF(start + way * j / (n - 1), base + sign * float(v) * lane * 0.48)
                    for j, v in enumerate(data[i])
                ]
                points.append(QPointF(start + way, base))
                q.setPen(Qt.PenStyle.NoPen)
                q.setBrush(c)
                q.drawPolygon(QPolygonF(points))
        for k, sign, share, high in self.dots:
            base = -h / 2 + 3 + (k + 0.5) * lane - sign * lane * 0.22
            c = QColor(colors[min(k, len(colors) - 1)])
            c.setAlpha(230 if sign > 0 else 140)
            if followed and k not in followed:
                c.setAlpha(40)
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(c)
            r = 1.0 + 3.6 * high
            q.drawEllipse(QPointF(start + way * share, base), r, r)


class WireItem(QGraphicsPathItem):
    """Connection of two ports."""

    def __init__(self, a: Port, b: Port, canvas: Canvas) -> None:
        super().__init__()
        self.a, self.b, self.canvas = a, b, canvas
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(0)
        self.color = GROUP_COLORS["Fiber"]
        """Colour of the wavelength with the most light."""
        self.strength = 1.0
        """Below 1 = pale, because the followed wavelength does not pass here."""
        self.setToolTip(
            "Connection without length and loss, in the colour of the wavelength with the most light "
            "(grey = ASE). Click and press Delete to remove it."
        )
        self.refresh()

    def refresh(self) -> None:
        """Draw it between the current places of the ports."""
        ends = [self.canvas.scene_port(p) for p in (self.a, self.b)]
        self.setPath(_curve(*ends[0], *ends[1]))

    def shape(self) -> QPainterPath:  # Qt API
        """A wider line is easier to click."""
        stroker = QPainterPathStroker()
        stroker.setWidth(10)
        return stroker.createStroke(self.path())

    def paint(
        self, q: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:  # Qt API
        """Line in the colour of the fibers."""
        del option, widget
        color = QColor(self.color)
        color.setAlphaF(self.strength)
        line = QPen(color, 4.0 if self.isSelected() else 2.4)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.setPen(line)
        q.drawPath(self.path())


class CableItem(QGraphicsPathItem):
    """Electric cable; the signal on its way is drawn brighter."""

    PIECES = 24

    def __init__(self, color: str, text: str = "") -> None:
        super().__init__()
        self.color, self.text = QColor(color), text
        self.signal: list[float] = []
        """Height of the signal 0 … 1 at equal distances from the start."""
        self.setPen(QPen(self.color, 1.6, Qt.PenStyle.DashLine))
        self.setZValue(-1)

    def boundingRect(self) -> QRectF:  # Qt API
        """Path with room for the text."""
        return super().boundingRect().adjusted(-60, -14, 60, 14)

    def paint(
        self, q: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:  # Qt API
        """Dashed line, signal and the length of the cable."""
        super().paint(q, option, widget)
        path = self.path()
        if any(x > 0.02 for x in self.signal):
            places = [path.pointAtPercent(i / self.PIECES) for i in range(self.PIECES + 1)]
            glow = QColor(self.color)
            for (a, b), high in zip(itertools.pairwise(places), self.signal, strict=True):
                glow.setAlphaF(min(max(high, 0.0), 1.0) * 0.8)
                q.setPen(QPen(glow, 6.0))
                q.drawLine(a, b)
        if self.text:
            font = QFont(q.font())
            font.setPointSizeF(7.5)
            q.setFont(font)
            q.setPen(self.color.darker(120))
            at = path.pointAtPercent(0.5)
            q.drawText(
                QRectF(at.x() + 5, at.y() - 8, 90, 16), Qt.AlignmentFlag.AlignVCenter, self.text
            )


class DeviceItem(QGraphicsItem):
    """Electric device on the bench: a box that can be moved, with its cables."""

    WIDE, HIGH = 130.0, 64.0
    COLOR = "#b35900"
    PLACE = ""
    """Name of the value of the bench with the place of the device."""
    TIP = ""

    def __init__(self, canvas: Canvas) -> None:
        super().__init__()
        self.canvas = canvas
        flags = QGraphicsItem.GraphicsItemFlag
        self.setFlags(flags.ItemIsMovable | flags.ItemIsSelectable | flags.ItemSendsGeometryChanges)
        self.setZValue(1)
        self.setToolTip(self.TIP)
        self.cables: list[tuple[str, CableItem]] = []
        self.setPos(*(getattr(canvas.bench, self.PLACE) or self.usual_place()))

    def usual_place(self) -> tuple[float, float]:
        """Place as long as it was not moved."""
        raise NotImplementedError

    def boundingRect(self) -> QRectF:  # Qt API
        """Box with the texts below."""
        return QRectF(-20, -5, self.WIDE + 40, self.HIGH + 42)

    def shape(self) -> QPainterPath:  # Qt API
        """Only the box can be clicked."""
        path = QPainterPath()
        path.addRect(QRectF(0, 0, self.WIDE, self.HIGH))
        return path

    def itemChange(self, change: Any, value: Any) -> Any:  # Qt API
        """Keep to the grid and take the cables along."""
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            return QPointF(round(value.x() / GRID) * GRID, round(value.y() / GRID) * GRID)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.scene():
            setattr(self.canvas.bench, self.PLACE, (self.pos().x(), self.pos().y()))
            self.canvas.refresh_devices()
        return super().itemChange(change, value)

    def rewire(self) -> None:
        """New cables."""
        for _id, cable in self.cables:
            self.canvas.scene().removeItem(cable)
        self.cables = self.new_cables()
        for _id, cable in self.cables:
            self.canvas.scene().addItem(cable)
        self.refresh()

    def new_cables(self) -> list[tuple[str, CableItem]]:
        """Cables with the id of the part at the other end."""
        raise NotImplementedError

    def refresh(self) -> None:
        """Draw the cables between the present places."""
        raise NotImplementedError

    def _box(self, q: QPainter, name: str, text: str) -> None:
        """Box with two lines of text below it."""
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self.COLOR)
        q.setPen(QPen(color, 3.0 if self.isSelected() else 1.5))
        fill = QColor(color)
        fill.setAlpha(35)
        q.setBrush(fill)
        q.drawRoundedRect(QRectF(0, 0, self.WIDE, self.HIGH), 5, 5)
        q.setPen(self.canvas.palette().color(self.canvas.foregroundRole()))
        font = QFont(q.font())
        font.setPointSizeF(8.0)
        q.setFont(font)
        middle = Qt.AlignmentFlag.AlignCenter
        q.drawText(QRectF(-20, self.HIGH + 3, self.WIDE + 40, 15), middle, name)
        q.drawText(QRectF(-20, self.HIGH + 18, self.WIDE + 40, 15), middle, text)


class GeneratorItem(DeviceItem):
    """Function generator on the bench; its current goes to every BOA and laser source."""

    PLACE = "generator_at"
    TIP = "Click to set the pulse, the BOA current and the frequency"

    def usual_place(self) -> tuple[float, float]:
        """Below the first BOA."""
        boa = next((p for p in self.canvas.bench.parts.values() if p.kind == "boa"), None)
        return (boa.x + 50, boa.y + 130) if boa is not None else (0.0, 260.0)

    def new_cables(self) -> list[tuple[str, CableItem]]:
        """Cables to all driven parts."""
        parts = self.canvas.bench.parts.values()
        return [(p.id, CableItem(self.COLOR)) for p in parts if p.kind in ("boa", "source")]

    def refresh(self) -> None:
        """Draw the cables between the present places."""
        for part_id, cable in self.cables:
            item = self.canvas.items_of.get(part_id)
            if item is None:
                continue
            w, h = item.size
            chip = SIZES[item.part.kind][0]
            first = "b" if item.part.flipped else "a"
            x = (item.tail if first in item.pigtails else 0.0) + chip / 2
            end = item.mapToScene(QPointF(min(x, w), h / 2))
            up = end.y() < self.pos().y() + self.HIGH / 2
            start = self.pos() + QPointF(self.WIDE / 2, 0 if up else self.HIGH)
            cable.setPath(_curve(start, QPointF(0, -1 if up else 1), end, QPointF(0, 1)))

    def paint(
        self, q: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:  # Qt API
        """Box with the pulse, the name and the most important values."""
        del option, widget
        gen = self.canvas.bench.generator
        self._box(q, str(gen["name"]), f"{gen['current_ma']:.4g} mA, {gen['pulse_ns']:g} ns")
        q.setPen(QPen(QColor(self.COLOR), 2.0))
        y0, y1 = self.HIGH - 14, 14.0
        points = ((10, y0), (42, y0), (48, y1), (82, y1), (88, y0), (120, y0))
        q.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))


class ScopeItem(DeviceItem):
    """Oscilloscope on the bench: one cable from every photodiode, one from the generator."""

    COLOR = "#4a5a6a"
    PLACE = "scope_at"
    TIP = (
        "<b>Oscilloscope</b><p>It sees every signal after its cable (0.66 c, about 5 ns per metre). "
        "The length is a value of the photodiode, and of the function generator for the drive "
        "pulse. Click to see the signals.</p>"
    )
    DRIVE = "#8a8a8a"

    def __init__(self, canvas: Canvas) -> None:
        super().__init__(canvas)
        self.traces: dict[str, tuple[Array, Array, float]] = {}
        """Pulse of every channel as on a photodiode; the generator is ``""``."""

    @property
    def diodes(self) -> list[Part]:
        """Photodiodes in the order of the page "Oscilloscope"."""
        return [p for p in self.canvas.bench.parts.values() if p.kind == "photodiode"]

    def usual_place(self) -> tuple[float, float]:
        """Below all parts, under the last photodiode."""
        parts = list(self.canvas.bench.parts.values())
        diodes = self.diodes
        if not diodes:
            return 0.0, 400.0
        return max(p.x for p in diodes), max(p.y for p in parts) + 110

    def new_cables(self) -> list[tuple[str, CableItem]]:
        """Cables from the generator and all photodiodes, with their lengths."""
        self.setVisible(bool(self.diodes))
        if not self.diodes:
            return []

        def text(m: float) -> str:
            return f"{m:.4g} m, {m * COAX_NS_PER_M:.1f} ns" if m else ""

        meters = float(self.canvas.bench.generator["cable_m"])
        out = [("", CableItem(self.DRIVE, text(meters)))]
        for i, p in enumerate(self.diodes, 1):
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            out.append((p.id, CableItem(color, text(float(p["coax_m"])))))
        return out

    def refresh(self) -> None:
        """Draw the cables between the present places."""
        for i, (part_id, cable) in enumerate(self.cables):
            if part_id:
                item = self.canvas.items_of.get(part_id)
                if item is None:
                    continue
                w, _h = item.size
                start, out = item.mapToScene(QPointF(w, 0)), QPointF(1, 0)
                if item.part.flipped:
                    start, out = item.mapToScene(QPointF(0, 0)), QPointF(-1, 0)
                end = self.pos() + QPointF(self.WIDE * (i + 0.5) / len(self.cables), 0)
                cable.setPath(_curve(start, out, end, QPointF(0, -1)))
            elif self.canvas.generator is not None:
                g = self.canvas.generator
                start = g.pos() + QPointF(g.WIDE, g.HIGH / 2)
                end = self.pos() + QPointF(0, self.HIGH / 2)
                cable.setPath(_curve(start, QPointF(1, 0), end, QPointF(-1, 0)))

    def paint(
        self, q: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:  # Qt API
        """Screen with the pulses of all channels, each in its own time window."""
        del option, widget
        self._box(q, "Oscilloscope", f"{len(self.diodes) + 1} channels")
        colors = {part_id: cable.color for part_id, cable in self.cables}
        w, h = self.WIDE - 20, self.HIGH - 22
        for part_id, (x, y, now) in self.traces.items():
            if part_id not in colors or part_id in self.canvas.hidden_channels:
                continue
            points = [
                QPointF(10 + float(a) * w, self.HIGH - 10 - float(b) * h)
                for a, b in zip(x, y, strict=True)
            ]
            pale = QColor(colors[part_id])
            pale.setAlpha(70)
            q.setPen(QPen(pale, 1.0))
            q.drawPolyline(QPolygonF(points))
            q.setPen(QPen(colors[part_id], 2.0))
            q.drawPolyline(QPolygonF([p for p, a in zip(points, x, strict=True) if a <= now]))


def _coupler_path(w: float, a: float, b: float) -> QPainterPath:
    """Way through a coupler of the width ``w`` from the height ``a`` to ``b``."""
    path = QPainterPath(QPointF(20, a))
    path.cubicTo(w * 0.45, a, w * 0.55, b, w - 20, b)
    return path


def _curve(p: QPointF, dp: QPointF, q: QPointF, dq: QPointF) -> QPainterPath:
    """Smooth line that leaves both ports straight."""
    path = QPainterPath(p)
    distance = math.hypot(q.x() - p.x(), q.y() - p.y())
    reach = min(max(distance * 0.4, 8.0), 120.0)
    path.cubicTo(p + dp * reach, q + dq * reach, q)
    return path


def _outside(hop: Hop, port: str) -> Port:
    """Port on the bench for a port of the simulation."""
    name, dot, pigtail = hop.part_id.partition(".")
    return (name, pigtail) if dot and port == "a" else (name, "" if dot else port)


class Canvas(QGraphicsView):
    """The bench on the screen."""

    edited = Signal()
    """Parts or connections changed (new simulation needed)."""
    moved = Signal()
    """Only positions changed."""
    chosen = Signal(object)
    """Id of the selected part or ``None``."""
    message = Signal(str)
    hovered = Signal(str)
    """Part under the mouse, "scope" for the oscilloscope, "" for nothing."""
    model_chosen = Signal(object, str)
    focus_chosen = Signal(str, str)
    reflection_chosen = Signal(str)
    """The reflection of this part shall be tested in a scan."""
    cables_chosen = Signal(object)
    channel_switched = Signal(str, bool)

    def __init__(self) -> None:
        """Create an empty canvas."""
        super().__init__()
        self.bench = Bench()
        self.colors: list[str] = [REST_COLOR]
        self.lines: list[float] = []
        """Wavelengths of the lanes."""
        self.followed: tuple[int, ...] = ()
        """Lanes of the wavelengths that are followed; the others are pale."""
        self.marker = MarkerItem()
        self.shifts: dict[str, float] = {}
        """Change of the wavelengths of a grating by its temperature [nm]."""
        self.items_of: dict[str, PartItem] = {}
        self.focus = ""
        """Part that the animation looks at."""
        self.hidden_channels: set[str] = set()
        """Channels of the oscilloscope that are switched off; the generator is ``""``."""
        self.generator: GeneratorItem | None = None
        self.scope: ScopeItem | None = None
        self.wire_items: list[WireItem] = []
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._scene.selectionChanged.connect(self._selection)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._from: Port | None = None
        self._line: QGraphicsPathItem | None = None
        self._places: dict[str, tuple[float, float]] = {}
        self._under = ""
        self.magnify = True
        """Whether the part under the mouse is shown in large."""
        self.viewport().setMouseTracking(True)
        self._used: set[Port] = set()
        self._resizing: PartItem | None = None
        self.describe: Callable[[str, str | None], str] = lambda _part, _port: ""
        """Text about the light at a port or in a part, for the tooltip."""
        self.magnifier_open: Callable[[], bool] = lambda: False

    def _hover(self, pos: QPoint | None) -> None:
        """Tell which part is under the mouse; at a port the tooltip is more useful."""
        found = ""
        if pos is not None and self._port_under(self.mapToScene(pos), 12.0) is None:
            for item in self._scene.items(self.mapToScene(pos)):
                if isinstance(item, PartItem):
                    found = item.part.id
                    break
                if isinstance(item, ScopeItem):
                    found = "scope"
                    break
        if found != self._under:
            self._under = found
            self.hovered.emit(found)

    def place_of(self, part_id: str) -> QRect:
        """Place of a part in the viewport."""
        item = self.scope if part_id == "scope" else self.items_of.get(part_id)
        if item is None:
            return QRect()
        return self.mapFromScene(item.sceneBoundingRect()).boundingRect()

    def viewportEvent(self, event: QEvent) -> bool:  # Qt API
        """Tooltip with the power at the port or part under the mouse."""
        if event.type() == QEvent.Type.MouseMove and isinstance(event, QMouseEvent):
            free = event.buttons() == Qt.MouseButton.NoButton
            self._hover(event.position().toPoint() if free else None)
        elif event.type() in (
            QEvent.Type.Leave,
            QEvent.Type.MouseButtonPress,
            QEvent.Type.Wheel,
            QEvent.Type.ContextMenu,
        ):
            self._hover(None)
        if event.type() == QEvent.Type.ToolTip and isinstance(event, QHelpEvent):
            text = self.light_text(self.mapToScene(event.pos()))
            if self.magnifier_open():
                text = ""
            if text:
                QToolTip.showText(event.globalPos(), text, self.viewport())
                return True
        return super().viewportEvent(event)

    def light_text(self, pos: QPointF) -> str:
        """Power at the port or in the part at a place of the scene."""
        port = self._port_under(pos, 12.0)
        if port is not None:
            return self.describe(*port)
        for item in self._scene.items(pos):
            if isinstance(item, PartItem):
                return self.describe(item.part.id, None)
        return ""

    # ------------------------------------------------------------------ content
    def set_bench(self, bench: Bench, fit: bool = True) -> None:
        """Show another setup."""
        self.bench = bench
        self._scene.blockSignals(True)
        self._scene.clear()
        self._scene.blockSignals(False)
        self.items_of, self.wire_items = {}, []
        self.generator = self.scope = None
        self._from = self._line = self._resizing = None
        for part in bench.parts.values():
            self._add_item(part)
        self.generator = GeneratorItem(self)
        self._scene.addItem(self.generator)
        self.scope = ScopeItem(self)
        self._scene.addItem(self.scope)
        self.marker = MarkerItem()
        self._scene.addItem(self.marker)
        self.rewire()
        self.chosen.emit(None)
        if fit:
            self.fit()

    def _add_item(self, part: Part) -> PartItem:
        item = PartItem(part, self)
        self._scene.addItem(item)
        self.items_of[part.id] = item
        return item

    def rewire(self) -> None:
        """Draw all connections again."""
        self._scene.blockSignals(True)
        for w in self.wire_items:
            self._scene.removeItem(w)
        self._scene.blockSignals(False)
        self._used = {p for w in self.bench.wires for p in w}
        self.wire_items = [WireItem(a, b, self) for a, b in self.bench.wires]
        for w in self.wire_items:
            self._scene.addItem(w)
        self.rewire_devices()
        self.viewport().update()

    def rewire_devices(self) -> None:
        """New cables of the generator and the oscilloscope."""
        for device in (self.generator, self.scope):
            if device is not None:
                device.rewire()

    def refresh_devices(self) -> None:
        """Take the cables of the generator and the oscilloscope along."""
        for device in (self.generator, self.scope):
            if device is not None:
                device.refresh()

    def update_wires(self, part_id: str) -> None:
        """Take the connections of a moved part along."""
        for w in self.wire_items:
            if part_id in (w.a[0], w.b[0]):
                w.refresh()
        self.refresh_devices()

    def set_colors(self, colors: list[str]) -> None:
        """Colours of the lanes; their number decides the height of the fibers."""
        if colors != self.colors:
            for item in self.items_of.values():
                item.prepareGeometryChange()
            self.colors = colors
            for w in self.wire_items:
                w.refresh()
            self.refresh_devices()
            self.viewport().update()

    def fit(self) -> None:
        """Show the whole setup."""
        rect = self._scene.itemsBoundingRect().adjusted(-15, -15, 15, 15)
        if self.items_of:
            self.setSceneRect(rect.adjusted(-1500, -1000, 1500, 1000))
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
            if self.transform().m11() > 1.3:
                self.resetTransform()
                self.scale(1.3, 1.3)
                self.centerOn(rect.center())

    def connected(self, port: Port) -> bool:
        """Whether something is connected to a port."""
        return port in self._used

    def scene_port(self, port: Port) -> tuple[QPointF, QPointF]:
        """Place and direction of a port on the canvas."""
        item = self.items_of[port[0]]
        pos, out = item.port_pos(port[1])
        return item.mapToScene(pos), out

    # ------------------------------------------------------------------ followed light
    def legs(self, route: Route, lane: int) -> list[Leg]:
        """Way of a wavelength over the parts and connections; empty if a part is missing."""
        legs: list[Leg] = []

        def go(points: list[QPointF], hop: int, shares: list[float]) -> None:
            pairs = zip(itertools.pairwise(points), itertools.pairwise(shares), strict=True)
            legs.extend(Leg(a, b, hop, s, t) for (a, b), (s, t) in pairs)

        for i, hop in enumerate(route.hops):
            item = self.items_of.get(hop.part_id.partition(".")[0])
            if item is None:
                return []
            points, shares = self._through(item, hop, lane)
            points = [item.mapToScene(p) for p in points]
            if legs:  # the connection in front of the part, or a jump inside a part
                before = route.hops[i - 1]
                ends = (_outside(before, before.exit), _outside(hop, hop.entrance))
                wire = next((w for w in self.wire_items if {w.a, w.b} == set(ends)), None)
                line = [legs[-1].b, points[0]]
                if wire is not None:
                    line = [wire.path().pointAtPercent(k / 16) for k in range(17)]
                    line = line if wire.a == ends[0] else line[::-1]
                    line = [legs[-1].b, *line[1:-1], points[0]]
                go(line, i, [0.0] * len(line))
            go(points, i, shares)
        return legs

    def _through(self, item: PartItem, hop: Hop, number: int) -> tuple[list[QPointF], list[float]]:
        """Way through a part in its own coordinates, and the share of the time at every point."""
        part, body = item.part, item.body
        _name, dot, pigtail = hop.part_id.partition(".")
        wide = (item.size[1] - 6) / len(self.colors)
        lane = -item.size[1] / 2 + 3 + (number + 0.5) * wide

        def at_body(port: str) -> float:
            """Edge of the box where a port, or the fiber behind it, begins."""
            return body.left() if item.port_pos(port)[0].x() < 1 else body.right()

        if dot:  # fiber that belongs to the part; its port a is the outer end
            outer, inner = item.port_pos(pigtail)[0], at_body(pigtail)
            y = lane + (-0.22 if hop.entrance == "a" else 0.22) * wide
            shift = math.copysign(min(8.0, abs(inner - outer.x()) / 4), inner - outer.x())
            points = [outer, QPointF(outer.x() + shift, y), QPointF(inner, y)]
            shares = [0.0, shift / (inner - outer.x()), 1.0]
            if hop.entrance == "b":
                points, shares = points[::-1], [1 - x for x in shares[::-1]]
            return points, shares

        def end(port: str) -> QPointF:
            if port in item.pigtails:
                return QPointF(at_body(port), lane)
            return item.port_pos(port)[0]

        first, last = end(hop.entrance), end(hop.exit)
        if part.kind == "coupler":  # along the drawn fibers
            left, right = (first, last) if first.x() < last.x() else (last, first)
            path = _coupler_path(right.x(), left.y(), right.y())
            points = [left, *(path.pointAtPercent(k / 16) for k in range(17)), right]
            if left is last:
                points.reverse()
            way = [math.hypot(b.x() - a.x(), b.y() - a.y()) for a, b in itertools.pairwise(points)]
            return points, [0.0, *(x / sum(way) for x in itertools.accumulate(way))]
        if part.kind == "mirror":
            far = body.right() if first.x() < body.center().x() else body.left()
            middle = QPointF((far + first.x()) / 2, first.y())
            return [first, middle, last], [0.0, 0.5, 1.0]
        if part.kind in GRATINGS and hop.turn is not None:
            x = item.grating_x(hop.turn)
            up = -0.22 if hop.entrance == "a" else 0.22
            step = math.copysign(min(6.0, abs(x - first.x()) / 3), x - first.x())
            there, back = lane + up * wide, lane - up * wide
            points = [
                first,
                QPointF(first.x() + step, there),
                QPointF(x, there),
                QPointF(x, back),
                QPointF(first.x() + step, back),
                last,
            ]
            return points, [0.0, 0.05, 0.5, 0.5, 0.95, 1.0]
        if part.kind in (*FIBERS, *GRATINGS):
            y = lane + (-0.22 if hop.entrance == "a" else 0.22) * wide
            step = math.copysign(min(8.0, abs(last.x() - first.x()) / 4), last.x() - first.x())
            share = step / (last.x() - first.x())
            points = [first, QPointF(first.x() + step, y), QPointF(last.x() - step, y), last]
            return points, [0.0, share, 1 - share, 1.0]
        if part.kind in DETECTORS or hop.last:
            # it ends at the edge of a detector
            inside = 1.0 if part.kind in DETECTORS else body.width() / 2
            way = math.copysign(inside, body.center().x() - first.x())
            return [first, first + QPointF(way, 0)], [0.0, 1.0]
        middle = QPointF((first.x() + last.x()) / 2, (first.y() + last.y()) / 2)
        if hop.entrance == hop.exit:  # thrown back at the surface
            middle = first + (QPointF(body.center().x(), first.y()) - first) * 0.4
        return [first, middle, last], [0.0, 0.5, 1.0]

    # ------------------------------------------------------------------ editing
    def add(self, kind: str, **values: Any) -> Part:
        """Put a new part into the middle of the view, next to the selected part if there is one."""
        middle = self.mapToScene(self.viewport().rect().center())
        chosen = self.selected_part()
        if chosen is not None:
            w, _h = self.items_of[chosen.id].size
            middle = QPointF(chosen.x + w + 40, chosen.y)
        part = self.bench.add(kind, middle.x(), middle.y(), **values)
        item = self._add_item(part)
        while [
            x
            for x in self.items_of.values()
            if x is not item and x.sceneBoundingRect().contains(item.pos() + QPointF(5, 0))
        ]:
            item.setPos(item.pos() + QPointF(0, 70))
        self._scene.clearSelection()
        item.setSelected(True)
        self.rewire_devices()
        self.edited.emit()
        return part

    def selected_part(self) -> Part | None:
        """The selected part, if it is only one."""
        found = [i for i in self._scene.selectedItems() if isinstance(i, PartItem)]
        return found[0].part if len(found) == 1 else None

    def select(self, part_id: str) -> None:
        """Select one part."""
        self._scene.clearSelection()
        if part_id in self.items_of:
            self.items_of[part_id].setSelected(True)

    def remove_selected(self) -> None:
        """Delete the selected parts and connections."""
        chosen = self._scene.selectedItems()
        if not chosen:
            return
        for i in chosen:
            if isinstance(i, WireItem):
                self.bench.wires = [w for w in self.bench.wires if w != (i.a, i.b)]
        for i in chosen:
            if isinstance(i, PartItem):
                self.bench.remove(i.part.id)
        self.set_bench(self.bench, fit=False)
        self.edited.emit()

    def flip_selected(self) -> None:
        """Swap left and right of the selected parts."""
        for i in self._scene.selectedItems():
            if isinstance(i, PartItem):
                i.part.flipped = not i.part.flipped
                i.update()
                self.update_wires(i.part.id)
        self.moved.emit()

    def connect_ports(self, a: Port, b: Port) -> bool:
        """Connect two ports; says why if it is not possible."""
        try:
            self.bench.connect(a, b)
        except ValueError as exc:
            self.message.emit(str(exc))
            return False
        self.rewire()
        self.edited.emit()
        return True

    def _selection(self) -> None:
        part = self.selected_part()
        if part is None and self.generator is not None and self.generator.isSelected():
            self.chosen.emit("generator")
            return
        if part is None and self.scope is not None and self.scope.isSelected():
            self.chosen.emit("scope")
            return
        self.chosen.emit(part.id if part else None)

    # ------------------------------------------------------------------ mouse and keys
    def _port_under(self, pos: QPointF, reach: float) -> Port | None:
        best: tuple[float, Port] | None = None
        for part_id, item in self.items_of.items():
            for name in KINDS[item.part.kind].ports:
                d = item.mapToScene(item.port_pos(name)[0]) - pos
                away = math.hypot(d.x(), d.y())
                if away <= reach and (best is None or away < best[0]):
                    best = (away, (part_id, name))
        return best[1] if best else None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # Qt API
        """Start a connection at a port, otherwise select and move."""
        pos = self.mapToScene(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and self._press_handle(pos):
            return
        port = self._port_under(pos, 9.0)
        if port is not None and event.button() == Qt.MouseButton.LeftButton:
            self._from = port
            self._line = QGraphicsPathItem()
            self._line.setPen(QPen(QColor("#d55e00"), 2, Qt.PenStyle.DashLine))
            self._scene.addItem(self._line)
            return
        self._places = self._all_places()
        frame = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        drag = QGraphicsView.DragMode
        self.setDragMode(drag.RubberBandDrag if frame else drag.ScrollHandDrag)
        super().mousePressEvent(event)

    def _all_places(self) -> dict[str, tuple[float, float]]:
        places = {k: (i.part.x, i.part.y) for k, i in self.items_of.items()}
        if self.generator is not None:
            places["generator"] = (self.generator.x(), self.generator.y())
        if self.scope is not None:
            places["scope"] = (self.scope.x(), self.scope.y())
        return places

    def _press_handle(self, pos: QPointF) -> bool:
        """Delete button or size corner of a selected part under the mouse."""
        for item in self.items_of.values():
            if not item.isSelected():
                continue
            local = item.mapFromScene(pos)
            if (local - item.cross).manhattanLength() <= 12:
                self.remove_selected()
                return True
            if (local - item.grip).manhattanLength() <= 13:
                self._resizing = item
                return True
        return False

    def _resize_to(self, pos: QPointF) -> None:
        """Take the corner of the part along with the mouse; the left edge stays."""
        item = self._resizing
        assert item is not None
        local = item.mapFromScene(pos)
        item.resize(max(local.x() - 7, 1.0), max(2 * (local.y() - 7), 1.0))

    def menu_for(self, item: QGraphicsItem) -> QMenu:
        """Menu of the right mouse button for a part or a connection."""
        if not item.isSelected():
            self._scene.clearSelection()
            item.setSelected(True)
        menu = QMenu(self)
        menu.addAction("Delete", self.remove_selected)
        if isinstance(item, WireItem):
            menu.addAction("Insert a connector", lambda: self.insert_connector(item))
        if isinstance(item, PartItem):
            self._add_models(menu, item.part)
            self._add_focus(menu, item.part)
            if item.part.kind == "osa":
                self._add_osa_choice(menu, item.part)
            if "return_db" in item.part.values:
                part_id = item.part.id
                menu.addAction(
                    "Test its reflection in a scan", lambda: self.reflection_chosen.emit(part_id)
                )
            menu.addAction("Swap sides", self.flip_selected)
            menu.addAction("Usual size", self.usual_size)
            parts = [i.part for i in self._scene.selectedItems() if isinstance(i, PartItem)]
            if len([p for p in parts if p.kind in ("spool", "fiber")]) > 1:
                menu.addAction("Join to one line", self.join_selected)
            if len(parts) == 1 and parts[0].kind == "spool" and _reel_count(parts[0]) > 1:
                menu.addAction("Split into single reels", self.split_selected)
            fibers = [p for p in parts if p.kind in FIBERS]
            if fibers:
                self._add_tempo(menu, fibers)
        return menu

    def _add_models(self, menu: QMenu, part: Part) -> None:
        """Entries for the known devices of this type, one menu per maker."""
        known = devices_for(part.kind)
        own = [n for n, d in local.own_parts().items() if d["kind"] == part.kind]
        if not known and not own:
            return
        sub = menu.addMenu("Model")
        makers: dict[str, QMenu] = {}
        for maker, name, text in [
            *(("My parts", n, n) for n in own),
            *((d.maker, d.name, d.short) for d in known),
        ]:
            if maker not in makers:
                makers[maker] = sub.addMenu(maker)
            action = makers[maker].addAction(text)
            action.setCheckable(True)
            action.setChecked(part.name == name)
            action.triggered.connect(lambda _=False, n=name: self.model_chosen.emit(part, n))

    def _add_focus(self, menu: QMenu, part: Part) -> None:
        """Entries to look at this part while the rest runs fast."""
        sub = menu.addMenu("Focus")
        for text, mode in FOCUS_MODES:
            sub.addAction(text, lambda m=mode: self.focus_chosen.emit(part.id, m))
        if self.focus:
            sub.addSeparator()
            sub.addAction("No focus", lambda: self.focus_chosen.emit("", ""))

    def scope_menu(self) -> QMenu:
        """Menu of the oscilloscope: channels and cables."""
        menu = QMenu(self)
        names = {p.id: p.title for p in self.bench.parts.values() if p.kind == "photodiode"}
        for channel, name in {"": "Drive pulse", **names}.items():
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(channel not in self.hidden_channels)
            action.triggered.connect(lambda on, c=channel: self.channel_switched.emit(c, on))
        menu.addSeparator()
        menu.addAction("All cables 1 m", lambda: self.cables_chosen.emit(1.0))
        menu.addAction("All cables ...", lambda: self.cables_chosen.emit(None))
        return menu

    def _add_osa_choice(self, menu: QMenu, part: Part) -> None:
        """What the OSA shows on the canvas."""
        for text, average in (
            ("Show the light of this moment", False),
            ("Show the average (like a real OSA)", True),
        ):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(part.average == average)
            action.triggered.connect(lambda _=False, x=average: self.set_average(part, x))

    def set_average(self, part: Part, average: bool) -> None:
        """Show the average or the light of this moment at an OSA."""
        part.average = average
        self.moved.emit()

    def _add_tempo(self, menu: QMenu, fibers: list[Part]) -> None:
        """Entries for the speed of the animation in the selected fibers."""
        now = {p.tempo for p in fibers}
        sub = menu.addMenu("Playback speed here")
        for name, tempo in SPEEDS:
            action = sub.addAction(f"{name} (like the rest)" if tempo == 1 else name)
            action.setCheckable(True)
            action.setChecked(now == {tempo})
            action.triggered.connect(lambda _=False, x=tempo: self.set_tempo(fibers, x))
        if any(p.tempo != 1 for p in self.bench.parts.values()):
            sub.addSeparator()
            everything = list(self.bench.parts.values())
            sub.addAction("All fibers 1×", lambda: self.set_tempo(everything, 1.0))

    def set_tempo(self, parts: Iterable[Part], tempo: float) -> None:
        """Play the light in some parts faster or slower than in the others."""
        for part in parts:
            part.tempo = tempo
        self._scene.update()
        self.moved.emit()

    def insert_connector(self, wire: WireItem) -> None:
        """Put a connector into a connection."""
        middle = wire.path().pointAtPercent(0.5)
        self.bench.disconnect(wire.a)
        plug = self.bench.add("loss", middle.x() - 12, middle.y(), loss_db=CONNECTOR_DB)
        self.bench.connect(wire.a, (plug.id, "a"))
        self.bench.connect((plug.id, "b"), wire.b)
        self.set_bench(self.bench, fit=False)
        self.edited.emit()
        self.select(plug.id)

    def join_selected(self) -> None:
        """Make one line of the selected fibers, with connectors between them."""
        ids = [i.part.id for i in self._scene.selectedItems() if isinstance(i, PartItem)]
        try:
            line = join(self.bench, ids)
        except ValueError as exc:
            self.message.emit(str(exc))
            return
        self.set_bench(self.bench, fit=False)
        self.edited.emit()
        self.select(line.id)

    def split_selected(self) -> None:
        """Make single reels and connectors of the selected line."""
        part = self.selected_part()
        if part is None:
            return
        try:
            split(self.bench, part.id)
        except ValueError as exc:
            self.message.emit(str(exc))
            return
        self.set_bench(self.bench, fit=False)
        self.edited.emit()

    def usual_size(self) -> None:
        """Give the selected parts their usual size again."""
        for i in self._scene.selectedItems():
            if isinstance(i, PartItem):
                i.resize(0, 0)
        self.moved.emit()

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # Qt API
        """Menu of the right mouse button."""
        item = self.itemAt(event.pos())
        if isinstance(item, PartItem | WireItem):
            self.menu_for(item).popup(event.globalPos())
        elif isinstance(item, ScopeItem):
            self.scope_menu().popup(event.globalPos())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # Qt API
        """Draw the new connection or change a size."""
        if self._resizing is not None:
            self._resize_to(self.mapToScene(event.position().toPoint()))
            return
        if self._from is None or self._line is None:
            super().mouseMoveEvent(event)
            return
        pos = self.mapToScene(event.position().toPoint())
        target = self._port_under(pos, 16.0)
        start, out = self.scene_port(self._from)
        end, back = pos, QPointF(0, 0)
        if target is not None and target != self._from:
            end, back = self.scene_port(target)
        self._line.setPath(_curve(start, out, end, back))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # Qt API
        """Finish the connection or the change of a size."""
        if self._resizing is not None:
            self._resizing = None
            self.moved.emit()
            return
        if self._from is None:
            super().mouseReleaseEvent(event)
            now = self._all_places()
            if now != self._places:
                self._places = now
                self.moved.emit()
            return
        start, self._from = self._from, None
        if self._line is not None:
            self._scene.removeItem(self._line)
            self._line = None
        target = self._port_under(self.mapToScene(event.position().toPoint()), 16.0)
        if target is not None and target != start:
            self.connect_ports(start, target)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # Qt API
        """Delete removes, R flips."""
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove_selected()
        elif event.key() == Qt.Key.Key_R:
            self.flip_selected()
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # Qt API
        """Zoom."""
        factor = 1.0015 ** event.angleDelta().y()
        if 0.15 < self.transform().m11() * factor < 6:
            self.scale(factor, factor)


# --------------------------------------------------------------------------- the page
class KitView(QWidget):
    """Construction kit with palette, values, animation and evaluations.

    Args:
        path: JSON file the setup is stored in (``None`` = not stored).
        lab: Gives the start values for the templates.
    """

    def __init__(
        self,
        path: Path | None = None,
        lab: Callable[[], SimParams] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Create the page; it is simulated when it is shown."""
        super().__init__(parent)
        self.path = path
        self.lab = lab or (lambda: local_setup().params)
        self.result: BenchResult | None = None
        self.times: Array = np.zeros(1)
        self._place = 0.0
        """Place of the animation between the steps of the slider."""
        self.part_id: str | None = None
        self._running = self._dirty = False
        self._steady: int | None = None
        """Drive pulse from which on the light no longer changes."""
        self._stop_at: int | None = None
        """Drive pulse at which the run to the steady state ends."""
        self._history: list[str] = []
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        self._delay.setInterval(350)
        self._delay.timeout.connect(self.run)
        self._player = QTimer(self)
        self._player.setInterval(40)
        self._player.timeout.connect(self._advance)

        self.canvas = Canvas()
        self.canvas.edited.connect(self._edited)
        self.canvas.moved.connect(self._remember)
        self.canvas.describe = self._describe
        self.canvas.hovered.connect(self._hovered)
        self.magnifier = Magnifier(self.canvas.viewport())
        self.canvas.magnifier_open = self.magnifier.isVisible
        self._large = ""
        """Part in the magnifier."""
        self._linger = QTimer(self)
        self._linger.setSingleShot(True)
        self._linger.setInterval(400)
        self._linger.timeout.connect(self._open_magnifier)
        self.canvas.chosen.connect(self._select)
        self.canvas.model_chosen.connect(self.use_model)
        self.canvas.focus_chosen.connect(self.set_focus)
        self.canvas.reflection_chosen.connect(self._test_reflection)
        self.canvas.cables_chosen.connect(self._cables_chosen)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_right())
        split.setStretchFactor(1, 1)
        split.setSizes([330, 1100])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(split)
        for key, action in (("Ctrl+Z", self.undo), ("Ctrl+S", self._ask_save)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)
        self.set_bench(self._load())

    # ------------------------------------------------------------------ building
    def _build_left(self) -> QWidget:
        """Templates, palette and values."""
        self.templates = QComboBox()
        self._fill_templates()
        self.templates.activated.connect(self._template_chosen)
        set_tip(self.templates, "kit_template")
        top = QWidget()
        lay = QVBoxLayout(top)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.templates)
        row = QHBoxLayout()
        for text, tip, action in (
            ("Open ...", "kit_open", self._ask_open),
            ("Save as ...", "kit_save", self._ask_save),
            ("Undo", "kit_undo", self.undo),
        ):
            button = QPushButton(text)
            set_tip(button, tip)
            button.clicked.connect(action)
            row.addWidget(button)
        lay.addLayout(row)
        self.palette_box = palette = QGroupBox("Parts (click to add)")
        grid = QGridLayout(palette)
        grid.setSpacing(3)
        i = 0
        self.palette_buttons: dict[str, QPushButton] = {}
        for group, group_color in GROUP_COLORS.items():
            for key, kind in KINDS.items():
                if kind.group != group:
                    continue
                button = QPushButton(kind.title)
                button.setToolTip(f"<b>{kind.title}</b><p>{kind.tip}</p>")
                button.setStyleSheet(
                    f"text-align: left; padding: 3px 6px; border-left: 4px solid {group_color};"
                )
                button.clicked.connect(lambda _=False, k=key: self.canvas.add(k))
                grid.addWidget(button, i // 2, i % 2)
                self.palette_buttons[key] = button
                i += 1
        lay.addWidget(palette)
        self.own_box = QGroupBox("Devices and my parts")
        self.own_buttons: dict[str, QPushButton] = {}
        self.device_order = QComboBox()
        self.device_order.addItems(["Sorted by type", "Sorted by maker"])
        self.device_order.currentIndexChanged.connect(self._fill_devices)
        set_tip(self.device_order, "kit_devices")
        self.device_tree = QTreeWidget()
        self.device_tree.setHeaderHidden(True)
        self.device_tree.setMinimumHeight(150)
        self.device_tree.itemClicked.connect(self._device_clicked)
        box = QVBoxLayout(self.own_box)
        box.addWidget(self.device_order)
        box.addWidget(self.device_tree)
        self.own_grid = QGridLayout()
        self.own_grid.setSpacing(3)
        box.addLayout(self.own_grid)
        self._fill_devices()
        lay.addWidget(self.own_box)
        self._fill_own_parts()
        self.values_area = QScrollArea()
        self.values_area.setWidgetResizable(True)
        self.fields: dict[str, QWidget] = {}
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(top)
        split.addWidget(self.values_area)
        split.setStretchFactor(1, 1)
        self.left_tabs = QTabWidget()
        self.left_tabs.setMinimumWidth(320)
        self.left_tabs.addTab(self._build_generator(), "Function generator")
        self.left_tabs.addTab(split, "Parts")
        return self.left_tabs

    def _fill_own_parts(self) -> None:
        """Buttons of the parts saved by the user."""
        for button in self.own_buttons.values():
            self.own_grid.removeWidget(button)
            button.deleteLater()
        self.own_buttons = {}
        for i, (name, data) in enumerate(local.own_parts().items()):
            kind = KINDS[data["kind"]]
            button = QPushButton(name)
            button.setToolTip(f"<b>{html.escape(name)}</b><p>{kind.title}</p>")
            color = GROUP_COLORS[kind.group]
            button.setStyleSheet(
                f"text-align: left; padding: 3px 6px; border-left: 4px solid {color};"
            )
            button.clicked.connect(lambda _=False, n=name: self.add_own_part(n))
            button.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
            button.addAction("Delete from My parts", lambda n=name: self.forget_part(n))
            self.own_grid.addWidget(button, i // 2, i % 2)
            self.own_buttons[name] = button

    def _fill_devices(self, *_: object) -> None:
        """Known devices, sorted by type or maker."""
        self.device_tree.clear()
        by_maker = self.device_order.currentIndex() == 1
        rows = [(d, KINDS[d.kind].title, d.maker, d.kind) for d in DEVICES.values()]
        groups: dict[str, list[tuple[str, str, str, Device | None]]] = {}
        for d, title, maker, kind in rows:
            text = f"{d.short}  ({title})" if by_maker else d.name
            groups.setdefault(maker if by_maker else title, []).append((text, kind, d.name, d))
        for name in GENERATORS:
            group = name.split()[0] if by_maker else "Function generator"
            groups.setdefault(group, []).append((name, "", name, None))
        order = {kind.title: i for i, kind in enumerate(KINDS.values())}
        for group in sorted(groups, key=lambda g: (order.get(g, 99), g)):
            top = QTreeWidgetItem([group])
            self.device_tree.addTopLevelItem(top)
            for text, kind, name, device in groups[group]:
                item = QTreeWidgetItem([text])
                item.setData(0, Qt.ItemDataRole.UserRole, (kind, name))
                color = GROUP_COLORS[KINDS[kind].group] if kind else GeneratorItem.COLOR
                item.setForeground(0, QColor(color))
                item.setToolTip(0, f"<b>{name}</b><p>{device.note if device else ''}</p>")
                top.addChild(item)

    def _device_clicked(self, item: QTreeWidgetItem) -> None:
        """Add the device, or open and close a group."""
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data is None:
            item.setExpanded(not item.isExpanded())
            return
        self.add_device(data[1], data[0])

    def add_device(self, name: str, kind: str = "") -> None:
        """Put a known device on the bench, or name the function generator after it."""
        device = next(
            (d for d in DEVICES.values() if d.name == name and kind in ("", d.kind)), None
        )
        if device is not None:
            self.canvas.add(device.kind, name=name, **device.values)
            return
        self.bench.generator["name"] = name
        self._fill_generator()
        self._remember()
        if self.canvas.generator is not None:
            self.canvas.generator.update()
            self.canvas.scene().clearSelection()
            self.canvas.generator.setSelected(True)

    def use_model(self, part: Part, name: str) -> None:
        """Give a part the name and the values of a known device or an own part."""
        device = DEVICES.get((part.kind, name))
        own = local.own_parts().get(name)
        if own is not None and own["kind"] == part.kind:
            keep = ("length", "sections", "parts") if part.kind in FIBERS else ()
            values = {k: v for k, v in own["values"].items() if k not in keep}
        elif device is not None:
            values = device.values
        else:
            return
        item = self.canvas.items_of.get(part.id)
        if item is not None:
            item.prepareGeometryChange()
        part.name = name
        part.values.update(values)
        self.canvas.rewire_devices()
        self.canvas.update_wires(part.id)
        self.canvas.viewport().update()
        QTimer.singleShot(0, self._fill_values)  # the menu of the values may still be open
        self._edited()

    def _model_rows(self, form: QFormLayout, part: Part) -> None:
        """Choice of a known device for the selected part, with its source."""
        own = [n for n, d in local.own_parts().items() if d["kind"] == part.kind]
        known = devices_for(part.kind)
        if not own and not known:
            return
        combo = QComboBox()
        combo.addItem("Own values", "")
        if own:
            combo.insertSeparator(combo.count())
        for name in own:
            combo.addItem(f"{name} (my part)", name)
        maker = None
        for d in known:
            if d.maker != maker:
                combo.insertSeparator(combo.count())
                maker = d.maker
            combo.addItem(d.name, d.name)
        combo.setCurrentIndex(max(combo.findData(part.name), 0) if part.name else 0)
        combo.setMinimumContentsLength(12)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.activated.connect(
            lambda i: self.use_model(part, combo.itemData(i)) if combo.itemData(i) else None
        )
        set_tip(combo, "kit_model")
        form.addRow("Model", combo)
        self.model_choice = combo
        self.model_info = QLabel()
        self.model_info.setWordWrap(True)
        self.model_info.setOpenExternalLinks(True)
        form.addRow(self.model_info)
        self._show_model(part)

    def _show_model(self, part: Part) -> None:
        """Source of the values, and whether they were changed."""
        device = DEVICES.get((part.kind, part.name))
        if device is None or part.name in local.own_parts():
            self.model_info.hide()
            return
        text = html.escape(device.note)
        if any(part.values[k] != v for k, v in device.values.items()):
            text += " <b>Some values were changed by hand.</b>"
        if device.link:
            text += f' <a href="{html.escape(device.link)}">Data</a>'
        self.model_info.setText(text)
        self.model_info.show()

    def add_own_part(self, name: str) -> Part | None:
        """Put a saved part on the bench."""
        data = local.own_parts().get(name)
        if data is None:
            return None
        part = self.canvas.add(data["kind"], name=name, **data["values"])
        part.flipped = data["flipped"]
        self.canvas.items_of[part.id].resize(*data["size"])
        self._remember()
        return part

    def _ask_own_part(self, part: Part) -> None:
        name, ok = QInputDialog.getText(self, "Save the part", "Name:", text=part.title)
        if ok and name.strip():
            self.keep_part(part, name.strip())

    def keep_part(self, part: Part, name: str) -> bool:
        """Save a part with its values under a name."""
        data = {
            "kind": part.kind,
            "values": dict(part.values),
            "flipped": part.flipped,
            "size": [part.width, part.height],
        }
        return self._store_parts({**local.own_parts(), name: data})

    def forget_part(self, name: str) -> None:
        """Delete a saved part; parts on the bench stay."""
        self._store_parts({k: v for k, v in local.own_parts().items() if k != name})

    def _store_parts(self, parts: dict[str, dict[str, Any]]) -> bool:
        try:
            local.write_parts(parts)
        except OSError as exc:
            self.moment.setText(f"The parts cannot be saved: {exc}")
            return False
        QTimer.singleShot(0, self._fill_own_parts)  # the button may be handling its own menu
        return True

    def _fill_templates(self) -> None:
        """Own setups first, then the ones of the program."""
        self.templates.clear()
        self.templates.addItem("Start from a template ...", "")
        for path in local.own_setups():
            self.templates.addItem(path.stem, path)
        self.templates.insertSeparator(self.templates.count())
        for key, title in TEMPLATES.items():
            self.templates.addItem(title, key)

    def _build_generator(self) -> QWidget:
        """Panel of the function generator with its pulse and the BOA current."""
        self.knobs: dict[str, QWidget] = {}
        box = QWidget()
        lay = QVBoxLayout(box)
        self.knob_form = QFormLayout()
        lay.addLayout(self.knob_form)
        load = QPushButton("Load measured pulse ...")
        set_tip(load, "kit_load_pulse")
        load.clicked.connect(self._ask_pulse)
        lay.addWidget(load)
        self.gen_info = QLabel("")
        self.gen_info.setWordWrap(True)
        lay.addWidget(self.gen_info)
        self.wave_plot = make_plot("Time [ns]", "Level", "Pulse of the generator")
        self.current_plot = make_plot("Time [ns]", "Current [mA]", "Current through the BOA")
        self.current_plot.setXLink(self.wave_plot)
        for plot in (self.wave_plot, self.current_plot):
            plot.setMinimumHeight(130)
            lay.addWidget(plot, 1)
        return box

    def _fill_generator(self) -> None:
        """Input fields of the panel with the values of the setup."""
        while self.knob_form.rowCount():
            self.knob_form.removeRow(0)
        gen = self.bench.generator
        for p in GENERATOR:
            field = self._field(gen[p.key], p, lambda v, key=p.key: self._set_knob(key, v))
            field.setToolTip(p.tip or p.label)
            self.knob_form.addRow(p.label, field)
            self.knobs[p.key] = field
            if p.key == "mode":
                self.resonances = QComboBox()
                self.resonances.setMinimumContentsLength(12)
                self.resonances.activated.connect(self._resonance_chosen)
                set_tip(self.resonances, "kit_resonances")
                self.knob_form.addRow("Resonance of", self.resonances)
        self._fill_resonances()
        self._show_knobs()

    def _fill_resonances(self) -> None:
        """Resonance frequency of every grating (or other followed wavelength) with a loop."""
        r, gen = self.result, self.bench.generator
        self.resonances.clear()
        loops = {}
        for lam in r.lines if r is not None else ():
            loop = r.net.best_loop(float(lam))
            if loop is not None and abs(loop.wavelength_nm - lam) < 1e-6:
                loops[float(lam)] = loop
        self.resonances.addItem("Choose ..." if loops else "No closed loop", None)
        self.resonances.setEnabled(bool(loops))
        for lam, loop in loops.items():
            hertz = 1e9 * int(gen["harmonic"]) / loop.round_trip_ns
            self.resonances.addItem(f"{lam:.6g} nm: {hertz:.4f} Hz", lam)
        if gen["mode"] == "loop" and not gen["detune_ns"] and loops:
            near = min(loops, key=lambda x: abs(x - gen["resonant_nm"]))
            self.resonances.setCurrentIndex(self.resonances.findData(near))

    def _resonance_chosen(self, index: int) -> None:
        """Set the generator to the resonance of a grating."""
        lam = self.resonances.itemData(index)
        if lam is None:
            return
        gen = self.bench.generator
        gen.update(mode="loop", resonant_nm=lam, detune_ns=0.0)
        for key in ("mode", "resonant_nm", "detune_ns"):
            field = self.knobs[key]
            field.blockSignals(True)
            if isinstance(field, QComboBox):
                field.setCurrentIndex(field.findData(gen[key]))
            elif isinstance(field, QDoubleSpinBox):
                field.setValue(gen[key])
            field.blockSignals(False)
        self._show_knobs()
        self._edited()

    def _show_knobs(self) -> None:
        """Only the values that are used."""
        gen = self.bench.generator
        loop = gen["mode"] == "loop"
        for key, on in (
            ("resonant_nm", False),  # chosen in the list of the resonances
            ("harmonic", loop),
            ("detune_ns", loop),
            ("gap_ns", gen["count"] > 1),
            ("rise_ns", gen["shape"] == "edges"),
            ("fall_ns", gen["shape"] == "edges"),
            ("points", gen["shape"] == "measured"),
            ("pulse_ns", gen["shape"] != "measured"),
        ):
            self.knob_form.setRowVisible(self.knobs[key], on)

    def _ask_pulse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Measurement with scope traces", "", "Measurements (*.npz)"
        )
        if path:
            self.load_pulse(Path(path))

    def load_pulse(self, path: Path) -> bool:
        """Take the pulse shape from CH2 of a measurement."""
        try:
            points = read_driver_pulse(path)
        except (OSError, ValueError) as exc:
            self.moment.setText(f"{path.name}: {exc}")
            return False
        t, y = np.asarray(points).T
        self.bench.generator.update(
            shape="measured",
            points="; ".join(f"{a:.6g} {b:.5g}" for a, b in points),
            pulse_ns=max(round(pulse_width(t, y), 1), 0.5),
        )
        self._fill_generator()
        self._edited()
        return True

    def _set_knob(self, key: str, value: Any) -> None:
        gen = self.bench.generator
        if gen[key] == value:
            return
        gen[key] = value
        if key == "cable_m":
            self.canvas.rewire_devices()
        if self.canvas.generator is not None:
            self.canvas.generator.update()
        if key == "name":
            self._remember()
            return
        if key == "frequency_hz" and gen["mode"] == "loop":  # typed: leave the resonance
            gen["mode"] = "fixed"
            mode = self.knobs["mode"]
            assert isinstance(mode, QComboBox)
            mode.blockSignals(True)
            mode.setCurrentIndex(mode.findData("fixed"))
            mode.blockSignals(False)
        self._show_knobs()
        self._edited()

    def _build_right(self) -> QWidget:
        """Animation bar, canvas and evaluations."""
        self.play = QPushButton("▶ Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._toggle_play)
        self.speed = QComboBox()
        for name, n in SPEEDS:
            self.speed.addItem(name, n)
        self.speed.addItem("Pulse by pulse", 0.0)
        self.speed.setCurrentIndex(self.speed.findData(1.0))
        self.reset = QPushButton("Reset")
        self.reset.clicked.connect(self.restart)
        self.until = QPushButton("Until steady")
        self.until.clicked.connect(self.run_until_steady)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._draw_moment)
        self.jump = QComboBox()
        self.jump.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.jump.activated.connect(lambda i: self.go_to(float(self.jump.itemData(i))))
        self.shot = QSpinBox()
        self.shot.setRange(1, 1)
        self.shot.valueChanged.connect(self._shot_changed)
        self.log_scale = QCheckBox("dBm scale")
        self.log_scale.setChecked(True)
        self.log_scale.toggled.connect(self._draw_moment)
        fit = QPushButton("Show all")
        fit.clicked.connect(self.canvas.fit)
        for widget, tip in (
            (self.play, "play"),
            (self.speed, "kit_speed"),
            (self.reset, "restart"),
            (self.until, "kit_steady"),
            (self.slider, "slider"),
            (self.jump, "jump"),
            (self.shot, "kit_shot"),
            (self.log_scale, "log"),
            (fit, "kit_fit"),
        ):
            set_tip(widget, tip)
        bar = QHBoxLayout()
        bar.addWidget(self.play)
        bar.addWidget(self.speed)
        bar.addWidget(self.reset)
        bar.addWidget(self.until)
        bar.addWidget(self.slider, 1)
        bar.addWidget(QLabel("Go to:"))
        bar.addWidget(self.jump)
        bar.addWidget(QLabel("Pulse:"))
        bar.addWidget(self.shot)
        bar.addWidget(self.log_scale)
        bar.addWidget(fit)
        self.moment = QLabel("")
        self.moment.setStyleSheet("font-weight: bold;")
        self.track = CheckMenu("none (show all)")
        self.track.changed.connect(self._track_chosen)
        set_tip(self.track, "kit_track")
        self.track_to = QComboBox()
        self.track_to.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.track_to.addItem("round trip", None)
        self.track_to.currentIndexChanged.connect(self._way_chosen)
        set_tip(self.track_to, "kit_track_to")
        self.track_mark = QComboBox()
        for name in ("start", "middle", "end"):
            self.track_mark.addItem(f"{name} of the pulse", name)
        self.track_mark.setCurrentIndex(1)
        self.track_mark.currentIndexChanged.connect(self._way_chosen)
        set_tip(self.track_mark, "kit_track_mark")
        self.track_side = QComboBox()
        for name, share in SIDE_LIGHT:
            self.track_side.addItem(name, share)
        self.track_side.setCurrentIndex(self.track_side.findData(1e-8))
        self.track_side.currentIndexChanged.connect(self._way_chosen)
        set_tip(self.track_side, "kit_track_side")
        self.follower = Follower(self.canvas)
        self.canvas.moved.connect(self.follower.forget)
        self.canvas.moved.connect(self._draw_moment)
        second = QHBoxLayout()
        second.addWidget(QLabel("Follow wavelength:"))
        second.addWidget(self.track)
        self._track_boxes: list[QWidget] = []
        for label, box in (
            ("Way:", self.track_to),
            ("Mark:", self.track_mark),
            ("Reflections and branches:", self.track_side),
        ):
            text = QLabel(label)
            second.addWidget(text)
            second.addWidget(box)
            self._track_boxes += [text, box]
            text.hide()
            box.hide()
        second.addStretch(1)
        self.focus = QComboBox()
        self.focus.setMinimumContentsLength(14)
        self.focus.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.focus.addItem("none", "")
        self.focus.activated.connect(
            lambda i: self.set_focus(self.focus.itemData(i), self.focus_mode.currentData())
        )
        set_tip(self.focus, "kit_focus")
        self.focus_mode = QComboBox()
        for name, mode in FOCUS_MODES:
            self.focus_mode.addItem(name.split(",")[0], mode)
        self.focus_mode.currentIndexChanged.connect(self._drop_visits)
        self.focus_mode.hide()
        set_tip(self.focus_mode, "kit_focus_mode")
        self._visits: tuple[object, list[Visit]] = (None, [])
        second.addWidget(QLabel("Focus:"))
        second.addWidget(self.focus)
        second.addWidget(self.focus_mode)
        self.window_row = TimeWindow()
        self.window_row.moved.connect(self._show_moment)
        self.window_row.play.connect(self._play_window)
        self.every = QCheckBox("Reflect mode")
        self.every.toggled.connect(self._every_chosen)
        set_tip(self.every, "kit_every")
        self.shown = QComboBox()
        self.shown.addItem("time", False)
        self.shown.addItem("distance", True)
        self.shown.currentIndexChanged.connect(self._shown_chosen)
        set_tip(self.shown, "kit_shown")
        third = QHBoxLayout()
        third.addWidget(self.every)
        third.addWidget(QLabel("At the pulse:"))
        third.addWidget(self.shown)
        self.magnify = QCheckBox("Magnifier")
        self.magnify.setChecked(True)
        self.magnify.toggled.connect(lambda _on: self._hovered(""))
        set_tip(self.magnify, "kit_magnify")
        third.addWidget(self.magnify)
        third.addSpacing(16)
        third.addWidget(self.window_row, 1)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        self.canvas.message.connect(self.moment.setText)
        top = QWidget()
        lay = QVBoxLayout(top)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar)
        lay.addLayout(second)
        lay.addLayout(third)
        lay.addWidget(self.moment)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.notes)
        view = QSplitter(Qt.Orientation.Vertical)
        view.addWidget(top)
        view.addWidget(self._build_plots())
        view.setSizes([520, 330])
        return view

    def _build_plots(self) -> QWidget:
        # selected part: two plots with changing content
        self.zoom = Lanes("", "Distance from port a [m]")
        self.zoom.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.zoom_info = QLabel("")
        self.zoom_info.setWordWrap(True)
        self._centres: list[Any] = []
        """Marks of the pulse centres in the enlarged fiber."""
        self.follow = QComboBox()
        set_tip(self.follow, "kit_follow")
        self.follow.currentIndexChanged.connect(self._draw_moment)
        zoom = QWidget()
        lay = QVBoxLayout(zoom)
        lay.setContentsMargins(0, 0, 0, 0)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Follow in long fibers:"))
        row2.addWidget(self.follow)
        row2.addWidget(self.zoom_info, 1)
        lay.addLayout(row2)
        lay.addWidget(self.zoom.plot, 1)
        self.zoom_box = zoom
        self.time_plot = make_plot("Time after the drive pulse [ns]", "Power [mW]")
        self.second_plot = make_plot("", "")
        for plot in (self.time_plot, self.second_plot):
            plot.addLegend(offset=(-5, 5))
        self.time_plot.getAxis("left").enableAutoSIPrefix(False)
        self.pair = QSplitter(Qt.Orientation.Horizontal)
        self.pair.addWidget(self.time_plot)
        self.pair.addWidget(self.second_plot)
        self.boa_info = QLabel("")
        self.boa_info.setWordWrap(True)
        self.boa_info.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.boa_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        times = QScrollArea()
        times.setWidgetResizable(True)
        times.setWidget(self.boa_info)
        set_tip(times, "kit_boa_times")
        self.pair.addWidget(times)
        self.pair.setSizes([400, 400, 300])
        self.part_hint = QLabel(
            "Select a fiber, a grating, a mirror or a BOA to see its light here."
        )
        self.part_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        part = QWidget()
        lay = QVBoxLayout(part)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in (self.zoom_box, self.pair, self.part_hint):
            lay.addWidget(w, 1)
        self.osa_choice = ChoiceTabs()
        set_tip(self.osa_choice, "kit_osa_tabs")
        self.osa_choice.currentChanged.connect(self._draw_osa)
        self.osa_go = QPushButton("Go to the pulse")
        self.osa_go.clicked.connect(self._osa_jump)
        set_tip(self.osa_go, "kit_osa_go")
        self.osa_info = QLabel("")
        self.osa_now = make_plot("Wavelength [nm]", "Level [dBm]", "Arriving at this moment")
        self.osa_mean = make_plot("Wavelength [nm]", "Level [dBm]", "Averaged, as on a real OSA")
        self.osa_mean.setXLink(self.osa_now)
        self.osa_box = QWidget()
        lay = QVBoxLayout(self.osa_box)
        lay.setContentsMargins(0, 0, 0, 0)
        row3 = QHBoxLayout()
        self.osa_floor = QSpinBox()
        self.osa_floor.setRange(-150, -20)
        self.osa_floor.setSingleStep(10)
        self.osa_floor.setValue(-120)
        self.osa_floor.setSuffix(" dBm")
        self.osa_floor.valueChanged.connect(self._draw_osa)
        self.osa_floor.valueChanged.connect(lambda _v: self._draw_side())
        set_tip(self.osa_floor, "kit_osa_floor")
        row3.addWidget(self.osa_go)
        row3.addWidget(QLabel("Show from:"))
        row3.addWidget(self.osa_floor)
        self.osa_keep = QPushButton("Snapshot of the average")
        self.osa_keep.clicked.connect(self._keep_osa)
        set_tip(self.osa_keep, "osa_snapshot")
        row3.addWidget(self.osa_keep)
        row3.addWidget(self.osa_info, 1)
        lay.addWidget(self.osa_choice)
        lay.addLayout(row3)
        both = QSplitter(Qt.Orientation.Horizontal)
        both.addWidget(self.osa_now)
        both.addWidget(self.osa_mean)
        self.osa_mean.addLegend(offset=(-5, 5))
        path = self.path.with_name("osa_snapshots.json") if self.path is not None else None
        self.snapshots = SnapshotList(path)
        self.snapshots.changed.connect(self._draw_osa)
        self.snapshots.changed.connect(lambda: self._draw_side())
        both.addWidget(self.snapshots)
        both.setSizes([500, 500, 200])
        lay.addWidget(both, 1)
        self._osa_data: dict[str, tuple[Array, Array, float, float]] = {}
        self._osa_average: dict[str, tuple[list[tuple[float, float, str]], str]] = {}
        self._osa_range = (0.0, 0.0)
        self._build_photodiode()
        self._build_loss()
        self.build_plot = make_plot("Drive pulse", "Pulse energy after the BOA [pJ]")
        self.build_plot.setLogMode(y=True)
        self.build_plot.addLegend(offset=(-5, 5))
        self.loops = QTableWidget(0, 5)
        self.loops.setHorizontalHeaderLabels(
            ["Wavelength", "Round trip", "Resonance (N = 1)", "Loss per round trip", "BOA passes"]
        )
        self.loops.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.loops.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.loops.verticalHeader().setVisible(False)
        set_tip(self.loops, "kit_loops")
        self.plots = QTabWidget()
        self.plots.addTab(part, "Selected part")
        self.power_page = PowerPage()
        self.plots.addTab(self.power_page, "Pulse power")
        self.plots.currentChanged.connect(self._draw_powers)
        self.plots.addTab(self.pd_box, "Photodiode")
        self.side_osa = QComboBox()
        self.side_osa.currentIndexChanged.connect(self._draw_side)
        self.side_mode = QComboBox()
        self.side_mode.addItem("This moment", False)
        self.side_mode.addItem("Average", True)
        self.side_mode.activated.connect(self._side_mode_chosen)
        set_tip(self.side_mode, "osa_side")
        self.side_plot = make_plot("Wavelength [nm]", "Level [dBm]")
        self.side_box = QWidget()
        lay = QVBoxLayout(self.side_box)
        lay.setContentsMargins(0, 0, 0, 0)
        row4 = QHBoxLayout()
        row4.addWidget(self.side_osa, 1)
        row4.addWidget(self.side_mode)
        lay.addLayout(row4)
        lay.addWidget(self.side_plot, 1)
        self.scope = ScopePage(self.side_box)
        self.scope.beside.toggled.connect(self._draw_side)
        self.scope.channels_changed.connect(self._channels_changed)
        self.canvas.channel_switched.connect(self.scope.show_channel)
        self.plots.addTab(self.scope, "Oscilloscope")
        self.plots.addTab(self.osa_box, "OSA")
        self.measure = MeasurePage(lambda: self.bench, line_colors)
        self.measure.use_frequency.connect(self._use_frequency)
        self.plots.addTab(self.measure, "Simulate measurement")
        self.place_page = PlacePage()
        self.plots.addTab(self.place_page, "Along the fiber")
        self.plots.addTab(self.loss_box, "Fiber loss")
        self.plots.addTab(self.build_plot, "Build-up")
        self.plots.addTab(self.loops, "Round trips")
        self.reflections = QTableWidget(0, 6)
        self.reflections.setHorizontalHeaderLabels(
            ["Wavelength", "Leaves the way at", "Peak there", "Runs with the main pulse in"]
            + ["Distance to the main pulse", "At the same place"]
        )
        self.reflections.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        head = self.reflections.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.reflections.verticalHeader().setVisible(False)
        self.reflections.cellDoubleClicked.connect(self._go_to_meeting)
        self._meetings: tuple[object, list[Meeting]] = (None, [])
        set_tip(self.reflections, "kit_reflections")
        self.plots.addTab(self.reflections, "Reflections")
        self.plots.currentChanged.connect(self._draw_reflections)
        self.plots.currentChanged.connect(self._draw_moment)
        return self.plots

    def _build_photodiode(self) -> None:
        """Page "Photodiode": the pulse of now and the pulses before it."""
        self.pd_choice = ChoiceTabs()
        set_tip(self.pd_choice, "kit_pd_tabs")
        self.pd_choice.currentChanged.connect(self._draw_photodiode)
        self.pd_go = QPushButton("Go to the pulse")
        self.pd_go.clicked.connect(self._pd_jump)
        set_tip(self.pd_go, "kit_pd_go")
        self.pd_count = QComboBox()
        self.pd_count.addItem("1 pulse", 1)
        for n in (*range(2, 11), 20, 40):
            self.pd_count.addItem(f"{n} pulses", n)
        self.pd_count.currentIndexChanged.connect(self._draw_photodiode)
        set_tip(self.pd_count, "kit_pd_count")
        self.pd_gaps = QCheckBox("Cut out the gaps")
        self.pd_gaps.setChecked(True)
        self.pd_gaps.setEnabled(False)
        self.pd_gaps.toggled.connect(self._draw_photodiode)
        set_tip(self.pd_gaps, "kit_pd_gaps")
        self.pd_layers = QComboBox()
        for name, mode in MODES:
            self.pd_layers.addItem(name, mode)
        self.pd_layers.currentIndexChanged.connect(self._draw_photodiode)
        set_tip(self.pd_layers, "kit_pd_layers")
        self.pd_info = QLabel("")
        self.pd_now = make_plot("Time after the drive pulse [ns]", "Power [mW]", "This pulse")
        self.pd_all = make_plot("Time after the drive pulse [ns]", "Power [mW]", "Build-up")
        self.pd_all.setXLink(self.pd_now)
        for plot in (self.pd_now, self.pd_all):
            plot.addLegend(offset=(-5, 5))
            plot.getAxis("left").enableAutoSIPrefix(False)
        self.pd_line = pg.InfiniteLine(0, angle=90, pen=pen("#d55e00", 1.6))
        self.pd_box = QWidget()
        lay = QVBoxLayout(self.pd_box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.pd_choice)
        row = QHBoxLayout()
        row.addWidget(self.pd_go)
        row.addWidget(QLabel("Show:"))
        row.addWidget(self.pd_count)
        row.addWidget(self.pd_gaps)
        row.addWidget(self.pd_layers)
        row.addWidget(self.pd_info, 1)
        lay.addLayout(row)
        both = QSplitter(Qt.Orientation.Horizontal)
        both.addWidget(self.pd_now)
        both.addWidget(self.pd_all)
        both.setSizes([500, 500])
        lay.addWidget(both, 1)
        self._pd_data: dict[str, tuple[Array, Array, float]] = {}
        self._drive: tuple[Array, Array] = (np.array([0.0, 1.0]), np.zeros(2))
        """Drive pulse as the oscilloscope sees it."""
        self._pd_pieces: list[tuple[float, float, float]] = []
        """Several pulses: start and end after the first drive pulse and place in the plot [ns]."""
        self._pd_unit = 1.0
        self._pd_first = 0

    def _build_loss(self) -> None:
        """Page "Fiber loss": loss along the selected fiber and the OTDR trace."""
        self.otdr: dict[str, OtdrTrace] = {}
        """Measurements loaded since the start, per spool (only for the plot)."""
        self.loss_plot = make_plot("Distance from port a [km]", "Level [dB]")
        self.loss_plot.addLegend(offset=(-5, 5))
        self.loss_info = QLabel("Select a fiber to see its loss.")
        self.loss_info.setWordWrap(True)
        self.loss_box = QWidget()
        lay = QVBoxLayout(self.loss_box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.loss_info)
        lay.addWidget(self.loss_plot, 1)

    # ------------------------------------------------------------------ setup
    @property
    def bench(self) -> Bench:
        """The setup on the canvas."""
        return self.canvas.bench

    def set_bench(self, bench: Bench) -> None:
        """Show and simulate another setup."""
        self.canvas.set_bench(bench)
        self._fill_generator()
        self.result = None
        self._remember()
        self._changed()

    def use_template(self, name: str) -> None:
        """Start from a template with the start values."""
        try:
            params = self.lab()
        except ValueError:
            params = local_setup().params
        self.set_bench(template(name, params))

    def _template_chosen(self, index: int) -> None:
        chosen = self.templates.itemData(index)
        self.templates.setCurrentIndex(0)
        if isinstance(chosen, Path):
            self.open_file(chosen)
        elif chosen:
            self.use_template(str(chosen))

    def _snapshot(self) -> str:
        return json.dumps(self.bench.to_dict())

    def _remember(self) -> None:
        """Keep the state for undo."""
        now = self._snapshot()
        if not self._history or self._history[-1] != now:
            self._history = [*self._history[-99:], now]

    def undo(self) -> None:
        """Go back one step."""
        if len(self._history) < 2:
            self.moment.setText("Nothing to undo")
            return
        self._history.pop()
        bench = Bench.from_dict(json.loads(self._history[-1]))
        self.canvas.set_bench(bench, fit=False)
        self._fill_generator()
        self._changed()

    def _edited(self) -> None:
        self._remember()
        self._changed()

    def _ask_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a setup", str(local.SETUPS), "Setups (*.json)"
        )
        if path:
            self.open_file(Path(path))

    def open_file(self, path: Path) -> bool:
        """Read a setup from a file."""
        try:
            bench = Bench.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            self.moment.setText(f"Cannot be opened: {exc}")
            return False
        self.set_bench(bench)
        return True

    def _ask_save(self) -> None:
        try:
            local.SETUPS.mkdir(exist_ok=True)
        except OSError as exc:
            log.warning("The folder for own setups cannot be made: %s", exc)
        start = str(local.SETUPS / "My setup.json")
        path, _ = QFileDialog.getSaveFileName(self, "Save the setup", start, "Setups (*.json)")
        if path and self.save_file(Path(path)):
            self._fill_templates()

    def save_file(self, path: Path) -> bool:
        """Write the setup to a file."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.bench.to_dict(), indent=1), encoding="utf-8")
        except OSError as exc:
            self.moment.setText(f"Cannot be saved: {exc}")
            return False
        return True

    def _load(self) -> Bench:
        if self.path is not None and self.path.exists():
            try:
                return Bench.from_dict(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                log.warning("The stored setup cannot be read: %s", exc)
        return template("linear_fbg", local_setup().params)

    def save(self) -> None:
        """Store the setup for the next start."""
        if self.path is not None:
            self.save_file(self.path)

    # ------------------------------------------------------------------ values of a part
    def _select(self, part_id: object) -> None:
        if part_id == "generator":
            self.left_tabs.setCurrentIndex(0)
            part_id = None
        if part_id == "scope":
            self.plots.setCurrentWidget(self.scope)
            part_id = None
        self.part_id = part_id if isinstance(part_id, str) else None
        self._fill_values()
        if self.part_id is not None:
            self.left_tabs.setCurrentIndex(1)
            kind = self.bench.parts[self.part_id].kind
            self.place_page.select(self.part_id)
            self.power_page.select(self.part_id)
            pages = {"osa": (self.osa_choice, self.osa_box)}
            pages["photodiode"] = (self.pd_choice, self.pd_box)
            if kind in pages:
                choice, page = pages[kind]
                choice.setCurrentIndex(choice.find(self.part_id))
                self.plots.setCurrentWidget(page)
            elif self.plots.currentWidget() in (self.osa_box, self.pd_box) or (
                kind not in FIBERS and self.plots.currentWidget() is self.loss_box
            ):
                self.plots.setCurrentIndex(0)
        self._draw_part()

    def _fill_values(self) -> None:
        """Form with the values of the selected part."""
        self.fields = {}
        box = QWidget()
        form = QFormLayout(box)
        part = self.bench.parts.get(self.part_id or "")
        if part is None:
            text = QLabel(
                "<b>How it works</b><p>Click a part above to add it. Drag from port to port to "
                "connect them. Click a part to change its values.</p><p>The red cross "
                "or a right click removes a part, the corner below it changes its size. R swaps "
                "left and right, the mouse wheel zooms, dragging the background moves the view, "
                "dragging with Shift selects several parts, Ctrl+Z goes back.</p><p>The function "
                "generator drives every BOA and laser source.</p>"
            )
            text.setWordWrap(True)
            form.addRow(text)
            self.values_area.setWidget(box)
            return
        kind = KINDS[part.kind]
        title = QLabel(f"<b>{kind.title}</b><br>{kind.tip}")
        title.setWordWrap(True)
        form.addRow(title)
        name = QLineEdit(part.name)
        name.setPlaceholderText(kind.title)
        name.editingFinished.connect(lambda: self._rename(part, name.text()))
        form.addRow("Name", name)
        self._model_rows(form, part)
        if part.kind == "spool":
            self._spool_rows(form, part)
        for p in kind.params:
            field = self._field(
                part.values[p.key], p, lambda v, key=p.key: self._set_value(part, key, v)
            )
            tip = p.tip or p.label
            field.setToolTip(tip)
            form.addRow(p.label, field)
            form.labelForField(field).setToolTip(tip)
            self.fields[p.key] = field
        row = QHBoxLayout()
        for text_, action in (
            ("Swap sides (R)", self.canvas.flip_selected),
            ("Delete", self.canvas.remove_selected),
        ):
            button = QPushButton(text_)
            button.clicked.connect(action)
            row.addWidget(button)
        form.addRow(row)
        own = QPushButton("Save as own part ...")
        set_tip(own, "kit_own_part")
        own.clicked.connect(lambda: self._ask_own_part(part))
        form.addRow(own)
        self._form = form
        self._show_rows(part)
        self.values_area.setWidget(box)

    def _spool_rows(self, form: QFormLayout, part: Part) -> None:
        """Length, reels and OTDR measurement of a line."""
        length = QDoubleSpinBox()
        length.setRange(0.001, 500)
        length.setDecimals(4)
        length.setSuffix(" km")
        length.setKeyboardTracking(False)
        length.setValue(part.length_m / 1000)
        length.valueChanged.connect(lambda km: self.set_length(part, km))
        set_tip(length, "kit_length")
        form.addRow("Length", length)
        self.length_field = length
        ready = QComboBox()
        ready.addItem("Choose a ready line ...", None)
        for line in local_setup().lines:
            ready.addItem(line[0], line)
        ready.activated.connect(lambda i: self._use_line(part, ready.itemData(i)))
        set_tip(ready, "kit_ready")
        form.addRow(ready)
        form.addRow(self._reel_table(part))
        load = QPushButton("Take the line from an OTDR file ...")
        set_tip(load, "kit_otdr")
        load.clicked.connect(lambda: self._ask_otdr(part))
        form.addRow(load)

    def set_length(self, part: Part, km: float) -> None:
        """Make a line longer or shorter; all reels change by the same factor."""
        try:
            reels = reels_of(part)
        except ValueError:
            return
        factor = km / sum(x.km for x in reels)
        self._set_reels(part, [replace(x, km=x.km * factor) for x in reels])

    def _reel_table(self, part: Part) -> QWidget:
        """Reels of a line: length, attenuation and the connector behind each."""
        try:
            reels = reels_of(part)
        except ValueError:
            return QLabel("The measured sections cannot be read.")
        table = QTableWidget(len(reels), 3)
        table.setHorizontalHeaderLabels(["Reel [km]", "dB/km", "Connector [dB]"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for i, reel in enumerate(reels):
            for j, x in enumerate((reel.km, reel.db_km, reel.end_db)):
                table.setItem(i, j, QTableWidgetItem(f"{x:.6g}"))
        table.setFixedHeight(28 + 26 * min(len(reels), 6) + 4)
        table.verticalHeader().setDefaultSectionSize(26)
        table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        set_tip(table, "kit_reels")

        def changed(item: QTableWidgetItem) -> None:
            i, j = item.row(), item.column()
            try:
                x = float(item.text().replace(",", "."))
            except ValueError:
                x = -1.0
            if x < 0 or (j == 0 and x == 0):
                self.moment.setText("A reel needs positive numbers")
            else:
                old = reels[i]
                reels[i] = replace(old, **{("km", "db_km", "end_db")[j]: x})
            self._set_reels(part, reels)

        table.itemChanged.connect(changed)
        add, remove = QPushButton("Add reel"), QPushButton("Remove reel")
        set_tip(add, "kit_reels")
        remove.setEnabled(len(reels) > 1)

        def more() -> None:
            add_reel(part)
            self._set_reels(part, reels_of(part))

        def less() -> None:
            row = table.currentRow() if table.currentRow() >= 0 else len(reels) - 1
            left = [r for i, r in enumerate(reels) if i != row]
            left[-1] = replace(left[-1], end_db=0.0)
            self._set_reels(part, left)

        add.clicked.connect(more)
        remove.clicked.connect(less)
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(table)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(remove)
        lay.addLayout(row)
        box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return box

    def _set_reels(self, part: Part, reels: list[Section]) -> None:
        part.values["sections"] = reels_text(reels)
        self.canvas.viewport().update()
        self._draw_loss()
        self._edited()
        QTimer.singleShot(0, self._refill)  # not while the table still handles its own event

    def _refill(self) -> None:
        """Form of the selected part with its new values."""
        if self.part_id in self.bench.parts:
            self._fill_values()

    def _field(self, value: Any, p: Param, change: Callable[[Any], None]) -> QWidget:
        """Input for one value; ``change`` gets the new one."""
        if p.choices:
            combo = QComboBox()
            for key, text in p.choices:
                combo.addItem(text, key)
            combo.setCurrentIndex(combo.findData(value))
            combo.currentIndexChanged.connect(lambda _i: change(combo.currentData()))
            combo.setMinimumContentsLength(12)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            return combo
        if isinstance(p.default, str):
            edit = QLineEdit(value)
            edit.editingFinished.connect(lambda: change(edit.text()))
            return edit
        spin: QSpinBox | QDoubleSpinBox
        if isinstance(p.default, int):
            spin = QSpinBox()
            spin.setRange(int(p.low), int(p.high))
            spin.setSingleStep(int(p.step))
        else:
            spin = QDoubleSpinBox()
            spin.setDecimals(p.decimals)
            spin.setRange(p.low, p.high)
            spin.setSingleStep(p.step)
        spin.setKeyboardTracking(False)
        if p.unit:
            spin.setSuffix(" " + p.unit)
        spin.setValue(value)
        spin.valueChanged.connect(change)
        return spin

    def _show_rows(self, part: Part) -> None:
        """Values of the glass only if they are not given by the fiber type."""
        if "glass" in part.values:
            for key in GLASS_KEYS:
                self._form.setRowVisible(self.fields[key], part.values["glass"] == "own")
        if part.kind == "spool":
            for key in ("length", "parts", "splice_db", "sections", "attenuation_db_km"):
                self._form.setRowVisible(self.fields[key], False)

    def _set_value(self, part: Part, key: str, value: Any) -> None:
        if part.values.get(key) == value:
            return
        item = self.canvas.items_of.get(part.id)
        if item is not None:
            item.prepareGeometryChange()  # a fiber of a BOA or mirror appears or disappears
        if key == "glass" and value == "own":  # start from the values of the type before
            for k in GLASS_KEYS:
                part.values[k] = part[k]
                field = self.fields[k]
                assert isinstance(field, QDoubleSpinBox)
                field.blockSignals(True)
                field.setValue(part.values[k])
                field.blockSignals(False)
        part.values[key] = value
        if key == "coax_m":
            self.canvas.rewire_devices()
        self._show_rows(part)
        if (part.kind, part.name) in DEVICES:
            self._show_model(part)
        if item is not None:
            item.update()
            self.canvas.update_wires(part.id)
        self._edited()

    def _rename(self, part: Part, text: str) -> None:
        if part.name != text.strip():
            part.name = text.strip()
            self.canvas.viewport().update()
            self._edited()

    def _use_line(self, part: Part, line: Any) -> None:
        if line is not None:
            part.values.update(length=line[1], parts=line[2], splice_db=line[3], sections="")
            self.otdr.pop(part.id, None)
            self._fill_values()
            self.canvas.viewport().update()
            self._edited()

    def _ask_otdr(self, part: Part) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "OTDR measurement", "", "OTDR (*.sor *.SOR *.csv *.txt);;All files (*)"
        )
        if path:
            self.load_otdr(part.id, Path(path))

    def load_otdr(self, part_id: str, path: Path) -> bool:
        """Use a measured line for a spool."""
        part = self.bench.parts[part_id]
        try:
            trace = read_otdr(path)
        except (OSError, ValueError) as exc:
            self.moment.setText(f"{path.name}: {exc}")
            return False
        self.otdr[part_id] = trace
        part.values["sections"] = sections_text(trace, float(part["n_g"]))
        self._fill_values()
        self.canvas.viewport().update()
        self.plots.setCurrentWidget(self.loss_box)
        self._draw_loss()
        self._edited()
        return True

    def _draw_loss(self) -> None:
        """Loss along the selected fiber."""
        self.loss_plot.clear()
        part = self.bench.parts.get(self.part_id or "")
        if part is None or part.kind not in FIBERS:
            self.loss_info.setText("Select a fiber to see its loss.")
            return
        try:
            x, y = part.loss_curve()
        except ValueError as exc:
            self.loss_info.setText(str(exc))
            return
        text = f"{part.title}: {x[-1] / 1e3:.4f} km, {y[-1]:.2f} dB"
        trace = self.otdr.get(part.id)
        if trace is not None:
            factor = trace.n_g / float(part["n_g"]) if trace.n_g else 1.0
            km = trace.km * factor
            inside = (km > 0.1 * x[-1] / 1e3) & (km < 0.2 * x[-1] / 1e3)
            shift = float(np.median(trace.level_db[inside] + np.interp(km[inside] * 1e3, x, y)))
            keep = km < 1.15 * x[-1] / 1e3
            self.loss_plot.plot(
                km[keep], trace.level_db[keep] - shift, pen=pen("#9a9a9a", 1.0), name="OTDR"
            )
            source = "event table of the instrument" if trace.from_table else "steps in the trace"
            text += f". {len(trace.sections)} sections from the {source}"
            if trace.wavelength_nm:
                text += f", measured at {trace.wavelength_nm:g} nm"
            if trace.n_g:
                text += f". Length for the group index {float(part['n_g']):g}, same travel time"
        self.loss_plot.plot(x / 1e3, -y, pen=pen(SERIES_COLORS[1], 2.0), name="simulation")
        self.loss_plot.setYRange(-float(y[-1]) - 3, 2)
        self.loss_plot.setXRange(0, max(1.1 * x[-1] / 1e3, 1e-3))
        self.loss_info.setText(text + ".")

    # ------------------------------------------------------------------ simulating
    def _changed(self) -> None:
        self._dirty = True
        if self.isVisible():
            self._delay.start()

    def showEvent(self, event: QShowEvent) -> None:  # Qt API
        """Simulate when the page becomes visible and something changed."""
        super().showEvent(event)
        if self._dirty:
            self._delay.start()
        QTimer.singleShot(0, self.canvas.fit)

    def hideEvent(self, event: QHideEvent) -> None:  # Qt API
        """Stop the animation."""
        self.play.setChecked(False)
        super().hideEvent(event)

    def run(self) -> None:
        """Simulate the setup in a worker thread."""
        if self._running:
            return  # starts again when the running one is ready
        self._dirty = False
        self._running = True
        bench = Bench.from_dict(self.bench.to_dict())
        self.moment.setText("Simulating ...")
        run_async(lambda: run_bench(bench), self._done, self._failed)

    def run_until_steady(self) -> None:
        """Simulate until the spectrum no longer changes and play it pulse by pulse."""
        if self._running:
            return
        self.play.setChecked(False)
        self._delay.stop()
        self._dirty = False
        self._running = True
        self.until.setEnabled(False)
        bench = Bench.from_dict(self.bench.to_dict())
        self.moment.setText("Simulating until the light is steady ...")
        run_async(lambda: run_until_steady(bench), self._steady_done, self._failed)

    def _steady_done(self, r: BenchResult) -> None:
        if not self._finished():
            return
        rounds = r.net.bench.generator["rounds"]
        if rounds != self.bench.generator["rounds"]:
            self.bench.generator["rounds"] = rounds
            self._fill_generator()
            self._remember()
        self.show_result(r)
        self.restart()
        if self._pd_data and not self.canvas.focus:
            best = self.pd_choice.value()
            data = self._pd_data.get(best) or next(iter(self._pd_data.values()))
            self.go_to(data[2] % r.period_ns)
        if not self.canvas.focus:
            self.speed.setCurrentIndex(self.speed.findData(0.0))
        self._stop_at = self._steady or r.shots
        self.play.setChecked(True)

    def _finished(self) -> bool:
        self._running = False
        self.until.setEnabled(True)
        if self._dirty:
            self.run()
            return False
        return True

    def _failed(self, exc: BaseException, trace: str) -> None:
        if not self._finished():
            return
        self.play.setChecked(False)
        self.result = None
        self._clear_light()
        self.moment.setText("")
        if not isinstance(exc, ValueError):
            log.error("Simulation failed: %s", trace)
        self.notes.setText(f"<b>Not possible yet:</b> {exc}")
        self._draw_part()

    def _done(self, r: BenchResult) -> None:
        if self._finished():
            self.show_result(r)

    def _clear_light(self) -> None:
        for item in self.canvas.items_of.values():
            item.light, item.dots, item.on, item.picture = {}, [], 0.0, []
            item.level_text = ""
            item.trace = None
            item.update()

    def show_result(self, r: BenchResult) -> None:
        """Show a finished simulation."""
        first = self.result is None
        last = first or self.shot.value() == self.shot.maximum()
        keep = self.slider.value() / max(self.slider.maximum(), 1)
        self.result = r
        self._steady = r.steady_from()
        self._fill_side()
        self._fill_focus()
        self.canvas.lines = [float(x) for x in r.lines]
        self.canvas.shifts = {
            p.id: p.shift_nm for p in r.net.bench.parts.values() if p.kind in GRATINGS
        }
        self.canvas.set_colors(line_colors(r.lines))
        self.times, marks = r.timeline()
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.times.size - 1)
        self.slider.setValue(0 if first else round(keep * (self.times.size - 1)))
        self.slider.blockSignals(False)
        self.shot.blockSignals(True)
        self.shot.setRange(1, r.shots)
        if last:
            self.shot.setValue(r.shots)
        self.shot.blockSignals(False)
        self.jump.clear()
        for name, t in marks:
            self.jump.addItem(name, t)
        self.follow.blockSignals(True)
        chosen = self.follow.currentText()
        self.follow.clear()
        self.follow.addItem("strongest pulse", None)
        for k, lam in enumerate(r.lines):
            self.follow.addItem(f"{lam:.6g} nm", k)
        self.follow.setCurrentIndex(max(self.follow.findText(chosen), 0))
        self.follow.blockSignals(False)
        self._fill_track(r)
        warning = kerr_warning(r)
        shown = [f"<b>{html.escape(warning)}</b>"] if warning else []
        self.notes.setText(" ".join([*shown, *(html.escape(x) for x in r.net.notes)]))
        names = _unique_names([p for p in r.net.bench.parts.values() if p.kind in DETECTORS])
        for kind, box in (("osa", self.osa_choice), ("photodiode", self.pd_choice)):
            box.blockSignals(True)
            shown = box.value()
            box.clear()
            for p in r.net.bench.parts.values():
                if p.kind == kind:
                    box.add_item(names[p.id], p.id)
            box.setCurrentIndex(max(box.find(shown), 0))
            box.blockSignals(False)
        self.measure.set_reflectors(reflectors(self.bench))
        self.measure.set_detectors(
            [
                (p.id, names[p.id])
                for kind in ("osa", "photodiode")
                for p in r.net.bench.parts.values()
                if p.kind == kind
            ]
        )
        self._draw_generator()
        self._draw_loops()
        self._shot_changed()

    # ------------------------------------------------------------------ evaluations
    def _describe(self, part_id: str, port: str | None) -> str:
        """Tooltip: power at a port, or the losses inside a part."""
        r, part = self.result, self.bench.parts.get(part_id)
        if r is None or part is None or part_id not in r.net.bench.parts:
            return ""
        shot = min(self.shot.value(), r.shots) - 1
        colors = [*line_colors(r.lines)]
        names = self._names()
        kind = KINDS[part.kind]
        if port is not None:
            into, out = port_power(r, (part_id, port), shot)
            text = f"<b>{html.escape(part.title)}, port {port}</b>, drive pulse {shot + 1}"
            for title, x in (("Out of the part", out), ("Into the part", into)):
                if x is None or not x.energy_j.any():
                    continue
                rows = []
                mean = x.energy_j / (r.period_ns * 1e-9)
                for name, color, peak, power in zip(names, colors, x.peak_w, mean, strict=True):
                    if power > 0:
                        rows.append(
                            _row(name, color, power_text(peak), power_text(power), dbm_text(power))
                        )
                total = float(mean.sum())
                rows.append(
                    _row("together", "", power_text(x.whole_w), power_text(total), dbm_text(total))
                )
                head = "<tr><td></td><td>peak</td><td>mean</td><td></td></tr>"
                text += f"<p>{title}</p><table cellspacing='4'>{head}{''.join(rows)}</table>"
            if text.endswith(f"pulse {shot + 1}"):
                text += "<p>No light here</p>"
            return text + "<p>Simulated, not measured</p>"
        text = f"<b>{html.escape(part.title)}</b><p>{kind.tip}</p>"
        ways = [w for w in part_ways(r, part_id, shot) if np.isfinite(w.loss_db).any()]
        if ways:
            head = "".join(f"<td>{w.entrance} → {w.exit}</td>" for w in ways)
            rows = []
            for k, (name, color) in enumerate(zip(names, colors, strict=True)):
                cells = [
                    f"{w.loss_db[k]:.2f} dB"
                    if w.loss_db[k] < 100
                    else "blocked"
                    if np.isfinite(w.loss_db[k])
                    else "no light"
                    for w in ways
                ]
                rows.append(_row(name, color, *cells))
            text += (
                f"<p>Loss in this part</p><table cellspacing='4'><tr><td></td>{head}</tr>"
                f"{''.join(rows)}</table>"
            )
        elif part.kind == "boa":
            into = [port_power(r, (part_id, p), shot) for p in part_ports(r, part_id)]
            gain = [float(x[1].energy_j.sum()) for x in into if x[1] is not None]
            text += "<p>Pulse energy out of port a and b: "
            text += " and ".join(f"{x * 1e12:.3g} pJ" for x in gain) + "</p>"
        return text + "<p>The power is shown at the ports.</p>"

    def _names(self) -> list[str]:
        assert self.result is not None
        rest = "other light" if self.result.net.broad else "other ASE"
        return [*(f"{x:.6g} nm" for x in self.result.lines), rest]

    def _color_wires(self) -> None:
        """Every connection in the colour of the wavelength with the most light in it."""
        r = self.result
        shot = self.shot.value() - 1
        crossings = self._crossings()
        for w in self.canvas.wire_items:
            w.color = GROUP_COLORS["Fiber"]
            if r is not None and all(p[0] in r.net.bench.parts for p in (w.a, w.b)):
                energy = r.merge(connection_energy(r, w.a, w.b, shot)[:, None])[:, 0]
                if energy.any():
                    w.color = self.canvas.colors[int(np.argmax(energy))]
                followed = self.canvas.followed
                w.strength = 1.0
                if followed:
                    k = max(followed, key=lambda i: energy[i])
                    w.color = self.canvas.colors[k]
                    on_way = any(w.a in ends and w.b in ends for ends in crossings)
                    w.strength = 1.0 if on_way else 0.45 if energy[k] > 0 else 0.12
            w.update()

    # ------------------------------------------------------------------ followed wavelength
    def _crossings(self) -> list[tuple[Port, Port]]:
        """Pairs of connected ports on the ways of the followed light."""
        return [
            (_outside(a, a.exit), _outside(b, b.entrance))
            for route in self.follower.routes
            for a, b in itertools.pairwise(route.hops)
        ]

    def _fill_track(self, r: BenchResult) -> None:
        """Wavelengths that can be followed; the chosen ones stay."""
        colors = line_colors(r.lines)
        self.track.fill([(f"{x:.6g} nm", c) for x, c in zip(r.lines, colors, strict=False)])
        self._fill_ways(r)

    def _fill_ways(self, r: BenchResult) -> None:
        """Destinations that at least one of the followed wavelengths reaches."""
        chosen = self.canvas.followed = self.track.chosen()
        goal = self.track_to.currentData()
        self.track_to.blockSignals(True)
        self.track_to.clear()
        if chosen:
            parts = r.net.bench.parts
            if any(find_route(r, k) is not None for k in chosen):
                self.track_to.addItem("round trip", None)
            names = _unique_names([p for p in parts.values() if p.kind in DETECTORS])
            reached = {x for k in chosen for x in destinations(r, k)}
            for part_id in names:
                if part_id in reached:
                    self.track_to.addItem(f"to {names[part_id]}", part_id)
            self.track_to.setCurrentIndex(max(self.track_to.findData(goal), 0))
        self.track_to.blockSignals(False)
        for box in self._track_boxes:
            box.setVisible(bool(chosen))
        self._set_follower(r)

    def _set_follower(self, r: BenchResult) -> None:
        f = self.follower
        f.result, f.exact = r, None
        f.channels = self.canvas.followed if self.track_to.count() else ()
        f.goal = self.track_to.currentData()
        f.mark = self.track_mark.currentData()
        f.weakest_w = self.track_side.currentData()
        f.every, f.distance = self.every.isChecked(), bool(self.shown.currentData())
        f.forget()
        self._draw_reflections()

    def _every_chosen(self, on: bool) -> None:
        """Reflect mode: without a chosen wavelength it takes the strongest one."""
        r = self.result
        if r is None:
            return
        if on and self.track_side.currentData() is None:
            self.track_side.setCurrentIndex(self.track_side.findData(1e-8))
        if on and not self.track.chosen():
            self.track.choose(self._strongest(r))  # this also starts the way
            return
        self.follower.every = on
        self._draw_moment()

    @staticmethod
    def _strongest(r: BenchResult) -> int:
        """Followed wavelength with the most power behind a BOA or source."""
        n = r.net.n_lines
        peaks = [e.data[-1, :n].max(axis=1) for e in r.emitters.values()]
        return int(np.argmax(np.max(peaks, axis=0))) if peaks and n else 0

    def _shown_chosen(self, *_: object) -> None:
        self.follower.distance = bool(self.shown.currentData())
        self._draw_moment()

    # ------------------------------------------------------------------ pulse power
    def _draw_powers(self, *_: object) -> None:
        """Page "Pulse power"."""
        r = self.result
        if r is not None and self.plots.currentWidget() is self.power_page:
            names = _unique_names(list(self.bench.parts.values()))
            self.power_page.draw(r, self.bench, self.shot.value() - 1, names)
            if self.part_id is not None:
                self.power_page.select(self.part_id)

    def _prepare_powers(self) -> None:
        """Pulse at every photodiode and behind every BOA, for the text on the bench."""
        r = self.result
        if r is None:
            return
        shot = self.shot.value() - 1
        for part_id, item in self.canvas.items_of.items():
            kind = item.part.kind
            if kind not in ("boa", "photodiode") or part_id not in r.net.bench.parts:
                continue
            item.level_text = ""
            ports = [("", (part_id, "a"))]
            if kind == "boa":  # its fiber ends lead the light to the next part
                partner = r.net.partner
                outside = [(s, partner.get(inner_port(r, (part_id, s)))) for s in "ab"]
                ports = [(f"{s}: ", x) for s, x in outside if x is not None]
            found = [(n, x) for n, port in ports if (x := pulse_numbers(r, port, shot))]
            if found:
                side, x = max(found, key=lambda y: y[1].peak_w)
                item.level_text = (
                    f"{side}{power_text(x.peak_w)}, {x.width_ns:.1f} ns, {energy_text(x.energy_j)}"
                )
            item.update()

    # ------------------------------------------------------------------ magnifier
    def _hovered(self, part_id: str) -> None:
        """The mouse is over another part ("" = none)."""
        self._large = part_id if self.magnify.isChecked() else ""
        self.magnifier.hide()
        if self._large:
            self._linger.start()
        else:
            self._linger.stop()

    def _open_magnifier(self) -> None:
        """Show the part in large if there is something to see."""
        r, part_id = self.result, self._large
        if r is None or not part_id:
            return
        part = self.bench.parts.get(part_id)
        fiber = self._fiber_of(part) if part is not None else None
        if (
            part_id != "scope"
            and part_id not in (*self._osa_data, *self._pd_data)
            and fiber is None
        ):
            return
        title = part.title if part is not None else "Oscilloscope"
        self.magnifier.open(title, fiber is not None, self.canvas.place_of(part_id))
        if fiber is not None:
            names = [n.replace(" nm", "") for n in self._names()]
            lanes = self.magnifier.lanes
            lanes.build(list(zip(names, self.canvas.colors, strict=True)), (0, fiber.length_m))
            for i, (x, lam) in enumerate(fiber.gratings):
                lanes.marker(x, f"{lam:.6g} nm", i % 2)
        self._draw_magnifier()

    def _draw_magnifier(self) -> None:
        """Content of the magnifier at the present moment."""
        r, part_id, big = self.result, self._large, self.magnifier
        if r is None or not big.isVisible():
            return
        shot, t, plot = self.shot.value() - 1, self._time(), big.plot
        part = self.bench.parts.get(part_id)
        fiber = self._fiber_of(part) if part is not None else None
        if fiber is not None:
            if len(big.lanes.curves) == len(self.canvas.colors):
                top = None if self.log_scale.isChecked() else self._top(r)
                x, up, down, text, _m = self._enlarged(r, fiber, shot, t, top, None)
                big.lanes.show(x, up, down)
                big.lanes.plot.setXRange(float(x[0]), float(x[-1]), padding=0)
                big.info.setText(text)
            return
        plot.clear()
        if part_id in self._osa_data and part is not None:
            lam, mean, _best, top_w = self._osa_data[part_id]
            y = mean if part.average else r.spectrum_now(part_id, shot, t, lam)
            high = float(mean.max()) if part.average else top_w
            plot.setLabel("bottom", "Wavelength [nm]")
            plot.setLabel("left", "Level [dBm]")
            plot.setXRange(float(r.lines.min()) - 8, float(r.lines.max()) + 8, padding=0)
            peak = 10 * math.log10(max(high, 1e-18) * 1e3)
            plot.setYRange(peak - 55, peak + 3)
            text = "No light arrives at this moment"
            if y.max() > high * 1e-6:
                plot.plot(lam, 10 * np.log10(np.maximum(y * 1e3, 1e-15)), pen=pen("#2f6fb3", 1.6))
                text = f"Strongest: {lam[int(np.argmax(y))]:.2f} nm, {dbm_text(float(y.max()))}"
            big.info.setText(("Average. " if part.average else "This moment. ") + text)
        elif part_id in self._pd_data:
            times, power = r.signal(part_id, shot)
            x0, y0, _peak = self._pd_data[part_id]
            use = (times >= x0[0]) & (times <= x0[-1])
            self._plot_signal(r, part_id, shot, times[use], power[:, use] * 1e3, plot)
            plot.setLabel("bottom", "Time after the drive pulse [ns]")
            plot.setLabel("left", "Power [mW]")
            plot.enableAutoRange(axis="y")
            lit = np.flatnonzero(y0 > 0.01)
            low, high = float(x0[lit[0]]), float(x0[lit[-1]])
            plot.setXRange(low - 3, high + 0.5 * (high - low))  # room for the legend
            now = (t - float(x0[0])) % r.period_ns + float(x0[0])
            plot.addItem(pg.InfiniteLine(now, angle=90, pen=pen("#d55e00", 1.6)), ignoreBounds=True)
            big.info.setText(f"Peak, duration, energy: {self.canvas.items_of[part_id].level_text}")
        elif part_id == "scope":
            plot.setLabel("bottom", "Time after the drive pulse [ns]")
            plot.setLabel("left", "Height")
            for channel in self.scope.channels():
                if channel in self.scope.hidden or self.scope.pulse(channel) is None:
                    continue
                x, y = self.scope.trace(channel, -20.0, 180.0)
                name = self.scope.titles.get(channel, "Drive pulse")
                height = max(float(np.nanmax(y)), 1e-12)
                plot.plot(x, y / height, pen=pen(self.scope.color(channel), 1.8), name=name)
            plot.addItem(pg.InfiniteLine(t, angle=90, pen=pen("#d55e00", 1.6)), ignoreBounds=True)
            plot.setXRange(-20, 180, padding=0)
            plot.setYRange(-0.05, 1.08, padding=0)
            big.info.setText("The first 180 ns, every channel with its own height")

    # ------------------------------------------------------------------ reflections
    def _draw_reflections(self, *_: object) -> None:
        """Page "Reflections"."""
        r = self.result
        if r is None or self.plots.currentWidget() is not self.reflections:
            return
        shot = self.shot.value() - 1
        channels = self.track.chosen() or (self._strongest(r),)
        weakest = self.track_side.currentData() or 1e-8
        key = (id(r), shot, channels, weakest)
        if self._meetings[0] == key:
            return
        found = [x for k in channels for x in meetings(r, k, shot, weakest)]
        self._meetings = (key, found)
        self.reflections.setRowCount(len(found))
        names = _unique_names(list(self.bench.parts.values()))

        def name(part_id: str) -> str:
            own = part_id.split(".")[0]
            return names.get(own, own) + (", own fiber" if "." in part_id else "")

        for i, x in enumerate(found):
            metres = x.delay_ns / SimParams().ns_per_m
            late = "behind" if x.delay_ns > 0 else "ahead"
            cells = [
                f"{r.lines[x.channel]:.6g} nm",
                f"{name(x.origin)} ({'reflected' if x.thrown_back else 'other exit'})",
                f"{power_text(x.peak_w)} ({dbm_text(x.peak_w)})",
                f"{name(x.part_id)}, to port {x.toward}" if x.part_id else "-",
                f"{abs(x.delay_ns):.4g} ns = {abs(metres):.4g} m {late}" if x.part_id else "-",
                f"yes: {dbm_text(x.main_w)} and {dbm_text(x.side_w)}" if x.overlap else "no",
            ]
            for j, cell in enumerate(cells):
                self.reflections.setItem(
                    i, j, QTableWidgetItem(cell if x.part_id or j < 5 else "-")
                )

    def _go_to_meeting(self, row: int, _column: int) -> None:
        """Show the moment at which the light runs through the part with the main pulse."""
        r = self.result
        if r is None or row >= len(self._meetings[1]):
            return
        x = self._meetings[1][row]
        if not x.part_id:
            return
        if not self.track.chosen():
            self.track.choose(x.channel)
        self.every.setChecked(True)
        shot = self.shot.value() - 1
        first = float(self.times[0])
        side = "a" if x.toward == "b" else "b"
        t, power = r.signal(x.part_id, shot, side)
        y = np.nan_to_num(power[x.channel])
        if y.any():
            time = float(t[int(np.argmax(y))])
            time += min(r.net.bench.parts[x.part_id].length_m * SimParams().ns_per_m / 2, 50.0)
            self._show_moment(shot, first + (time - first) % r.period_ns)

    def _track_chosen(self, *_: object) -> None:
        if self.result is not None:
            self._fill_ways(self.result)
            self._start_way()

    def _way_chosen(self, *_: object) -> None:
        if self.result is not None and self.track.chosen():
            self._set_follower(self.result)
            self._start_way()

    def _start_way(self) -> None:
        """Put the followed light at the start of its way."""
        self._color_wires()
        if self.track.chosen():
            self.follow.setCurrentIndex(self.follow.findData(self.track.chosen()[0]))
        self.follower.update(self.shot.value() - 1)
        if self.follower.active:
            self.follower.begin(self.shot.value() - 1)
            self._show_followed()
        self._draw_moment()

    def _show_followed(self) -> None:
        """Set the time slider and the drive pulse to the moment of the followed light."""
        r = self.result
        assert r is not None
        time = self.follower.absolute()
        shot = math.floor((time - float(self.times[0])) / r.period_ns)
        t = time - shot * r.period_ns
        shot = min(max(shot, 0), r.shots - 1)
        index = int(np.argmin(np.abs(self.times - t)))
        self.follower.exact = (index, shot, t)
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        if self.shot.value() != shot + 1:
            self.shot.setValue(shot + 1)

    def _draw_marker(self, r: BenchResult, shot: int, t: float) -> str:
        """Dots of the followed light; returns where it is and how strong."""
        f = self.follower
        f.update(shot)
        if not f.active:
            self.canvas.marker.show_dots([], 1.0)
            return "No way for this wavelength from a BOA to its start" if f.channels else ""
        if f.exact is None or f.exact[:2] != (self.slider.value(), shot):
            f.set_time(shot, t)
        self.canvas.marker.show_dots(f.dots(), self.canvas.transform().m11())
        lines = []
        for x in f.places():
            part = r.net.bench.parts[x.part_id]
            where = part.title
            if part.kind in FIBERS and part.length_m > 0:
                m, full = x.share * part.length_m, part.length_m
                where += (
                    f", {m / 1e3:.3f} of {full / 1e3:.4g} km" if full >= 1000 else f", {m:.2f} m"
                )
            metres = x.width_ns / SimParams().ns_per_m
            lines.append(
                f"{r.lines[x.channel]:.6g} nm: {where}, peak {power_text(x.peak_w)} "
                f"({dbm_text(x.peak_w)}), pulse {x.width_ns:.1f} ns = {metres:.2f} m (FWHM), "
                f"whole pulse with all light: peak {power_text(x.whole_w)}, "
                f"travelled {distance_text(x.travelled_m)}"
            )
        for y in f.overlaps[:2]:
            part = r.net.bench.parts[y.part_id]
            lines.append(
                f"Overlap at {r.lines[y.channel]:.6g} nm in {part.title}: {dbm_text(y.strong_w)} and "
                f"{dbm_text(y.weak_w)}, {abs(y.delay_ns):.2f} ns apart, together "
                f"{dbm_text(y.strong_w + y.weak_w)} at most"
            )
        return "\n".join(lines) or "The followed light has not started yet"

    def _shot_changed(self, *_: object) -> None:
        self._color_wires()
        self.place_page.show_result(
            self.result, self.shot.value() - 1, self._names(), self.canvas.colors
        )
        self._prepare_osas()
        self._prepare_photodiodes()
        self._prepare_powers()
        parts = self.result.net.bench.parts.values() if self.result is not None else ()
        diodes = _unique_names([p for p in parts if p.kind == "photodiode"])
        names = self._names() if self.result is not None else []
        self.scope.show_result(self.result, self.shot.value() - 1, diodes, names)
        self._draw_build_up()
        self._draw_part()
        self._draw_reflections()
        self._draw_powers()
        if self.result is not None:
            named = [p for p in self.bench.parts.values() if p.id in self.result.net.bench.parts]
            first = float(self.times[0])
            shot = self.shot.value() - 1
            self.window_row.show_result(self.result, shot, first, _unique_names(named))
        self._draw_moment()

    def _draw_generator(self) -> None:
        """Pulse, the current of every BOA, and the numbers."""
        self._fill_resonances()
        r = self.result
        self.wave_plot.clear()
        self.current_plot.clear()
        if r is None:
            return
        gen = r.net.bench.generator
        width = gen["pulse_ns"] + (gen["count"] - 1) * gen["gap_ns"]
        pad = 2 * max(gen["rise_ns"], gen["fall_ns"], 10.0) + 0.4 * width
        t = np.linspace(-pad, width + pad, 4000)
        self.wave_plot.plot(t, level(gen, t, r.period_ns), pen=pen(SERIES_COLORS[0], 1.8))
        self.wave_plot.setXRange(-pad, width + pad, padding=0)
        for i, trace in enumerate(r.traces.values()):
            color = SERIES_COLORS[(i + 1) % len(SERIES_COLORS)]
            self.current_plot.plot(trace.t_ns, trace.current_ma, pen=pen(color, 1.8))
        value = self.knobs["frequency_hz"]
        assert isinstance(value, QDoubleSpinBox)
        if gen["mode"] == "loop":
            value.blockSignals(True)
            value.setValue(1e9 / r.period_ns)
            value.blockSignals(False)
        duty = gen["pulse_ns"] * gen["count"] / r.period_ns
        text = f"Period {r.period_ns / 1e3:.4f} µs, duty cycle {100 * duty:.3g} %"
        loop = r.net.best_loop(gen["resonant_nm"])
        if loop is not None:
            turns = max(round(loop.round_trip_ns / r.period_ns), 1)
            off = loop.round_trip_ns - turns * r.period_ns
            text += f". {off:+.2f} ns per round trip against the resonance of {loop.wavelength_nm:.6g} nm"
        self.gen_info.setText(text + ".")

    def _draw_loops(self) -> None:
        r = self.result
        assert r is not None
        self.loops.setRowCount(len(r.net.loops))
        for i, x in enumerate(r.net.loops):
            texts = (
                f"{x.wavelength_nm:.6g} nm",
                f"{x.round_trip_ns / 1e3:.5f} µs",
                f"{1e9 / x.round_trip_ns:.4f} Hz",
                f"{x.loss_db:.1f} dB",
                str(x.boas),
            )
            for j, text in enumerate(texts):
                self.loops.setItem(i, j, QTableWidgetItem(text))

    # ------------------------------------------------------------------ photodiode
    def _prepare_photodiodes(self) -> None:
        """Pulse around the strongest light at every photodiode, for the small screens."""
        r = self.result
        self._pd_data = {}
        if r is None:
            return
        t, y = self.scope.drive(r)
        self._drive = (t[::10], y[::10] / max(float(y.max()), 1e-9))
        for p in r.net.bench.parts.values():
            if p.kind != "photodiode":
                continue
            t, power = r.signal(p.id, self.shot.value() - 1)
            total = power.sum(axis=0)
            if not np.nan_to_num(total).any():
                continue
            peak = int(np.nanargmax(total))
            gaps = np.flatnonzero(np.isnan(t))
            first = gaps[gaps < peak].max() + 1 if (gaps < peak).any() else 0
            last = gaps[gaps > peak].min() if (gaps > peak).any() else t.size
            x = np.linspace(t[first], t[last - 1], 90)
            y = np.interp(x, t[first:last], total[first:last]) / total[peak]
            self._pd_data[p.id] = (x, y, float(t[peak]))
        self._draw_photodiode()

    def _draw_photodiode(self, *_: object) -> None:
        """Page "Photodiode"."""
        r = self.result
        for plot in (self.pd_now, self.pd_all):
            plot.clear()
            plot.enableAutoRange()
        part_id = self.pd_choice.value()
        self.pd_go.setEnabled(part_id in self._pd_data)
        count = min(self.pd_count.currentData(), r.shots if r is not None else 1)
        self.pd_gaps.setEnabled(count > 1)
        self.pd_all.setVisible(count == 1)
        self.pd_all.setXLink(self.pd_now if count == 1 else None)
        self.pd_now.setTitle("This pulse")
        self.pd_now.setLabel("bottom", "Time after the drive pulse [ns]")
        if r is None or part_id not in self._pd_data:
            text = "Put a photodiode on the bench and connect it"
            self.pd_info.setText(text if part_id is None else "No light arrives")
            return
        shot = self.shot.value() - 1
        if count > 1:
            self._draw_pulses(r, part_id, min(shot, r.shots - count), count)
            return
        t, power = r.signal(part_id, shot)
        total = power.sum(axis=0) * 1e3
        self._plot_signal(r, part_id, shot, t, power * 1e3)
        self.pd_now.addItem(self.pd_line)
        steps = sorted({s for s in (0, 1, 4, 9, 19, 49, 99, 199, 499) if s < shot} | {shot})
        steps = [steps[0], *steps[1:][-5:]]
        for i, s in enumerate(steps):
            x, light = r.signal(part_id, s)
            color = pg.intColor(i, len(steps), maxHue=260).name()
            y = light.sum(axis=0) * 1e3
            self.pd_all.plot(x, y, pen=pen(color, 1.4), name=f"pulse {s + 1}", connect="finite")
        use = np.isfinite(total)
        width = pulse_width(t[use], total[use])
        energy = r.energies((part_id, "a"), shot).sum() * 1e12
        self.pd_info.setText(
            f"Peak {np.nanmax(total):.3g} mW, width {width:.1f} ns (FWHM), {energy:.3g} pJ per period"
        )

    def _plot_signal(
        self,
        r: BenchResult,
        part_id: str,
        shot: int,
        t: Array,
        power: Array,
        plot: Any = None,
    ) -> None:
        """Signal of a photodiode [mW] as lines or as coloured layers."""
        plot = self.pd_now if plot is None else plot
        mode, names, colors = self.pd_layers.currentData(), self._names(), self.canvas.colors
        if mode != "lines":
            keep = wanted(mode, lasing(r, (part_id, "a"), shot))
            draw_layers(plot, t, power, names, colors, keep)
            return
        total = power.sum(axis=0)
        plot.plot(t, total, pen=pen("#666666", 2.2), name="photodiode", connect="finite")
        for k, name in enumerate(names):
            if np.nanmax(power[k]) > 0.003 * np.nanmax(total):
                plot.plot(t, power[k], pen=pen(colors[k], 1.3), name=name, connect="finite")

    def _draw_pulses(self, r: BenchResult, part_id: str, first: int, count: int) -> None:
        """Several pulses one after another, true to scale or without the dark time."""
        cut = self.pd_gaps.isChecked()
        self._pd_unit = 1e-3 if not cut and r.period_ns > 1000 else 1.0
        self._pd_pieces = []
        xs: list[Array] = []
        ys: list[Array] = []
        peaks, end = [], 0.0
        for i in range(count):
            t, power = r.signal(part_id, first + i)
            begin = end
            for piece in np.split(np.arange(t.size), np.flatnonzero(np.isnan(t))):
                use = piece[np.isfinite(t[piece])]
                if use.size < 2:
                    continue
                when = t[use] + i * r.period_ns
                place = end if cut else float(when[0])
                self._pd_pieces.append((float(when[0]), float(when[-1]), place))
                xs += [when - when[0] + place, np.array([np.nan])]
                ys += [power[:, use], np.full((power.shape[0], 1), np.nan)]
                end = place + float(when[-1] - when[0])
            peaks.append(float(np.nanmax(power.sum(axis=0))) * 1e3)
            if cut or count <= 10:
                mark = pg.InfiniteLine(
                    begin if cut else i * r.period_ns * self._pd_unit,
                    angle=90,
                    pen=pen("#888888", 1.0, dashed=True),
                    label=str(first + i + 1),
                    labelOpts={"position": 0.96, "color": "#888888", "anchors": [(0, 0), (0, 0)]},
                )
                self.pd_now.addItem(mark)
        x, y = np.concatenate(xs) * self._pd_unit, np.concatenate(ys, axis=1) * 1e3
        self._plot_signal(r, part_id, first + count - 1, x, y)
        self.pd_now.addItem(self.pd_line)
        self.pd_now.setTitle(f"Drive pulses {first + 1} to {first + count}")
        unit = "µs" if self._pd_unit < 1 else "ns"
        self.pd_now.setLabel(
            "bottom",
            "Time without the gaps [ns]" if cut else f"Time after drive pulse {first + 1} [{unit}]",
        )
        low, high = float(np.nanmin(x)), float(np.nanmax(x))
        self.pd_now.setXRange(low, high + 0.1 * (high - low), padding=0.02)  # room for the legend
        self._pd_first = first
        self.pd_info.setText(
            f"Peak {peaks[0]:.3g} mW (pulse {first + 1}) to {peaks[-1]:.3g} mW "
            f"(pulse {first + count}), one every {r.period_ns / 1e3:.5g} µs"
        )
        self._move_pd_line(r, self._time())

    def _move_pd_line(self, r: BenchResult, t: float) -> None:
        """Mark the moment of the animation in the pulse."""
        if min(self.pd_count.currentData(), r.shots) > 1:
            now = (self.shot.value() - 1 - self._pd_first) * r.period_ns + t
            spots = [now - a + x for a, b, x in self._pd_pieces if a <= now <= b]
            self.pd_line.setVisible(bool(spots))
            if spots:
                self.pd_line.setValue(spots[0] * self._pd_unit)
            return
        data = self._pd_data.get(self.pd_choice.value())
        if data is not None:
            start = float(data[0][0])
            place = (t - start) % r.period_ns + start
            self.pd_line.setValue(place)
            self.pd_line.setVisible(bool(place <= data[0][-1]))

    def _pd_jump(self) -> None:
        r = self.result
        data = self._pd_data.get(self.pd_choice.value())
        if data is not None and r is not None:
            self.go_to(data[2] % r.period_ns)

    # ------------------------------------------------------------------ OSA
    def _prepare_osas(self) -> None:
        """Averaged spectrum and time of the strongest light of every OSA for this pulse."""
        r = self.result
        self._osa_data, self._osa_average = {}, {}
        if r is None:
            return
        shot = self.shot.value() - 1
        low, high = float(r.lines.min()) - 20, float(r.lines.max()) + 40
        lam = np.unique(np.concatenate([np.arange(low, high, 0.02), r.lines]))
        if self._osa_range != (low, high):  # also when nothing arrives at this moment
            self._osa_range = (low, high)
            self.osa_now.setXRange(low, high, padding=0)
        for p in r.net.bench.parts.values():
            if p.kind != "osa":
                continue
            t, power = r.signal(p.id, shot)
            total = np.nan_to_num(power.sum(axis=0))
            if not total.any():
                continue
            best = float(t[int(np.argmax(total))]) % r.period_ns
            top = float(r.spectrum_now(p.id, shot, best, lam).max())
            mean = r.spectrum(p.id, shot, lam)
            self._osa_data[p.id] = (lam, mean, best, top)
            x = self._osa_places(r, p.id)
            y = r.spectrum(p.id, shot, x)
            text = f"average {dbm_text(float(mean.max()))}"
            self._osa_average[p.id] = (self._osa_bars(r, x, y, float(mean.max())), text)
        self.osa_mean.clear()

    def _osa_places(self, r: BenchResult, part_id: str) -> Array:
        """Wavelengths of the bars on the canvas."""
        lam = self._osa_data[part_id][0]
        return np.unique(np.concatenate([np.linspace(lam[0], lam[-1], 45), r.lines]))

    def _osa_bars(
        self, r: BenchResult, x: Array, power: Array, top: float
    ) -> list[tuple[float, float, str]]:
        """Bars of a small spectrum, 50 dB high."""
        high = np.clip(1 + 10 * np.log10(np.maximum(power / top, 1e-9)) / 50, 0, 1)
        names = dict(zip(r.lines.tolist(), self.canvas.colors, strict=False))
        place = (x - x[0]) / (x[-1] - x[0])
        return [
            (float(a), float(b), names.get(float(c), REST_COLOR))
            for a, b, c in zip(place, high, x, strict=True)
            if b > 0
        ]

    def _osa_picture(
        self, r: BenchResult, part: Part, shot: int, t: float
    ) -> tuple[list[tuple[float, float, str]], str]:
        """Small spectrum for an OSA on the canvas, and its highest level."""
        if part.average:
            return self._osa_average[part.id]
        top = self._osa_data[part.id][3]
        x = self._osa_places(r, part.id)
        power = r.spectrum_now(part.id, shot, t, x)
        best = float(power.max())
        text = f"now {dbm_text(best)}" if best > top * 1e-6 else "now no light"
        return self._osa_bars(r, x, power, top), text

    def _fill_side(self) -> None:
        """Names of all OSAs beside the oscilloscope."""
        parts = self.result.net.bench.parts.values() if self.result is not None else ()
        names = _unique_names([p for p in parts if p.kind == "osa"])
        chosen = self.side_osa.currentData()
        self.side_osa.blockSignals(True)
        self.side_osa.clear()
        for part_id, name in names.items():
            self.side_osa.addItem(name, part_id)
        self.side_osa.setCurrentIndex(max(self.side_osa.findData(chosen), 0) if names else -1)
        self.side_osa.blockSignals(False)

    def _side_mode_chosen(self, *_: object) -> None:
        part = self.bench.parts.get(self.side_osa.currentData() or "")
        if part is not None:
            self.canvas.set_average(part, bool(self.side_mode.currentData()))

    def _draw_side(self, *_: object) -> None:
        """Spectrum beside the oscilloscope."""
        r = self.result
        if r is None or not self.side_box.isVisible():
            return
        self.side_plot.clear()
        part_id = self.side_osa.currentData()
        part = self.bench.parts.get(part_id or "")
        if part is None or part_id not in self._osa_data:
            self.side_plot.setTitle("No light arrives at an OSA")
            return
        self.side_mode.setCurrentIndex(int(part.average))
        lam, mean, _best, top = self._osa_data[part_id]
        y = mean
        if not part.average:
            y = r.spectrum_now(part_id, self.shot.value() - 1, self._time(), lam)
            if y.max() <= top * 1e-6:
                y = np.zeros_like(y)
        best = float(y.max())
        text = f"{lam[int(np.argmax(y))]:.2f} nm, {dbm_text(best)}" if best else "No light now"
        self.side_plot.setTitle(text)
        if best:
            color = SERIES_COLORS[0 if part.average else 1]
            dbm = 10 * np.log10(np.maximum(y * 1e3, 1e-15))
            self.side_plot.plot(lam, dbm, pen=pen(color, 1.4))
            if part.average:
                self.snapshots.draw(self.side_plot)
        floor = float(self.osa_floor.value())
        peak = 10 * math.log10(max(float(mean.max()) if part.average else top, 1e-18) * 1e3)
        self.side_plot.setXRange(float(lam[0]), float(lam[-1]), padding=0)
        self.side_plot.setYRange(floor, max(peak, floor + 10) + 3)

    def _channels_changed(self) -> None:
        self.canvas.hidden_channels = set(self.scope.hidden)
        if self.canvas.scope is not None:
            self.canvas.scope.update()

    def _cables_chosen(self, meters: object) -> None:
        """Give all coaxial cables one length; ``None`` = ask for it."""
        if meters is None:
            meters, ok = QInputDialog.getDouble(
                self, "All coaxial cables", "Length [m]:", 1.0, 0.0, 1000.0, 2
            )
            if not ok:
                return
        self.set_cables(float(meters))  # type: ignore[arg-type]

    def set_cables(self, meters: float) -> None:
        """Length of the cables from the generator and all photodiodes to the oscilloscope."""
        self.bench.generator["cable_m"] = meters
        for part in self.bench.parts.values():
            if part.kind == "photodiode":
                part.values["coax_m"] = meters
        self._fill_generator()
        self._fill_values()
        self.canvas.rewire_devices()
        self._edited()

    def _draw_osa(self, *_: object) -> None:
        """Page "OSA": the light arriving now and the average over the period."""
        r = self.result
        if r is None or self.plots.currentWidget() is not self.osa_box:
            return
        part_id = self.osa_choice.value()
        self.osa_now.clear()
        self.osa_mean.clear()
        self.osa_go.setEnabled(part_id in self._osa_data)
        if part_id not in self._osa_data:
            text = (
                "Put an OSA on the bench and connect it" if part_id is None else "No light arrives"
            )
            self.osa_info.setText(text)
            return
        lam, mean, _best, top = self._osa_data[part_id]
        t = self._time()
        now = r.spectrum_now(part_id, self.shot.value() - 1, t, lam)

        def dbm(x: Array) -> Array:
            return np.asarray(10 * np.log10(np.maximum(x * 1e3, 1e-15)))

        if now.max() > top * 1e-6:
            self.osa_now.plot(lam, dbm(now), pen=pen(SERIES_COLORS[1], 1.4))
            k = int(np.argmax(now))
            self.osa_info.setText(f"Strongest now: {lam[k]:.2f} nm, {dbm(now)[k]:.1f} dBm")
        else:
            self.osa_info.setText("No light arrives at this moment")
        floor = float(self.osa_floor.value())
        self.osa_now.setYRange(floor, max(float(dbm(np.asarray(top))), floor + 10) + 3)
        self.snapshots.draw(self.osa_mean)
        self.osa_mean.plot(lam, dbm(mean), pen=pen(SERIES_COLORS[0], 1.6), name="now")
        peak = float(dbm(mean).max())
        self.osa_mean.setYRange(floor, max(peak, floor + 10) + 3)

    def _keep_osa(self) -> None:
        """Store the averaged spectrum of the shown OSA."""
        r, part_id = self.result, self.osa_choice.value()
        if r is None or part_id not in self._osa_data:
            return
        lam, mean, _best, _top = self._osa_data[part_id]
        gen = r.net.bench.generator
        name = f"{1e9 / r.period_ns:.4f} Hz, {float(gen['current_ma']):g} mA, pulse {self.shot.value()}"
        self.snapshots.add(name, lam, 10 * np.log10(np.maximum(mean * 1e3, 1e-15)))

    def _osa_jump(self) -> None:
        data = self._osa_data.get(self.osa_choice.value())
        if data is not None:
            self.go_to(data[2])

    def _draw_build_up(self) -> None:
        r = self.result
        self.build_plot.clear()
        if r is None or not r.traces:
            return
        chosen = self.part_id if self.part_id in r.traces else next(iter(r.traces))
        sides = [r.build_up(str(chosen), s) for s in "ab"]
        best = max(sides, key=lambda x: float(x[-1].sum()))
        x = np.arange(1, r.shots + 1)
        for k, (name, color) in enumerate(zip(self._names(), self.canvas.colors, strict=True)):
            y = np.maximum(best[:, k] * 1e12, 1e-6)
            self.build_plot.plot(x, y, pen=pen(color, 1.6), name=name)
        self.build_plot.addItem(
            pg.InfiniteLine(self.shot.value(), angle=90, pen=pen("#d55e00", 1.6))
        )
        if self._steady is not None:
            mark = pg.InfiniteLine(
                self._steady,
                angle=90,
                pen=pen("#888888", 1.4, dashed=True),
                label=f"steady from pulse {self._steady}",
                labelOpts={"position": 0.08, "color": "#888888", "anchors": [(0, 0), (0, 0)]},
            )
            self.build_plot.addItem(mark)

    def _draw_part(self) -> None:
        """Content of the page "Selected part"."""
        self._draw_loss()
        r = self.result
        part = self.bench.parts.get(self.part_id or "")
        kind = part.kind if part else ""
        known = r is not None and part is not None and part.id in r.net.bench.parts
        fiber = self._fiber_of(part) if part is not None and r is not None else None
        self.zoom_box.setVisible(known and fiber is not None)
        self.pair.setVisible(known and kind == "boa")
        self.part_hint.setVisible(self.zoom_box.isHidden() and self.pair.isHidden())
        if r is None or part is None or not known:
            return
        shot = self.shot.value() - 1
        if fiber is not None:
            names = [n.replace(" nm", "") for n in self._names()]
            self.zoom.build(list(zip(names, self.canvas.colors, strict=True)), (0, fiber.length_m))
            for i, (x, lam) in enumerate(fiber.gratings):
                self.zoom.marker(x, f"{lam:.6g} nm", i % 2)
            self._draw_moment()
        elif kind == "boa":
            self._draw_boa(r, part.id, shot)

    def _fiber_of(self, part: Part) -> Part | None:
        """The fiber to enlarge: the part itself or the fiber of a mirror."""
        assert self.result is not None
        parts = self.result.net.bench.parts
        return (
            parts.get(f"{part.id}.a" if part.kind == "mirror" else part.id)
            if (part.kind in (*FIBERS, *GRATINGS, "mirror"))
            else None
        )

    def _pair(self, x_label: str, y_label: str) -> None:
        """Prepare the two plots; the second one gets new labels."""
        for plot in (self.time_plot, self.second_plot):
            plot.clear()
            plot.enableAutoRange()
        self.second_plot.setLabel("bottom", x_label)
        self.second_plot.setLabel("left", y_label)

    def _draw_boa(self, r: BenchResult, part_id: str, shot: int) -> None:
        self._pair("Time after the drive pulse [ns]", "Gain [dB]")
        trace = r.traces[part_id]
        for side, color in (("b", SERIES_COLORS[0]), ("a", SERIES_COLORS[1])):
            y = trace.out[side][shot] * 1e3
            self.time_plot.plot(trace.t_ns, y, pen=pen(color, 1.7), name=f"out of port {side}")
            y = trace.into[side][shot] * 1e3
            self.time_plot.plot(
                trace.t_ns, y, pen=pen(color, 1.4, dashed=True), name=f"into port {side}"
            )
        self.second_plot.plot(trace.t_ns, trace.gain_db[shot], pen=pen(SERIES_COLORS[0], 1.7))
        self._show_reaction(r, part_id)

    def _show_reaction(self, r: BenchResult, part_id: str) -> None:
        """Table and marks: when the BOA reacts to the edge of the generator."""
        seen = reaction(r, part_id)
        if seen is None:
            self.boa_info.setText("There is no rising edge to look at.")
            return
        rows = "".join(
            f"<tr><td>{s.name}</td><td align='right'>{s.after_ns:+.1f} ns</td>"
            f"<td align='right'>{s.current_ma:.0f} mA</td></tr>"
            for s in seen.steps
        )
        gen = r.net.bench.generator
        edge = f" (edge {gen['rise_ns']:g} ns)" if gen["shape"] == "edges" else ""
        self.boa_info.setText(
            f"<b>Reaction of the BOA</b><p>Time after 10 % of the generator voltage{edge}, "
            f"BOA alone:</p><table cellspacing='5'>{rows}</table>"
            "<p>The delay comes mostly from the edge: below the forward voltage no current flows, "
            "and below the transparency current the BOA absorbs. The carriers follow the current "
            "typically within some 0.1 ns to 1 ns.</p>"
            "<p>Simulated with the values of this part, not measured. Cable and driver delays are "
            "not included.</p>"
        )
        for s in seen.steps:
            if s.name.startswith("Gain"):
                line = pg.InfiniteLine(
                    seen.start_ns + s.after_ns, angle=90, pen=pen("#888888", 1.0, dashed=True)
                )
                self.second_plot.addItem(line)

    # ------------------------------------------------------------------ animation
    def _toggle_play(self, on: bool) -> None:
        self.play.setText("❚❚ Pause" if on else "▶ Play")
        if on and self.result is not None:
            if self.window_row.active:
                self.window_row.rewind()
            self._player.start()
        else:
            self._player.stop()
            self._stop_at = None

    def _advance(self) -> None:
        """Next moment; at the end of the period the next drive pulse follows.

        The last pulse is repeated. Slow motion goes in parts of a step.
        """
        step = float(self.speed.currentData())
        if self.window_row.active:
            self._player.setInterval(40)
            if not self.window_row.step(step or 1.0):
                self.play.setChecked(False)
            return
        if self.canvas.focus:
            self._player.setInterval(40)
            self._advance_focus(step or 1.0)
            return
        self._player.setInterval(40 if step else 100)
        if not step:
            last = self._stop_at or self.shot.maximum()
            if self.shot.value() < last:
                self.shot.setValue(self.shot.value() + 1)
            if self.shot.value() >= last:
                self.play.setChecked(False)
            return
        if self.follower.active:
            self.follower.step(step)
            self._show_followed()
            self._draw_moment()
            return
        before = self.slider.value()
        place = self._place if int(self._place) == before else float(before)
        place = self._next_place(place, step)
        if place >= self.slider.maximum() + 1:
            place = 0.0
            self._place = place
            self.slider.blockSignals(True)
            self.slider.setValue(0)
            self.slider.blockSignals(False)
            if self.shot.value() < self.shot.maximum():
                self.shot.setValue(self.shot.value() + 1)
            else:
                self._draw_moment()
            return
        self._place = place
        if int(place) == before:
            self._draw_moment()
        else:
            self.slider.setValue(int(place))

    def _play_window(self) -> None:
        """Play the time window in the chosen direction."""
        self.play.setChecked(False)
        self.play.setChecked(True)

    # ------------------------------------------------------------------ focus
    def _fill_focus(self) -> None:
        """Parts that can be in focus; a deleted part leaves it."""
        parts = [
            p for p in self.bench.parts.values() if p.kind != "loss" or p.id == self.canvas.focus
        ]
        if self.canvas.focus not in self.bench.parts:
            self.canvas.focus = ""
        self.focus.clear()
        self.focus.addItem("none", "")
        for part_id, name in _unique_names(parts).items():
            self.focus.addItem(name, part_id)
        self.focus.setCurrentIndex(max(self.focus.findData(self.canvas.focus), 0))
        self.focus_mode.setVisible(bool(self.canvas.focus))

    def set_focus(self, part_id: str, mode: str) -> None:
        """Look at one part ("" = none): the light is slow or stops there, the rest runs fast."""
        self.canvas.focus = part_id
        if mode:
            self.focus_mode.setCurrentIndex(self.focus_mode.findData(mode))
        self._fill_focus()
        self._drop_visits()
        if not part_id:
            self._place = float(self.slider.value())
            self.follower.exact = None
        self.canvas.viewport().update()

    def _drop_visits(self, *_: object) -> None:
        self._visits = (None, [])

    def _visits_now(self, shot: int) -> list[Visit]:
        """When light is at the part in focus; only the followed wavelengths if there are some."""
        r, part_id = self.result, self.canvas.focus
        assert r is not None
        channels = self.follower.channels
        key = (id(r), part_id, shot, channels)
        if self._visits[0] != key:
            known = part_id in r.net.bench.parts
            found = visits(r, part_id, shot, float(self.times[0]), channels) if known else []
            self._visits = (key, found)
        return self._visits[1]

    def _advance_focus(self, speed: float) -> None:
        """Next moment with a part in focus."""
        r = self.result
        assert r is not None
        shot, now = self.shot.value() - 1, self._time()
        pause = self.focus_mode.currentData() == "pause"
        found = self._visits_now(shot)
        t, stop = next_moment(found, now, r.period_ns, speed, pause)
        first = float(self.times[0])
        if t >= first + r.period_ns - 1e-6:
            if self._stop_at is not None and shot + 1 >= self._stop_at:
                self.play.setChecked(False)
                return
            shot, t = min(shot + 1, r.shots - 1), first
        self._show_moment(shot, t)
        if stop:
            keep = self._stop_at  # a run to the steady state goes on after the pause
            self.play.setChecked(False)
            self._stop_at = keep

    def _show_moment(self, shot: int, t: float) -> None:
        """Show an exact time, also between two steps of the slider."""
        index = int(np.argmin(np.abs(self.times - t)))
        self._place = float(index)
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        self.follower.exact = (index, shot, t)
        if self.follower.active:
            self.follower.update(shot)
        if self.follower.active:
            self.follower.set_time(shot, t)
        if self.shot.value() != shot + 1:
            self.shot.setValue(shot + 1)
        else:
            self._draw_moment()

    def _next_place(self, place: float, step: float) -> float:
        """Next place on the slider, with the own speed of the fibers the light is in."""
        tempo = self._tempo_at(place)
        if tempo <= 1:
            return place + step * tempo
        left = tempo
        while left > 0:  # stop where the light leaves the fast fiber
            place += step * min(left, 1.0)
            left -= 1
            if place >= self.slider.maximum() + 1 or self._tempo_at(place) != tempo:
                break
        return place

    def _tempo_at(self, place: float) -> float:
        """Own speed of the fibers with light at a place of the slider, the slowest one counts."""
        r = self.result
        assert r is not None
        own = [i.part for i in self.canvas.items_of.values() if i.part.tempo != 1]
        if not own:
            return 1.0
        t = float(np.interp(place, np.arange(self.times.size), self.times))
        shot, weakest = self.shot.value() - 1, 0.02 * self._top(r)
        found = []
        for part in own:
            if part.id not in r.net.bench.parts or r.net.bench.parts[part.id].length_m <= 0:
                continue
            if r.is_long(part.id):
                lit = any(power > weakest for *_x, power in r.pulses(part.id, shot, t))
            else:
                m = r.fiber(part.id, shot, t)
                lit = max(float(np.max(m.forward)), float(np.max(m.backward))) > weakest
            if lit:
                found.append(part.tempo)
        return min(found, default=1.0)

    def restart(self) -> None:
        """Back to the first drive pulse."""
        self._place = 0.0
        if self.follower.active:
            self.follower.begin(0)
            self._show_followed()
        else:
            self.slider.setValue(0)
            self.shot.setValue(1)
        self._draw_moment()

    def _time(self) -> float:
        """Time shown, between two steps of the slider in slow motion."""
        i = min(self.slider.value(), self.times.size - 1)
        exact = self.follower.exact
        if exact is not None and exact[:2] == (i, self.shot.value() - 1):
            return exact[2]
        near = self._place if int(self._place) == i else float(i)
        return float(np.interp(near, np.arange(self.times.size), self.times))

    def _test_reflection(self, part_id: str) -> None:
        """Open the scan with this part chosen for the reflection test."""
        self.plots.setCurrentWidget(self.measure)
        self.measure.test_reflection(part_id)

    def _use_frequency(self, hertz: float) -> None:
        """Set the function generator to a frequency of the simulated scan."""
        self.bench.generator.update(mode="fixed", frequency_hz=hertz)
        self._fill_generator()
        self._edited()

    def go_to(self, t_ns: float) -> None:
        """Show the moment next to a time."""
        self._place = 0.0
        self.slider.setValue(int(np.argmin(np.abs(self.times - t_ns))))

    def _draw_moment(self, *_: object) -> None:
        """Light in all fibers at the time of the slider."""
        r = self.result
        if r is None:
            return
        t = self._time()
        self.window_row.remember(t)
        shot = self.shot.value() - 1
        top = None if self.log_scale.isChecked() else self._top(r)
        for part_id, item in self.canvas.items_of.items():
            part = r.net.bench.parts.get(part_id)
            if part is None:
                continue
            if part.kind == "boa":
                trace = r.traces[part_id]
                local = (t - trace.t_ns[0]) % r.period_ns + trace.t_ns[0]
                item.on = float(np.interp(local, trace.t_ns, trace.level, left=0, right=0))
            item.light, item.dots = {}, []
            pieces = {port: f"{part_id}.{port}" for port in PIGTAILS.get(part.kind, {})}
            if part.kind in FIBERS and part.length_m > 0:
                if r.is_long(part_id):
                    for k, way, x, power in r.pulses(part_id, shot, t):
                        high = float(heights(np.asarray(power), top))
                        if high > 0.02:
                            item.dots.append((k, way, x / part.length_m, high))
                else:
                    pieces = {"": part_id}
            if part.kind in GRATINGS:
                m = r.gratings(part_id, shot, t)
                item.light[""] = (heights(m.forward, top), heights(m.backward, top))
            for port, name in pieces.items():
                if name in r.net.bench.parts:
                    m = r.fiber(name, shot, t)
                    item.light[port] = (heights(m.forward, top), heights(m.backward, top))
            if part_id in self._osa_data:
                item.picture, item.level_text = self._osa_picture(r, item.part, shot, t)
            if part_id in self._pd_data:
                x, y, _peak = self._pd_data[part_id]
                # the photodiode itself is earlier than the signal behind its cable
                coax = float(part["coax_m"]) * COAX_NS_PER_M
                now = (t + coax - x[0]) % r.period_ns / (x[-1] - x[0])
                item.trace = ((x - x[0]) / (x[-1] - x[0]), y, now)
            item.update()
        self._draw_scope(r, t)
        self._draw_zoom(r, shot, t, top)
        self._draw_osa()
        self._move_pd_line(r, t)
        self.scope.set_time(t)
        self._draw_side()
        self._draw_magnifier()
        followed = self._draw_marker(r, shot, t)
        after = f"{t:.1f} ns" if t < 1e4 else f"{t / 1e3:.3f} µs"
        if followed:
            self.moment.setText(f"{followed}   {after} after drive pulse {shot + 1} of {r.shots}")
            return
        self.moment.setText(
            f"{after} after drive pulse {shot + 1} of {r.shots}, {1e9 / r.period_ns:.4f} Hz   "
            f"{self._steady_text(r)}   (in a fiber: above the line = from port a to b, below = back)"
        )

    def _draw_scope(self, r: BenchResult, t: float) -> None:
        """Signals in the cables and on the oscilloscope of the canvas."""
        scope = self.canvas.scope
        if scope is None or not scope.isVisible():
            return
        gen = r.net.bench.generator
        x0, y0 = self._drive
        data = {"": (x0, y0, float(gen["cable_m"]) * COAX_NS_PER_M)}
        for part_id, (x, y, _peak) in self._pd_data.items():
            data[part_id] = (x, y, float(r.net.bench.parts[part_id]["coax_m"]) * COAX_NS_PER_M)
        scope.traces = {}
        shares = (np.arange(CableItem.PIECES) + 0.5) / CableItem.PIECES
        for part_id, cable in scope.cables:
            cable.signal = []
            if part_id in data:
                x, y, delay = data[part_id]
                wide = x[-1] - x[0]
                now = (t - x[0]) % r.period_ns
                scope.traces[part_id] = ((x - x[0]) / wide, y, now / wide)
                there = (t + (1 - shares) * delay - x[0]) % r.period_ns + x[0]
                cable.signal = np.interp(there, x, y, left=0, right=0).tolist()
            cable.update()
        scope.update()

    def _steady_text(self, r: BenchResult) -> str:
        """From which pulse on the light no longer changes."""
        if not r.traces:
            return ""
        if self._steady is None:
            return "  Not steady yet, press Until steady"
        return f"  Steady from pulse {self._steady}"

    def _top(self, r: BenchResult) -> float:
        """Highest power leaving a BOA or source."""
        return max((float(e.data[-1].max()) for e in r.emitters.values()), default=1.0)

    def _draw_zoom(self, r: BenchResult, shot: int, t: float, top: float | None) -> None:
        """Light in the selected fiber; in a long one the surroundings of one pulse."""
        chosen = self.bench.parts.get(self.part_id or "")
        part = self._fiber_of(chosen) if chosen is not None else None
        for item in self._centres:
            self.zoom.plot.removeItem(item)
        self._centres = []
        if part is None or self.zoom_box.isHidden():
            return
        if len(self.zoom.curves) != len(self.canvas.colors):
            return
        x, up, down, text, m = self._enlarged(r, part, shot, t, top, self.follow.currentData())
        self.zoom.show(x, up, down)
        self.zoom.plot.setXRange(float(x[0]), float(x[-1]), padding=0)
        self.zoom_info.setText(
            text if part.kind in GRATINGS else text + self._mark_centres(part, x, m)
        )

    def _enlarged(
        self, r: BenchResult, part: Part, shot: int, t: float, top: float | None, wanted: int | None
    ) -> tuple[Array, Array, Array, str, Moment]:
        """Light in a fiber or grating: places, heights in both directions and where it is."""
        if part.kind in GRATINGS:
            m = r.gratings(part.id, shot, t, 500)
            text = "Every wavelength turns round at its own grating"
            return m.x_m, heights(m.forward, top), heights(m.backward, top), text, m
        length = part.length_m
        a, b = 0.0, length
        text = "The whole fiber"
        if r.is_long(part.id):
            pulses = [x for x in r.pulses(part.id, shot, t) if wanted is None or x[0] == wanted]
            if pulses:
                k, way, place, _power = max(pulses, key=lambda x: x[3])
                a, b = max(place - 12, 0.0), min(place + 12, length)
                direction = "to port b" if way > 0 else "to port a"
                text = f"{self._names()[k]}, {direction}: {distance_text(place)} from port a"
            else:
                text = (
                    "This pulse is not in the fiber at this moment; the page Along the fiber shows "
                    "the distances of the pulses at any place"
                )
        x = np.linspace(a, b, 500)
        m = r.fiber(part.id, shot, t, x)
        return x, heights(m.forward, top), heights(m.backward, top), text, m

    def _mark_centres(self, part: Part, x: Array, m: Moment) -> str:
        """Mark the centre of every pulse; returns their distances."""
        n = len(self.canvas.lines)
        ns_per_m = part.n_g / C0 * 1e9
        sides = {1: m.forward[:n], -1: m.backward[:n]}
        way = max(sides, key=lambda s: float(sides[s].sum()))
        light = sides[way]
        top = float(light.max(initial=0.0))
        if top <= 0:
            return ""
        parts, before, first = [], None, None
        for k, y in enumerate(light):
            best = int(np.argmax(y))
            # a pulse that is cut off at the end of the picture has no known centre
            if y[best] < 1e-6 * top or max(y[0], y[-1]) > y[best] / 2:
                continue
            dark = np.flatnonzero(y < y[best] / 100)
            low = int(dark[dark < best].max(initial=-1)) + 1
            high = int(dark[dark > best].min(initial=y.size))
            use = slice(low, high)
            centre = float((x[use] * y[use]).sum() / y[use].sum())
            color, base = self.canvas.colors[k], (len(self.canvas.colors) - 1 - k) * LANE
            self._centres.append(
                pg.PlotDataItem([centre] * 2, [base - 1, base + 1], pen=pen(color, 2.0))
            )
            text = f"{self.canvas.lines[k]:.6g} nm"
            if before is not None:
                away = centre - before[1]
                text = f"{-way * away * ns_per_m:+.2f} ns = {-way * away:+.3f} m"
                parts.append(f"{before[0]:.6g} to {self.canvas.lines[k]:.6g} nm: {text}")
            label = pg.TextItem(text, color=color, anchor=(0, 1))
            label.setPos(centre, base + 0.15)
            self._centres.append(label)
            before = (self.canvas.lines[k], centre)
            first = centre if first is None else first
        for item in self._centres:
            self.zoom.plot.addItem(item, ignoreBounds=True)
        if not parts or before is None or first is None:
            return ""
        full = -way * (before[1] - first)
        return (
            f".  Distances of the pulse centres: {', '.join(parts)}; first to last "
            f"{full * ns_per_m:+.2f} ns = {full:+.3f} m (+ = later)"
        )
