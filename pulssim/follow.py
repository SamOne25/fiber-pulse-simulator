"""Follow wavelengths on the canvas: the dots, their speed and the light beside them.

All dots show the same moment. The clock runs so that the fastest dot moves a fixed number of pixels
per picture: slowly while light is in short parts, fast while all of it is in a long fiber.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem, QWidget

from pulssim.bench import COAX_NS_PER_M, DETECTORS, FIBERS
from pulssim.model import SimParams
from pulssim.route import Pulse, Route, find_route, offsets, peak_after, pulse_of, side_ways
from pulssim.widgets import power_text

if TYPE_CHECKING:
    from pulssim.bench import BenchResult, Port
    from pulssim.kit import Canvas
    from pulssim.model import Array
    from pulssim.route import Hop

__all__ = ["Follower", "Leg", "MarkerItem", "Trail"]

TRACK_PX = 7.0
"""Way of the fastest dot on the canvas per step of the animation."""
LAG_NS = 1e-6
"""Invented time per pixel, so that a dot also needs a moment for parts without length."""
TAIL_PX = 70.0
PASS_STEPS = 80
"""Pictures at normal speed while a pulse runs over a detector."""
MAX_DOTS = 1500
"""More pulses are not drawn at once; the weakest ways are left out first."""
MAX_LABELS = 30


class Leg(NamedTuple):
    """Straight piece of the way of the followed light on the canvas."""

    a: QPointF
    b: QPointF
    hop: int
    share_a: float
    share_b: float
    """Share of the time in the part that has passed at both ends."""


@dataclass
class Trail:
    """Way of the followed wavelength on the canvas, with the time at every place."""

    route: Route
    legs: list[Leg]
    ends: Array
    """Distance from the start at the end of every leg, in pixels."""
    times: Array
    """Time at the start of the way and at the end of every leg [ns]."""

    lags: list[float]
    """Invented time that has passed at the start of every hop, see ``LAG_NS``."""

    @classmethod
    def of(
        cls,
        route: Route,
        legs: list[Leg],
        shift: dict[Port, float],
        lag: float = 0.0,
        end_ns: float | None = None,
    ) -> Trail:
        """Trail with the times of the hops.

        Args:
            route: The way.
            legs: Its picture on the canvas.
            shift: Times from :func:`pulssim.route.offsets`.
            lag: Invented time at the start.
            end_ns: Time at the end of a closed way.
        """
        lengths = [math.hypot(x.b.x() - x.a.x(), x.b.y() - x.a.y()) for x in legs]
        start = route.hops[0].start_ns + shift[route.hops[0].emitter]
        times, lags = [start + lag], [lag] * len(route.hops)
        for i, (x, length) in enumerate(zip(legs, lengths, strict=True)):
            hop = route.hops[x.hop]
            lag += length * LAG_NS
            if x.share_b == 0:  # the connection in front of a part: the part begins behind it
                lags[x.hop :] = [lag] * (len(lags) - x.hop)
            time = hop.start_ns + x.share_b * (hop.end_ns - hop.start_ns) + shift[hop.emitter]
            # a BOA shifts the pulse a little; the dot never runs backwards
            times.append(max(time + lag, times[-1] + length * LAG_NS))
        if end_ns is not None:
            times[-1] = max(end_ns + lag, times[-1])
        return cls(route, legs, np.cumsum(lengths), np.array(times), lags)

    @property
    def length(self) -> float:
        """Length on the canvas."""
        return float(self.ends[-1])

    def leg_at(self, s: float) -> tuple[int, float]:
        """Number of the leg at a distance from the start, and the share of it."""
        i = min(int(np.searchsorted(self.ends, s, side="right")), len(self.legs) - 1)
        before = float(self.ends[i - 1]) if i else 0.0
        return i, min(max((s - before) / max(float(self.ends[i]) - before, 1e-9), 0.0), 1.0)

    def time_at(self, s: float) -> float:
        """Time since the start of the way [ns]."""
        i, share = self.leg_at(s)
        return float(self.times[i] + share * (self.times[i + 1] - self.times[i]))

    def place_of(self, t_ns: float) -> float:
        """Distance from the start at a time."""
        i = min(int(np.searchsorted(self.times[1:], t_ns)), len(self.legs) - 1)
        before = float(self.ends[i - 1]) if i else 0.0
        span = float(self.times[i + 1] - self.times[i])
        share = min(max((t_ns - float(self.times[i])) / span, 0.0), 1.0) if span > 0 else 0.0
        return before + share * (float(self.ends[i]) - before)

    def point(self, s: float) -> QPointF:
        """Place on the canvas."""
        i, share = self.leg_at(s)
        leg = self.legs[i]
        return leg.a + (leg.b - leg.a) * share

    def part(self, first: float, last: float) -> list[QPointF]:
        """Corners of the way between two places."""
        first = max(first, 0.0)
        corners = [
            leg.b for leg, end in zip(self.legs, self.ends, strict=True) if first < end < last
        ]
        return [self.point(first), *corners, self.point(last)]


class Dot(NamedTuple):
    """What is drawn for one pulse."""

    band: list[QPointF]
    """Way between the half values of the pulse."""
    tail: list[QPointF]
    at: QPointF | None
    """Marked place, ``None`` if it is not on this way at the moment."""
    color: str
    text: str
    main: bool
    place: int
    """Place of the text: 0 above the dot, 1 below it, 2 further above ..."""
    strength: float
    """0 … 1, how strongly the band of the pulse is drawn."""
    ring: bool = False
    """Mark of a place where two pulses overlap."""


class Overlap(NamedTuple):
    """Two pulses of one wavelength at the same place that run in the same direction."""

    part_id: str
    channel: int
    strong_w: float
    weak_w: float
    delay_ns: float
    """Time between them."""
    at: QPointF


class _Seen(NamedTuple):
    """A pulse of the present moment inside a part."""

    channel: int
    part_id: str
    entrance: str
    exit: str
    time_ns: float
    """Time since the entrance."""
    width_ns: float
    power_w: float
    main: bool
    at: QPointF


class MarkerItem(QGraphicsItem):
    """The followed light: dots, always of the same size on the screen."""

    def __init__(self) -> None:
        super().__init__()
        self.setZValue(5)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.dots: list[Dot] = []
        self.zoom = 1.0
        self.hide()

    def show_dots(self, dots: list[Dot], scale: float) -> None:
        """Show the pulses of the present moment."""
        self.prepareGeometryChange()
        self.dots, self.zoom = dots, 1 / max(scale, 1e-3)
        self.setVisible(bool(dots))
        self.update()

    def boundingRect(self) -> QRectF:  # Qt API
        """Box around everything drawn."""
        points = [p for d in self.dots for p in (*d.band, *d.tail)]
        if not points:
            return QRectF()
        k = 140 * self.zoom
        return QPolygonF(points).boundingRect().adjusted(-k, -k, k, k)

    def shape(self) -> QPainterPath:  # Qt API
        """Clicks go to the part below."""
        return QPainterPath()

    def paint(
        self, q: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None
    ) -> None:  # Qt API
        """Pulse with its real length, tail, dot and text; the main pulses on top."""
        del option, widget
        k = self.zoom
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        line, cap, join = Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin
        dots = sorted(self.dots, key=lambda x: x.main)
        q.setBrush(Qt.BrushStyle.NoBrush)
        for d in dots:
            glow = QColor(d.color)
            for points, wide, alpha in ((d.tail, 2.5, 120), (d.band, 13 if d.main else 6, 105)):
                if len(points) > 1:
                    glow.setAlpha(round(alpha * d.strength))
                    q.setPen(QPen(glow, wide * k, line, cap, join))
                    q.drawPolyline(QPolygonF(points))
        for d in dots:
            if d.at is None:
                continue
            color = QColor(d.color)
            size = (7 if d.main else 4.5) * k
            if d.ring:
                q.setPen(QPen(color, 2.5 * k))
                q.setBrush(Qt.BrushStyle.NoBrush)
                q.drawEllipse(d.at, 13 * k, 13 * k)
                self._label(q, d, color)
                continue
            q.setPen(QPen(QColor("white"), (2 if d.main else 1) * k))
            q.setBrush(color)
            q.drawEllipse(d.at, size, size)
            if d.text:
                self._label(q, d, color)

    def _label(self, q: QPainter, d: Dot, color: QColor) -> None:
        assert d.at is not None
        k = self.zoom
        font = QFont(q.font())
        font.setPixelSize(max(round((12 if d.main else 10) * k), 1))
        font.setBold(d.main)
        q.setFont(font)
        wide, high = (
            (92 * k, (4 + 15 * (d.text.count("\n") + 1)) * k) if d.main else (52 * k, 14 * k)
        )
        if d.ring:
            wide = 150 * k
        away = 12 * k + d.place // 2 * (high + 3 * k)
        if d.place % 2 == 0:
            away = -away - high
        box = QRectF(d.at.x() - wide / 2, d.at.y() + away, wide, high)
        q.setPen(Qt.PenStyle.NoPen)
        if not d.main:
            color = color.lighter(125)
        q.setBrush(color)
        q.drawRoundedRect(box, 4 * k, 4 * k)
        q.setPen(QColor("white" if color.lightnessF() < 0.6 else "black"))
        q.drawText(box, Qt.AlignmentFlag.AlignCenter, d.text)


def time_text(ns: float) -> str:
    """Time with a resolution of 0.1 ns."""
    return f"{ns:.1f} ns" if ns < 1e4 else f"{ns / 1e3:.4f} µs"


def distance_text(m: float) -> str:
    """Distance with a resolution of 1 cm, for long ways 1 m."""
    return f"{m:.2f} m" if m < 1000 else f"{m / 1e3:.3f} km"


def _dbm(power_w: float) -> str:
    return f"{10 * math.log10(max(power_w * 1e3, 1e-15)):.1f} dBm"


@dataclass
class _Tree:
    """All ways of one wavelength: the followed one first, then the light that leaves it."""

    channel: int
    route: Route
    trails: list[Trail]
    pulses: dict[Port, Pulse]
    peaks: dict[Port, float]
    """Highest power behind every BOA or source [W]."""


@dataclass
class Follower:
    """The followed wavelengths, their ways and the clock of the animation."""

    canvas: Canvas
    result: BenchResult | None = None
    channels: tuple[int, ...] = ()
    goal: str | None = None
    mark: str = "middle"
    """Marked place of the pulse: start, middle or end."""
    weakest_w: float | None = 1e-8
    """Light beside the way is followed down to this peak power, ``None`` = not at all."""
    every: bool = False
    """Reflect mode: all pulses that are on the way at the same time, not only the followed one."""
    distance: bool = False
    """The dots show the travelled distance instead of the time."""
    overlaps: list[Overlap] = field(default_factory=list)
    """Reflect mode: pulses that are at the same place at the moment, strongest first."""
    trees: list[_Tree] = field(default_factory=list)
    lap: int = 0
    """Drive pulse with which the followed light started."""
    since: float = 0.0
    """Time since the start of the way [ns]."""
    passing: list[tuple[float, float]] = field(default_factory=list)
    """Times on the ways at which a pulse runs over a detector: first light and last light."""
    exact: tuple[int, int, float] | None = None
    """Slider, drive pulse and exact time, while the clock belongs to the followed light."""
    _key: object = None
    _whole: dict[tuple[int, str, str, int], tuple[Array, Array]] = field(default_factory=dict)

    @property
    def routes(self) -> list[Route]:
        """The followed way of every wavelength."""
        if self.result is None:
            return []
        found = [find_route(self.result, k, self.goal) for k in self.channels]
        return [x for x in found if x is not None]

    @property
    def active(self) -> bool:
        """Whether there is light to follow."""
        return bool(self.trees)

    def forget(self) -> None:
        """Something on the canvas has moved: draw the ways again at the next moment."""
        self._key = None

    def update(self, shot: int) -> None:
        """Ways for a drive pulse (its form decides where the pulses start and end)."""
        r = self.result
        key = (id(r), self.channels, self.goal, self.mark, self.weakest_w, shot)
        if key == self._key:
            return
        self._key, self.trees = key, []
        self._whole.clear()
        if r is None:
            return
        for k in self.channels:
            route = find_route(r, k, self.goal)
            tree = self._tree(r, k, route, shot) if route is not None else None
            if tree is not None:
                self.trees.append(tree)
        self.passing = [
            x for tree in self.trees for trail in tree.trails if (x := self._passing(tree, trail))
        ]

    def _front(self, tree: _Tree, trail: Trail, moment: float) -> float:
        """Time on a way that the front of the pulse has reached (half of the peak power)."""
        hop = trail.route.hops[trail.legs[trail.leg_at(trail.place_of(moment))[0]].hop]
        pulse = tree.pulses[hop.emitter]
        return moment + float(getattr(pulse, self.mark)) - pulse.start

    def _passing(self, tree: _Tree, trail: Trail) -> tuple[float, float] | None:
        """Time in which a pulse runs over the detector at the end of a way."""
        r = self.result
        assert r is not None
        hop = trail.route.hops[-1]
        part = r.net.bench.parts[hop.part_id]
        if part.kind not in DETECTORS:
            return None
        pulse = tree.pulses[hop.emitter]
        ref = float(getattr(pulse, self.mark))
        edge = max(pulse.width / 2, 2.0)
        coax = float(part["coax_m"]) * COAX_NS_PER_M if part.kind == "photodiode" else 0.0
        arrival = float(trail.times[-1])
        return arrival + pulse.start - ref - edge, arrival + pulse.end - ref + edge + coax

    def _tree(self, r: BenchResult, k: int, route: Route, shot: int) -> _Tree | None:
        shift = offsets(r, route, k, shot, self.mark)
        legs = self.canvas.legs(route, k)
        if not legs:
            return None
        end = None
        if route.closed:
            end = max(round(route.total_ns / r.period_ns), 1) * r.period_ns
        main = Trail.of(route, legs, shift, end_ns=end)
        trails = [main]
        if self.weakest_w is not None:
            starts = {
                (h.part_id, h.entrance, h.start_ns): lag
                for h, lag in zip(route.hops, main.lags, strict=True)
            }
            for side in side_ways(r, route, k, shot, self.weakest_w):
                first = side.hops[0]
                begin = (first.part_id, first.entrance, first.start_ns)
                legs = self.canvas.legs(side, k)
                if not legs:
                    continue
                trail = Trail.of(side, legs, shift, starts.get(begin, 0.0))
                trails.append(trail)
                for h, lag in zip(side.hops, trail.lags, strict=True):
                    starts.setdefault((h.part_id, h.entrance, h.start_ns), lag)
        emitters = {h.emitter for h in route.hops}
        peaks = {}
        for e in emitters:
            data = r.emitters[e].data
            peaks[e] = float(np.max(data[min(shot, data.shape[0] - 1), k]))
        return _Tree(k, route, trails, {e: pulse_of(r, e, k, shot) for e in emitters}, peaks)

    # ------------------------------------------------------------------ clock
    def _length(self) -> float:
        """Time from one start of the way to the next one that is shown.

        On a way to a detector the pulse first runs over it completely.
        """
        tree = self.trees[0]
        end = float(tree.trails[0].times[-1])
        passing = None if tree.route.closed else self._passing(tree, tree.trails[0])
        return max(end, passing[1]) if passing else end

    def _moments(self, tree: _Tree) -> list[float]:
        """Times on the ways: of the present pulse, and of the one before it."""
        if self.every:
            r = self.result
            assert r is not None
            last = max(float(x.times[-1]) for x in tree.trails) + 50.0
            newest = math.ceil(-self.since / r.period_ns)
            oldest = min(math.floor((last - self.since) / r.period_ns), self.lap)
            many = max(MAX_DOTS // len(tree.trails), 1)
            numbers = [0, *(j for j in range(newest, oldest + 1) if j)]
            return [self.since + j * r.period_ns for j in numbers[:many]]
        older = tree.route.closed and self.lap > 0
        return [self.since, self.since + self._length()] if older else [self.since]

    def start_ns(self) -> float:
        """Marked place of the pulse at the start of the way, after the drive pulse."""
        tree = self.trees[0]
        return float(getattr(tree.pulses[tree.route.start], self.mark))

    def begin(self, lap: int) -> None:
        """Back to the start of the way."""
        self.lap, self.since = lap, 0.0

    def _tempo(self, trail: Trail, s: float) -> tuple[float, float]:
        """Own speed of the part at a place of a way, and the place where another speed begins."""

        def tempo(leg: int) -> float:
            item = self.canvas.items_of.get(trail.route.hops[trail.legs[leg].hop].part_id)
            return item.part.tempo if item is not None else 1.0

        first, _share = trail.leg_at(s)
        here = tempo(first)
        for i in range(first + 1, len(trail.legs)):
            if tempo(i) != here:
                return here, float(trail.ends[i - 1])
        return here, trail.length

    def step(self, speed: float) -> None:
        """Next picture: the fastest dot moves ``speed`` times ``TRACK_PX``.

        While a pulse runs over a detector, the clock is so slow that this takes ``PASS_STEPS``
        pictures.

        A part with an own speed changes this while a followed pulse is in it; with two pulses in
        such parts the slower speed counts.
        """
        r = self.result
        assert r is not None
        own, stops = [], []
        for tree in self.trees:
            trail = tree.trails[0]
            for moment in self._moments(tree):
                if trail.times[0] <= moment < trail.times[-1]:
                    tempo, end = self._tempo(trail, trail.place_of(moment))
                    own.append(tempo)
                    stops.append(trail.time_at(end) - moment)
        speed *= min((x for x in own if x != 1.0), default=1.0)
        steps = []
        for tree in self.trees:
            for moment, trail in itertools.product(self._moments(tree), tree.trails):
                if trail.times[0] <= moment < trail.times[-1]:
                    s = min(trail.place_of(moment) + TRACK_PX * speed, trail.length)
                    steps.append(trail.time_at(s) - moment)
                elif 0 < trail.times[0] - moment < r.period_ns:
                    steps.append(float(trail.times[0]) - moment)  # do not miss its start
                # the front of the pulse runs as smoothly as the dot, so it is seen how it parts
                front = self._front(tree, trail, moment)
                if trail.times[0] <= front < trail.times[-1]:
                    s = min(trail.place_of(front) + TRACK_PX * speed, trail.length)
                    steps.append(trail.time_at(s) - front)
                elif 0 < trail.times[0] - front < r.period_ns:
                    steps.append(float(trail.times[0]) - front)
        for moment in {x for tree in self.trees for x in self._moments(tree)}:
            for first, last in self.passing:
                if moment < first - 1e-6:
                    steps.append(first - moment)
                elif moment < last:
                    steps.append(min((last - first) / PASS_STEPS * speed, last - moment + 1e-6))
        self.since += max(min([*steps, *(x for x in stops if x > 0)], default=0.0), 1e-7)
        if self.since >= self._length() - 1e-7:
            route = self.trees[0].route
            laps = max(round(route.total_ns / r.period_ns), 1) if route.closed else 1
            self.begin(min(self.lap + laps, r.shots - 1))

    def set_time(self, shot: int, t_ns: float) -> None:
        """Another moment was chosen: follow the light that started last."""
        r = self.result
        assert r is not None
        now = shot * r.period_ns + t_ns - self.start_ns()
        self.lap = max(min(math.floor(now / r.period_ns), r.shots - 1), 0)
        self.since = now - self.lap * r.period_ns

    def absolute(self) -> float:
        """Time since the first drive pulse [ns]."""
        assert self.result is not None
        return self.lap * self.result.period_ns + self.start_ns() + self.since

    # ------------------------------------------------------------------ picture
    def dots(self) -> list[Dot]:
        """All pulses of the present moment."""
        out = []
        r = self.result
        assert r is not None
        seen: list[_Seen] = []
        for number, tree in enumerate(self.trees):
            color = self.canvas.colors[tree.channel]
            name = f"{r.lines[tree.channel]:.6g} nm"
            for n, moment in enumerate(self._moments(tree)):
                for i, trail in enumerate(tree.trails):
                    dot = self._dot(tree, trail, moment, i == 0, color, name, number)
                    if dot is not None:
                        if self.every and n and i == 0:
                            dot = dot._replace(text="")  # only the followed pulse has a name
                        out.append(dot)
                        if self.every and dot.at is not None:
                            seen += self._seen(tree, trail, moment, i == 0, dot.at)
        self.overlaps = self._overlaps(seen)
        if self.every and sum(d.at is not None for d in out) > MAX_LABELS:
            out = [d if d.main else d._replace(text="") for d in out]
        shown: list[Overlap] = []
        for x in self.overlaps:  # one ring per place, for its strongest pair
            if all(x.at != y.at for y in shown):
                shown.append(x)
        for x in shown[:4]:
            text = f"{_dbm(x.strong_w)} and {_dbm(x.weak_w)}"
            out.append(Dot([], [], x.at, "#d55e00", text, False, 1, 1.0, ring=True))
        return out

    def _seen(
        self, tree: _Tree, trail: Trail, moment: float, main: bool, at: QPointF
    ) -> list[_Seen]:
        """The pulse, if it is inside a part with a length."""
        i, share = trail.leg_at(trail.place_of(moment))
        leg = trail.legs[i]
        hop = trail.route.hops[leg.hop]
        long = hop.end_ns - hop.start_ns
        if long < 0.01 or hop.last or hop.turn is not None:
            return []
        inside = leg.share_a + share * (leg.share_b - leg.share_a)
        power = tree.peaks[hop.emitter] * hop.gain_in * (hop.gain_out / hop.gain_in) ** inside
        width = tree.pulses[hop.emitter].width
        return [
            _Seen(
                tree.channel,
                hop.part_id,
                hop.entrance,
                hop.exit,
                inside * long,
                width,
                power,
                main,
                at,
            )
        ]

    @staticmethod
    def _overlaps(seen: list[_Seen]) -> list[Overlap]:
        """Pairs of pulses that overlap at the moment, at least one of them beside the way."""
        groups: dict[tuple[int, str, str, str], list[_Seen]] = {}
        for x in seen:
            groups.setdefault((x.channel, x.part_id, x.entrance, x.exit), []).append(x)
        out = []
        for group in groups.values():
            strongest = max(group, key=lambda x: x.power_w)
            for x in group:
                late = x.time_ns - strongest.time_ns
                if x is strongest or (x.main and strongest.main):
                    continue
                if abs(late) < (x.width_ns + strongest.width_ns) / 2:
                    out.append(
                        Overlap(
                            x.part_id, x.channel, strongest.power_w, x.power_w, -late, strongest.at
                        )
                    )
        return sorted(out, key=lambda x: -x.weak_w)

    def travelled_m(self, trail: Trail, moment: float) -> float:
        """Distance in fibers and gratings from the start of the way [m]."""
        r = self.result
        assert r is not None
        i, share = trail.leg_at(trail.place_of(moment))
        leg = trail.legs[i]
        inside = leg.share_a + share * (leg.share_b - leg.share_a)
        way = 0.0
        for n, hop in enumerate(trail.route.hops[: leg.hop + 1]):
            part = r.net.bench.parts[hop.part_id]
            if part.kind in FIBERS:
                long = part.length_m
            else:
                long = (hop.end_ns - hop.start_ns) / SimParams().ns_per_m
            way += long * (inside if n == leg.hop else 1.0)
        return way

    def _whole_peak(self, tree: _Tree, hop: Hop, since: float, shot: int, inside: float) -> float:
        """Peak power of the whole pulse with all wavelengths and the ASE [W]."""
        r = self.result
        assert r is not None
        key = (tree.channel, hop.part_id, hop.entrance, shot)
        if key not in self._whole:
            t, power = r.signal(hop.part_id, shot, hop.entrance)
            self._whole[key] = (t, np.nan_to_num(power).sum(axis=0))
        t, y = self._whole[key]
        pulse = tree.pulses[hop.emitter]
        middle, reach = hop.start_ns - since + pulse.middle, max(pulse.width, 1.0)
        near = np.abs(np.nan_to_num(t, nan=np.inf) - middle) <= reach
        if not near.any():
            return 0.0
        return float(y[near].max()) * (hop.gain_out / hop.gain_in) ** inside

    def _dot(
        self,
        tree: _Tree,
        trail: Trail,
        moment: float,
        main: bool,
        color: str,
        name: str,
        place: int,
    ) -> Dot | None:
        first, last = float(trail.times[0]), float(trail.times[-1])
        s = trail.place_of(moment)
        hop = trail.route.hops[trail.legs[trail.leg_at(s)[0]].hop]
        pulse = tree.pulses[hop.emitter]
        ahead = self._front(tree, trail, moment)
        behind = ahead - pulse.width
        if ahead <= first or behind >= last:
            return None
        loss_db = 10 * math.log10(max(hop.gain_in, 1e-30))
        strength = 1.0 if main else min(max(1 + loss_db / 60, 0.25), 1.0)
        band = trail.part(trail.place_of(behind), trail.place_of(ahead))
        if not first <= moment < last:
            return Dot(band, [], None, color, "", main, place, strength)
        text = f"{loss_db:.0f} dB"
        if main:
            now = time_text(self.start_ns() + moment)
            if self.distance:
                now = distance_text(self.travelled_m(trail, moment))
            text = f"{name}\n{now}\n{self._peak_text(tree, trail, moment)}"
        if not main and hop.gain_out < hop.gain_in and trail.leg_at(s)[1] > 0.5:
            text = f"{10 * math.log10(max(hop.gain_out, 1e-30)):.0f} dB"
        tail = trail.part(s - TAIL_PX, s)
        return Dot(band, tail, trail.point(s), color, text, main, place, strength)

    def _powers(self, tree: _Tree, trail: Trail, moment: float) -> tuple[Hop, float, float, float]:
        """Part, share of the way through it, peak power of the wavelength and of the whole pulse."""
        r = self.result
        assert r is not None
        i, share = trail.leg_at(trail.place_of(moment))
        leg = trail.legs[i]
        hop = trail.route.hops[leg.hop]
        inside = leg.share_a + share * (leg.share_b - leg.share_a)
        # the light was amplified last in this drive pulse
        since = min(h.start_ns for h in trail.route.hops if h.emitter == hop.emitter)
        shot = min(self.lap + round(since / r.period_ns), r.shots - 1)
        power = peak_after(r, hop, tree.channel, shot, inside)
        whole = self._whole_peak(tree, hop, since, shot, inside)
        return hop, inside, power, max(whole, power)

    def _peak_text(self, tree: _Tree, trail: Trail, moment: float) -> str:
        return power_text(self._powers(tree, trail, moment)[3])

    def places(self) -> list[Place]:
        """Where the main pulse of every wavelength is."""
        r = self.result
        assert r is not None
        out = []
        for tree in self.trees:
            trail = tree.trails[0]
            moments = [x for x in self._moments(tree) if trail.times[0] <= x < trail.times[-1]]
            if not moments and not tree.route.closed and self.since >= trail.times[-1]:
                moments = [float(trail.times[-1])]  # the rest of the pulse runs over the detector
            if not moments:
                continue
            hop, inside, power, whole = self._powers(tree, trail, moments[0])
            way = self.travelled_m(trail, moments[0])
            width = tree.pulses[hop.emitter].width
            out.append(Place(tree.channel, hop.part_id, inside, power, width, whole, way))
        return out


class Place(NamedTuple):
    """Place of a followed pulse."""

    channel: int
    part_id: str
    share: float
    """Share of the way through the part."""
    peak_w: float
    width_ns: float
    whole_w: float
    """Peak power of the whole pulse with all wavelengths and the ASE."""
    travelled_m: float
    """Distance since the start of the way."""
