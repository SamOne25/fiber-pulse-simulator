"""The way of one wavelength through the setup: from a BOA round the loop, or to a detector."""

from __future__ import annotations

import heapq
import itertools
import math
from typing import NamedTuple

import numpy as np

from pulssim.bench import DETECTORS, FIBERS, GRATINGS, BenchResult, Port

__all__ = [
    "Hop",
    "Pulse",
    "Route",
    "destinations",
    "find_route",
    "offsets",
    "peak_after",
    "pulse_of",
    "side_ways",
]

WEAKEST = 1e-12
"""Exits with a smaller share of the light are not followed."""
MAX_SIDE_WAYS = 40


class Hop(NamedTuple):
    """Passage through one part."""

    part_id: str
    """Part of the simulation; the fibers of a BOA or mirror are parts of their own there."""
    entrance: str
    exit: str
    turn: int | None
    """Number of the grating (from port a) that sends the light back."""
    start_ns: float
    """Time since the light left the first BOA or source."""
    end_ns: float
    emitter: Port
    """Output of the BOA or source where this light was amplified last."""
    gain_in: float
    gain_out: float
    """Share of the light of the emitter that is left before and after the part."""
    last: bool = False
    """The light stays in this part (detector, or a BOA without current)."""


class Route(NamedTuple):
    """Way of one followed wavelength."""

    start: Port
    hops: tuple[Hop, ...]
    closed: bool
    """The light comes back to its start."""

    @property
    def total_ns(self) -> float:
        """Time for the whole way."""
        return self.hops[-1].end_ns if self.hops else 0.0


_Exit = tuple[str, float, float, int | None]
"""Exit, share of the light, time [ns], number of the grating that reflects."""


def _exits(r: BenchResult, port: Port, channel: int) -> list[_Exit]:
    """Ways out of a part: (exit, share, time [ns], number of the grating that reflects)."""
    part = r.net.bench.parts[port[0]]
    if part.kind == "boa":
        return [("b" if port[1] == "a" else "a", 1.0, 0.0, None)]
    if part.kind in ("source", *DETECTORS):
        return []
    out = []
    for i, (exit_, gain, delay, _smear) in enumerate(r.net.scatter(part, port[1])):
        turn = None
        if part.kind in GRATINGS and exit_ == port[1]:
            turn = i if port[1] == "a" else len(part.gratings) - 1 - i
        out.append((exit_, float(gain[channel]), float(delay[channel]), turn))
    return out


def _search(r: BenchResult, channel: int, start: Port, goal: str | None) -> Route | None:
    """Way with the lowest loss from an output to a detector, or back to the output."""
    count = itertools.count()
    queue: list[tuple[float, int, Port]] = [(0.0, next(count), start)]
    cost = {start: 0.0}
    came: dict[Port, tuple[Port, Port, str, float, float, int | None]] = {}
    done: set[Port] = set()
    last: tuple[Port, Port, str, float, float, int | None] | None = None
    while queue:
        loss, _n, port = heapq.heappop(queue)
        if port in done:
            if port == start and goal is None:
                last = came[start]
                break
            continue
        done.add(port)
        entrance = r.net.partner.get(port)
        if entrance is None:
            continue
        if entrance[0] == goal:
            last = (port, entrance, entrance[1], 1.0, 0.0, None)
            break
        for exit_, share, delay, turn in _exits(r, entrance, channel):
            if share < WEAKEST:
                continue
            to = (entrance[0], exit_)
            new = loss - math.log(share)
            back = to == start and goal is None
            if back and (start not in came or new < cost[start]):
                cost[start] = new
            elif back or new >= cost.get(to, math.inf):
                continue
            cost[to] = new
            came[to] = (port, entrance, exit_, share, delay, turn)
            heapq.heappush(queue, (new, next(count), to))
    if last is None:
        return None
    chain = [last]
    while chain[-1][0] != start:
        chain.append(came[chain[-1][0]])
    hops: list[Hop] = []
    emitter, gain, time = start, 1.0, 0.0
    for _from, entrance, exit_, share, delay, turn in reversed(chain):
        after = gain * share
        hops.append(
            Hop(entrance[0], entrance[1], exit_, turn, time, time + delay, emitter, gain, after)
        )
        time += delay
        gain = after
        if r.net.bench.parts[entrance[0]].kind == "boa":
            emitter, gain = (entrance[0], exit_), 1.0
    return Route(start, tuple(hops), goal is None)


def find_route(r: BenchResult, channel: int, goal: str | None = None) -> Route | None:
    """Way of a followed wavelength with the lowest loss.

    Args:
        r: The simulated setup.
        channel: Number of the wavelength in ``r.lines``.
        goal: Id of a detector; ``None`` = once round the loop.

    Returns:
        ``None`` if there is no such way.
    """
    starts = [(p.id, side) for p in r.net.boas for side in "ba"]
    starts += [(p.id, "b") for p in r.net.sources]
    found = [x for s in starts if (x := _search(r, channel, s, goal)) is not None]
    # equal ways (the same loop seen from both sides of a BOA): the first one stays
    return min(
        found,
        key=lambda x: round(-sum(math.log10(h.gain_out / h.gain_in) for h in x.hops), 6),
        default=None,
    )


def destinations(r: BenchResult, channel: int) -> list[str]:
    """Detectors that light of a wavelength reaches."""
    ids = [p.id for p in r.net.bench.parts.values() if p.kind in DETECTORS]
    return [x for x in ids if find_route(r, channel, x) is not None]


def side_ways(
    r: BenchResult, main: Route, channel: int, shot: int, weakest_w: float = 1e-8
) -> list[Route]:
    """Light that leaves the way at couplers, gratings and reflecting parts, strongest first.

    Args:
        r: The simulated setup.
        main: The followed way.
        channel: Number of the wavelength.
        shot: Drive pulse that decides whether a BOA amplifies the light or absorbs it.
        weakest_w: The light is followed until its peak power falls below this value [W].
    """
    if not main.hops:
        return []
    count = itertools.count()
    # (-peak power, number, time, entrance, exit, emitter, gain)
    queue: list[tuple[float, int, float, Port, _Exit, Port, float]] = []
    limit = max(main.total_ns, r.period_ns)
    peaks = {}
    for h in main.hops:
        data = r.emitters[h.emitter].data
        peaks[h.emitter] = float(np.max(data[min(shot, data.shape[0] - 1), channel]))

    def leave(time: float, at: Port, way: _Exit, emitter: Port, gain: float) -> None:
        power = peaks[emitter] * gain * way[1]
        if power >= weakest_w:
            heapq.heappush(queue, (-power, next(count), time, at, way, emitter, gain))

    for h in main.hops:
        at = (h.part_id, h.entrance)
        if r.net.bench.parts[h.part_id].kind == "boa":
            continue
        for way in _all_exits(r, at, channel):
            if (way[0], way[3]) != (h.exit, h.turn):
                leave(h.start_ns, at, way, h.emitter, h.gain_in)
    out: list[Route] = []
    while queue and len(out) < MAX_SIDE_WAYS:
        _power, _n, time, at, way, emitter, gain = heapq.heappop(queue)
        start = at
        hops: list[Hop] = []
        while True:
            exit_, share, delay, turn = way
            after = gain * share
            hops.append(Hop(*at, exit_, turn, time, time + delay, emitter, gain, after))
            gain, time = after, time + delay
            target = r.net.partner.get((at[0], exit_))
            if target is None or peaks[emitter] * gain < weakest_w or time > limit:
                break
            at = target
            kind = r.net.bench.parts[at[0]].kind
            if kind == "boa":
                ways = [(_other(at[1]), _gate(r, at[0], shot, main, time), 0.0, None)]
            else:
                ways = sorted(_all_exits(r, at, channel), key=lambda x: -x[1])
            passes = kind in (*FIBERS, *GRATINGS)  # the light fades away behind them
            if not ways or (not passes and peaks[emitter] * gain * ways[0][1] < weakest_w):
                hops.append(Hop(*at, at[1], None, time, time, emitter, gain, gain, last=True))
                break
            for other in ways[1:]:
                leave(time, at, other, emitter, gain)
            way = ways[0]
        out.append(Route(start, tuple(hops), closed=False))
    return out


def _other(side: str) -> str:
    return "b" if side == "a" else "a"


def _all_exits(r: BenchResult, port: Port, channel: int) -> list[_Exit]:
    """Exits of a part with the light thrown back at its surface."""
    back = r.net.stray(r.net.bench.parts[port[0]], port[1])
    ways = [x for x in _exits(r, port, channel) if x[1] >= WEAKEST]
    return ways + [(x[0], float(x[1][channel]), 0.0, None) for x in back]


def _gate(r: BenchResult, boa: str, shot: int, main: Route, time: float) -> float:
    """Gain of a BOA for light that arrives some time after the start of the way."""
    trace = r.traces[boa]
    when = r.middle(main.start) + time - float(trace.t_ns[0])
    t = when % r.period_ns + float(trace.t_ns[0])
    if t > float(trace.t_ns[-1]):
        return 0.0
    row = trace.gain_db[min(shot, trace.gain_db.shape[0] - 1)]
    return float(10 ** (np.interp(t, trace.t_ns, row) / 10))


class Pulse(NamedTuple):
    """Pulse of one wavelength behind a BOA or source, after the drive pulse [ns]."""

    start: float
    """Half of the peak power is reached."""
    middle: float
    end: float

    @property
    def width(self) -> float:
        """Full width at half maximum [ns]."""
        return self.end - self.start


def pulse_of(r: BenchResult, emitter: Port, channel: int, shot: int) -> Pulse:
    """The strongest pulse of a wavelength between its half values."""
    e = r.emitters[emitter]
    y = np.asarray(e.data[min(shot, e.data.shape[0] - 1), channel], dtype=float)
    top = int(np.argmax(y))
    half = y[top] / 2
    if half <= 0:
        return Pulse(0.0, 0.0, 0.0)
    below = np.flatnonzero(y < half)
    before, after = below[below < top], below[below > top]
    first, last = float(e.t[0]), float(e.t[-1])
    if before.size:
        i = int(before[-1])
        first = float(e.t[i]) + e.dt * float((half - y[i]) / (y[i + 1] - y[i]))
    if after.size:
        i = int(after[0])
        last = float(e.t[i]) - e.dt * float((half - y[i]) / (y[i - 1] - y[i]))
    return Pulse(first, (first + last) / 2, last)


def offsets(r: BenchResult, route: Route, channel: int, shot: int, mark: str) -> dict[Port, float]:
    """Time by which the marked place of the pulse behind every BOA differs from the way alone.

    A BOA cuts and forms the pulse, so its start, middle and end shift there. ``mark`` is the name of
    the marked place in :class:`Pulse`.
    """
    first = float(getattr(pulse_of(r, route.start, channel, shot), mark))
    out = {route.start: 0.0}
    for h in route.hops:
        if h.emitter not in out:
            ref = float(getattr(pulse_of(r, h.emitter, channel, shot), mark))
            time = first + h.start_ns
            out[h.emitter] = round((time - ref) / r.period_ns) * r.period_ns + ref - time
    return out


def peak_after(r: BenchResult, hop: Hop, channel: int, shot: int, share: float) -> float:
    """Peak power [W] at a place inside a part (``share`` 0 … 1 of the way through it)."""
    data = r.emitters[hop.emitter].data
    peak = float(np.max(data[min(shot, data.shape[0] - 1), channel]))
    return peak * hop.gain_in * (hop.gain_out / hop.gain_in) ** share
