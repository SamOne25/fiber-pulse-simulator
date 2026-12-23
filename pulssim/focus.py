"""Focus on one part: the times at which its light comes, and a clock that hurries in between."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from pulssim.bench import COAX_NS_PER_M
from pulssim.power import inner_port, part_ports

if TYPE_CHECKING:
    from pulssim.bench import BenchResult

__all__ = ["FAST_PICTURES", "SLOW_PICTURES", "Visit", "next_moment", "visits"]

FAST_PICTURES = 25
"""Pictures for the rest of the period, about one second."""
SLOW_PICTURES = 90
"""Pictures for the light at the part, at normal speed."""
WEAKEST = 0.03
"""Light below this share of the strongest one at a port does not count."""


class Visit(NamedTuple):
    """Time in which light is at a part."""

    start_ns: float
    end_ns: float
    peak_ns: float
    """Moment with the most light."""


def visits(
    r: BenchResult, part_id: str, shot: int, first_ns: float, channels: tuple[int, ...] = ()
) -> list[Visit]:
    """All visits of light in one period that begins at ``first_ns`` after the drive pulse.

    Args:
        r: The simulation.
        part_id: The part to look at.
        shot: Drive pulse.
        first_ns: Start of the period.
        channels: Only these wavelengths; empty = all light.
    """
    found: list[tuple[float, float, float, float]] = []  # start, end, peak time, power
    for side in part_ports(r, part_id):
        port = inner_port(r, (part_id, side))
        for at in (port, r.net.partner.get(port)):  # light into the part and out of it
            if at is None:
                continue
            t, power = r.signal(at[0], shot, at[1])
            if not t.size:
                continue
            y = np.nan_to_num(power[list(channels)] if channels else power).sum(axis=0)
            top = float(y.max())
            if top <= 0:
                continue
            lit = np.flatnonzero(y > WEAKEST * top)
            gaps = np.flatnonzero(np.diff(t[lit]) > 5.0)
            for piece in np.split(lit, gaps + 1):
                best = piece[int(np.argmax(y[piece]))]
                a, b = float(t[piece[0]]), float(t[piece[-1]])
                found.append((a, b, float(t[best]), float(y[best])))
    trace = r.traces.get(part_id)
    if trace is not None:  # a BOA is worth a look as long as it is driven
        on = np.flatnonzero(trace.level > 0.02)
        if on.size:
            a, b = float(trace.t_ns[on[0]]), float(trace.t_ns[on[-1]])
            strongest = max((x[3] for x in found), default=0.0)
            found.append((a, b, (a + b) / 2, strongest / 2))
    if not found:
        return []
    part = r.net.bench.parts[part_id]
    cable = float(part["coax_m"]) * COAX_NS_PER_M if part.kind == "photodiode" else 0.0
    limit = 1e-4 * max(x[3] for x in found)
    spans = []
    for a, b, peak, power_w in found:
        if power_w < limit:
            continue
        pad = max(2.0, 0.1 * (b - a))
        shift = math.floor((a - pad - first_ns) / r.period_ns) * r.period_ns
        spans.append((a - pad - shift, b + pad + cable - shift, peak - shift, power_w))
    out: list[tuple[float, float, float, float]] = []
    for a, b, peak, power_w in sorted(spans):
        if out and a <= out[-1][1]:
            old = out[-1]
            best = (peak, power_w) if power_w > old[3] else old[2:]
            out[-1] = (old[0], max(old[1], b), *best)
        else:
            out.append((a, b, peak, power_w))
    last = first_ns + r.period_ns
    return [Visit(a, min(b, last), min(peak, last)) for a, b, peak, _w in out]


def next_moment(
    times: list[Visit], t_ns: float, period_ns: float, speed: float, pause: bool
) -> tuple[float, bool]:
    """Next time of the animation, and whether it stops there.

    Without ``pause`` the light at the part is shown slowly, otherwise the clock runs fast to the
    moment with the most light. In both cases the rest of the period goes by fast.
    """
    eps = 1e-6
    fast = t_ns + period_ns / FAST_PICTURES
    if pause:
        peak = next((v.peak_ns for v in times if v.peak_ns > t_ns + eps), None)
        return (peak, True) if peak is not None and peak <= fast else (fast, False)
    for v in times:
        if v.start_ns - eps <= t_ns < v.end_ns - eps:
            return min(t_ns + (v.end_ns - v.start_ns) / SLOW_PICTURES * speed, v.end_ns), False
    start = next((v.start_ns for v in times if v.start_ns > t_ns), math.inf)
    return min(fast, start), False
