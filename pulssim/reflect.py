"""Where thrown back or branched off light meets the followed pulse again."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from pulssim.route import find_route, offsets, pulse_of, side_ways

if TYPE_CHECKING:
    from pulssim.bench import BenchResult

__all__ = ["Meeting", "meetings"]


class Meeting(NamedTuple):
    """Light beside the way of one wavelength."""

    channel: int
    origin: str
    """Part at which it left the way."""
    thrown_back: bool
    """Reflected there; otherwise it took another exit."""
    peak_w: float
    """Peak power behind this part."""
    part_id: str
    """First part that it passes in the same direction as the main pulse, "" = none."""
    toward: str
    """Exit of this part."""
    delay_ns: float
    """Time after the nearest main pulse there, within half a drive period."""
    main_w: float
    """Peak power of the main pulse at the entrance of this part."""
    side_w: float
    overlap: bool
    """The two pulses are at the same place at the same time."""


def meetings(r: BenchResult, channel: int, shot: int, weakest_w: float) -> list[Meeting]:
    """All light beside the way of a wavelength, strongest first.

    Two pulses that run in the same direction keep their distance, so one value per way is enough.
    With a harmonic (several pulses on the way) the next main pulse can be another one.
    """
    route = find_route(r, channel)
    if route is None:
        return []
    shift = offsets(r, route, channel, shot, "middle")
    pulses = {e: pulse_of(r, e, channel, shot) for e in {h.emitter for h in route.hops}}
    peaks = {
        e: float(r.emitters[e].data[min(shot, r.emitters[e].data.shape[0] - 1), channel].max())
        for e in pulses
    }
    main = {(h.part_id, h.entrance, h.exit): h for h in route.hops}
    out = []
    for side in side_ways(r, route, channel, shot, weakest_w):
        first = side.hops[0]
        found = Meeting(
            channel,
            first.part_id,
            first.exit == first.entrance,
            peaks[first.emitter] * first.gain_out,
            *("", "", 0.0, 0.0, 0.0, False),
        )
        for h in side.hops[1:]:
            m = main.get((h.part_id, h.entrance, h.exit))
            if m is None or h.last or h.end_ns - h.start_ns < 0.01:
                continue
            late = h.start_ns + shift[h.emitter] - m.start_ns - shift[m.emitter]
            late = (late + r.period_ns / 2) % r.period_ns - r.period_ns / 2
            reach = (pulses[h.emitter].width + pulses[m.emitter].width) / 2
            found = found._replace(
                part_id=h.part_id,
                toward=h.exit,
                delay_ns=late,
                main_w=peaks[m.emitter] * m.gain_in,
                side_w=peaks[h.emitter] * h.gain_in,
                overlap=abs(late) < reach,
            )
            break
        out.append(found)
    return out
