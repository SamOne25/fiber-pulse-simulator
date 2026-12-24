"""Power at the ports of a part and what the light loses inside it."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from pulssim.bench import FIBERS, KINDS, BenchResult, Port
from pulssim.model import Array, pulse_width

__all__ = [
    "KERR_W",
    "Passing",
    "Power",
    "connection_energy",
    "kerr_warning",
    "part_ports",
    "part_ways",
    "port_power",
    "pulse_numbers",
]


class Power(NamedTuple):
    """Light through a port in one direction, for every followed wavelength and the rest."""

    peak_w: Array
    energy_j: Array
    """Per drive period."""
    whole_w: float = 0.0
    """Peak power of the whole pulse with all wavelengths and the ASE."""


class Passing(NamedTuple):
    """Way through a part: the ports and the loss per wavelength (last = other light).

    NaN = no light of this wavelength arrives.
    """

    entrance: str
    exit: str
    loss_db: Array


def inner_port(r: BenchResult, port: Port) -> Port:
    """Port of the simulation; the fibers of a BOA or mirror are parts of their own there."""
    fiber = f"{port[0]}.{port[1]}"
    return (fiber, "a") if fiber in r.net.bench.parts else port


def _arriving(r: BenchResult, port: Port, shot: int) -> Power | None:
    if not r.main_ways(port):
        return None
    _t, power = r.signal(port[0], shot, port[1])
    power = np.nan_to_num(power)
    energy = r.merge(r.energies(port, shot)[:, None])[:, 0]
    return Power(power.max(axis=1), energy, float(power.sum(axis=0).max()))


KERR_W = 10e-3
"""Peak power in a long fiber from which the missing Kerr effect matters."""
KERR_M = 1000.0
"""Shorter fibers are left out: the Kerr effect grows with the length."""


def kerr_warning(r: BenchResult) -> str:
    """Hint if the pulses in a long fiber are strong enough for the Kerr effect; else empty.

    What counts is the power that really runs in the fiber at its entrance, in each direction:
    behind a grating that is only the reflected part.
    """
    strong = []
    for part in r.net.bench.parts.values():
        if part.kind in FIBERS and part.length_m >= KERR_M:
            lights = (_arriving(r, (part.id, side), r.shots - 1) for side in "ab")
            peak = max((x.whole_w for x in lights if x is not None), default=0.0)
            if peak >= KERR_W:
                strong.append(f"{part.title} {peak * 1e3:.0f} mW")
    if not strong:
        return ""
    return (
        f"Kerr effect: the peak power in the fiber is above {KERR_W * 1e3:.0f} mW "
        f"({', '.join(strong)}). There the Kerr effect makes the laser line wider, and a narrow "
        "grating or filter sends less light back. This is not calculated: the real power can be "
        "lower and the line wider."
    )


class PulseNumbers(NamedTuple):
    """The strongest pulse arriving at a port, all wavelengths and the ASE together."""

    peak_w: float
    width_ns: float
    """Full width at half maximum."""
    energy_j: float
    """All light of one drive period."""
    mean_w: float
    channel: int
    """Strongest wavelength at the peak; the number of wavelengths = other light."""
    line_w: float
    """Highest power of this wavelength."""


def pulse_numbers(r: BenchResult, port: Port, shot: int) -> PulseNumbers | None:
    """Peak, duration, energy and mean power at a port; ``None`` without light."""
    t, power = r.signal(port[0], shot, port[1])
    whole = np.nan_to_num(power).sum(axis=0)
    if not whole.any():
        return None
    top = int(np.argmax(whole))
    gaps = np.flatnonzero(np.isnan(t))
    piece = slice(
        int(gaps[gaps < top].max(initial=-1)) + 1, int(gaps[gaps > top].min(initial=t.size))
    )
    energy = float(r.energies(port, shot).sum())
    k = int(np.argmax(power[:, top]))
    return PulseNumbers(
        float(whole[top]),
        pulse_width(t[piece], whole[piece]),
        energy,
        energy / (r.period_ns * 1e-9),
        k,
        float(np.nanmax(power[k])),
    )


def _factors(r: BenchResult, port: Port) -> dict[str, Array]:
    """Exit → share of the light that entered at ``port``, for every channel."""
    part = r.net.bench.parts[port[0]]
    if part.kind in ("boa", "source", "photodiode", "osa"):
        return {}
    out: dict[str, Array] = {}
    for exit_, gain, _delay, _smear in (*r.net.scatter(part, port[1]), *r.net.stray(part, port[1])):
        out[exit_] = out.get(exit_, 0.0) + gain
    return out


def port_power(r: BenchResult, port: Port, shot: int) -> tuple[Power | None, Power | None]:
    """Light into the part and out of the part at a port."""
    port = inner_port(r, port)
    into = _arriving(r, port, shot)
    partner = r.net.partner.get(port)
    if partner is not None:
        return into, _arriving(r, partner, shot)
    # open end: from the light that enters at the other ports
    n = r.net.n_lines
    peak, energy, whole = np.zeros(n + 1), np.zeros(n + 1), 0.0
    emitter = r.emitters.get(port)
    if emitter is not None:
        light = r.merge(emitter.data[0 if emitter.steady else shot])
        whole = float(light.sum(axis=0).max())
        return into, Power(light.max(axis=1), light.sum(axis=1) * emitter.dt * 1e-9, whole)
    for side in part_ports(r, port[0]):
        entrance = (port[0], side)
        gain = _factors(r, entrance).get(port[1])
        light_in = _arriving(r, entrance, shot) if gain is not None else None
        if gain is None or light_in is None:
            continue
        full = r.energies(entrance, shot)
        passed = r.merge((full * gain)[:, None])[:, 0]
        share = passed / np.maximum(light_in.energy_j, 1e-40)
        energy += passed
        peak = np.maximum(peak, light_in.peak_w * share)
        left = float(passed.sum()) / max(float(light_in.energy_j.sum()), 1e-40)
        whole = max(whole, light_in.whole_w * left)
    return into, Power(peak, energy, whole) if energy.any() else None


def part_ports(r: BenchResult, part_id: str) -> list[str]:
    """Names of the ports of a part."""
    return list(KINDS[r.net.bench.parts[part_id].kind].ports)


def part_ways(r: BenchResult, part_id: str, shot: int) -> list[Passing]:
    """Losses of all ways through a part that light takes."""
    out = []
    for side in part_ports(r, part_id):
        port = (part_id, side)
        full = r.energies(port, shot)
        if not full.any():
            continue
        before = r.merge(full[:, None])[:, 0]
        for exit_, gain in _factors(r, port).items():
            after = r.merge((full * gain)[:, None])[:, 0]
            share = after / np.maximum(before, 1e-40)
            loss = np.where(before > 0, -10 * np.log10(np.maximum(share, 1e-12)), np.nan)
            out.append(Passing(side, exit_, loss))
    return out


def connection_energy(r: BenchResult, a: Port, b: Port, shot: int) -> Array:
    """Energy per period of all channels through a connection, both directions together [J]."""
    return r.energies(inner_port(r, a), shot) + r.energies(inner_port(r, b), shot)
