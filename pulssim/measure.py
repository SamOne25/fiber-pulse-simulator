"""Simulated measurements: a frequency scan without the waiting time of a real OSA.

With a reflection test the scan runs twice, with and without the light thrown back at one part.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from pulssim.bench import KINDS, Bench, Network, Way, run_bench
from pulssim.layers import lasing
from pulssim.model import Array

__all__ = [
    "Change",
    "Echo",
    "Scan",
    "changes",
    "echoes",
    "frequency_scan",
    "reflectors",
    "scan_range",
    "with_reflection",
]


STEP_NS = 0.2
"""Time step of the scan; coarser than the one of a single simulation."""


class Scan(NamedTuple):
    """Steady state at a detector for every drive frequency."""

    detector: str
    frequency_hz: Array
    lines_nm: Array
    power_w: Array
    """Mean power [frequency, wavelength]; last = other light."""
    peak_w: Array
    """Peak power of the whole light [frequency]."""
    wavelength_nm: Array
    spectrum_w: Array
    """Mean power per resolution bandwidth [frequency, wavelength], as an OSA shows it."""
    signals: list[tuple[Array, Array]]
    """Signal of a photodiode at the detector: times [ns] and power [wavelength, time] in W."""
    lasing: list[list[bool]]
    """Which wavelengths have been built up by feedback, for every frequency."""


def scan_range(bench: Bench) -> tuple[float, float]:
    """Frequencies around the resonances of all followed wavelengths at the chosen harmonic.

    Raises:
        ValueError: If there is no closed loop through a BOA.
    """
    net = Network(bench)
    loops = [net.best_loop(float(x)) for x in net.lines]
    times = [x.round_trip_ns for x in loops if x is not None]
    if not times:
        raise ValueError("There is no closed loop through a BOA, so there is no resonance to scan")
    n = int(bench.generator["harmonic"])
    margin = 0.7 * float(bench.generator["pulse_ns"])
    slow, fast = max(times) + margin, max(min(times) - margin, 1.0)
    return n * 1e9 / slow, n * 1e9 / fast


def frequency_scan(
    bench: Bench,
    detector: str,
    frequencies: Array,
    rounds: int = 25,
    step: Callable[[int], bool] | None = None,
) -> Scan:
    """Simulate the setup at every frequency and read a detector after ``rounds`` round trips.

    Args:
        bench: Setup; it is not changed.
        detector: Id of a photodiode or an OSA.
        frequencies: Drive frequencies [Hz].
        rounds: Round trips before the reading.
        step: Called after every frequency with the number of finished ones; ``False`` stops the
            scan, the finished part is returned.

    Raises:
        ValueError: If the setup cannot be simulated or no light arrives at the detector.
    """
    bench = Bench.from_dict(bench.to_dict())
    net = Network(bench)
    pulses = rounds * int(bench.generator["harmonic"])
    lines = net.lines
    lam = np.linspace(float(lines.min()) - 4, float(lines.max()) + 4, 400)
    lam = np.unique(np.concatenate([lam, lines]))
    power, peak, spectra = [], [], []
    signals: list[tuple[Array, Array]] = []
    lases: list[list[bool]] = []
    for i, f in enumerate(frequencies):
        bench.generator.update(mode="fixed", frequency_hz=float(f), rounds=pulses)
        r = run_bench(bench, dt=STEP_NS, net=net)
        shot = r.shots - 1
        energy = r.merge(r.energies((detector, "a"), shot)[:, None])[:, 0]
        power.append(energy / (r.period_ns * 1e-9))
        t, light = r.signal(detector, shot)
        total = np.nan_to_num(light).sum(axis=0)
        if not total.size:
            raise ValueError("No light arrives at this detector")
        peak.append(float(total.max()))
        spectra.append(r.spectrum(detector, shot, lam))
        signals.append((t.astype(np.float32), light.astype(np.float32)))
        lases.append(lasing(r, (detector, "a"), shot))
        if step is not None and not step(i + 1):
            break
    done = len(power)
    return Scan(
        detector,
        np.asarray(frequencies[:done], dtype=float),
        lines,
        np.array(power),
        np.array(peak),
        lam,
        np.array(spectra),
        signals,
        lases,
    )


# --------------------------------------------------------------------------- reflection test
MAX_SHARE = 0.9


def reflectors(bench: Bench) -> list[tuple[str, str]]:
    """Parts that can throw light back: id, and name with the parts beside it."""
    partner = bench.partner
    out = []
    for part in bench.parts.values():
        if "return_db" not in part.values:
            continue
        beside = [
            bench.parts[other[0]].title
            for port in KINDS[part.kind].ports
            if (other := partner.get((part.id, port))) is not None
        ]
        out.append((part.id, f"{part.title} ({' - '.join(beside)})" if beside else part.title))
    return out


def with_reflection(bench: Bench, part_id: str, share: float) -> Bench:
    """Copy of a setup in which one part throws back a share of the light; 0 = nothing."""
    out = Bench.from_dict(bench.to_dict())
    share = min(share, MAX_SHARE)
    out.parts[part_id].values["return_db"] = -10 * math.log10(share) if share > 1e-8 else 0.0
    return out


class Echo(NamedTuple):
    """A way over the reflection that replaces a part of the usual round trip."""

    later_ns: float
    """Arrives later than the usual light, negative = earlier."""
    weaker_db: float
    frequency_hz: tuple[float, ...]
    """Where every followed wavelength would be resonant over this way, NaN = no loop."""


def echoes(bench: Bench, part_id: str, share: float, weakest_db: float = 40.0) -> list[Echo]:
    """Shorter or longer round trips over the reflection at one part, strongest first."""
    alone = with_reflection(bench, part_id, share)
    for part in alone.parts.values():
        if part.id != part_id and "return_db" in part.values:
            part.values["return_db"] = 0.0
    net = Network(alone)
    n = int(bench.generator["harmonic"])
    loops = [net.best_loop(float(x)) for x in net.lines]
    boas = {p.id for p in net.boas}
    usual: dict[tuple[object, object, int], Way] = {}
    for k in range(net.n_lines):
        for w in net.arrivals:
            key = (w.source, w.target, k)
            if w.target[0] not in boas or w.stray or w.gain[k] <= 0:
                continue
            if key not in usual or w.gain[k] > usual[key].gain[k]:
                usual[key] = w
    found: dict[float, tuple[float, list[float]]] = {}
    for w in net.arrivals:
        if not w.stray or w.target[0] not in boas:
            continue
        for k, loop in enumerate(loops):
            main = usual.get((w.source, w.target, k))
            if main is None or loop is None or w.gain[k] <= 0:
                continue
            weaker = 10 * math.log10(float(main.gain[k] / w.gain[k]))
            later = float(w.delay[k] - main.delay[k])
            period = loop.round_trip_ns + later
            if weaker > weakest_db or abs(later) < 0.05 or period <= 0:
                continue
            least, places = found.setdefault(round(later, 1), (weaker, [math.nan] * len(loops)))
            places[k] = n * 1e9 / period
            found[round(later, 1)] = (min(least, weaker), places)
    out = [Echo(later, weaker, tuple(places)) for later, (weaker, places) in found.items()]
    return sorted(out, key=lambda x: x.weaker_db)


class Change(NamedTuple):
    """Frequencies next to each other at which the reflection lets another wavelength win."""

    first_hz: float
    last_hz: float
    before_nm: float
    """Strongest wavelength without the reflection, NaN = no clear line."""
    after_nm: float
    stronger_db: float
    """How much the new strongest wavelength grows, at most."""


def changes(without: Scan, with_: Scan) -> list[Change]:
    """Where the strongest wavelength is another one and at least 3 dB above its old level."""

    def dbm(scan: Scan) -> Array:
        return np.asarray(10 * np.log10(np.maximum(scan.power_w[:, :-1] * 1e3, 1e-15)))

    def winner(level: Array, top: float) -> Array:
        """Number of the strongest line, -1 where none is within 20 dB of the best of the scan."""
        best = level.argmax(axis=1)
        return np.where(level.max(axis=1) > top - 20, best, -1)

    n = min(without.frequency_hz.size, with_.frequency_hz.size)
    old, new = dbm(without)[:n], dbm(with_)[:n]
    top = max(float(old.max()), float(new.max()))
    a, b = winner(old, top), winner(new, top)
    out: list[Change] = []
    last: tuple[int, int, int] | None = None
    for i in range(n):
        if b[i] < 0 or a[i] == b[i]:
            continue
        f, k = float(with_.frequency_hz[i]), int(b[i])
        grown = float(new[i, k] - old[i, k])
        if last == (i - 1, int(a[i]), k):
            before = out[-1]
            out[-1] = before._replace(last_hz=f, stronger_db=max(before.stronger_db, grown))
        else:
            old_nm = float(with_.lines_nm[a[i]]) if a[i] >= 0 else math.nan
            out.append(Change(f, f, old_nm, float(with_.lines_nm[k]), grown))
        last = (i, int(a[i]), k)
    return [c for c in out if c.stronger_db >= 3]
