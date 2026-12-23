"""Simulated measurements: a frequency scan without the waiting time of a real OSA."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from pulssim.bench import Bench, Network, run_bench
from pulssim.layers import lasing
from pulssim.model import Array

__all__ = ["Scan", "frequency_scan", "scan_range"]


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
