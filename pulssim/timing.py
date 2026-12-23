"""When a BOA reacts to the edge of the function generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pulssim.bench import Bench, BenchResult, level, run_bench
from pulssim.model import Array

__all__ = ["Reaction", "Step", "reaction"]


@dataclass(frozen=True)
class Step:
    """A moment on the rising edge, counted from 10 % of the generator voltage."""

    name: str
    after_ns: float
    current_ma: float


@dataclass(frozen=True)
class Reaction:
    """Moments of one drive pulse of the BOA alone, without light from outside."""

    start_ns: float
    """Time of 10 % generator voltage, on the time axis of the BOA."""
    steps: list[Step]


def _crossing(t: Array, y: Array, value: float) -> float | None:
    """First time at which a rising curve reaches a value."""
    above = y >= value
    if not above.any():
        return None
    i = int(np.argmax(above))
    if i == 0:
        return float(t[0])
    share = (value - y[i - 1]) / (y[i] - y[i - 1])
    return float(t[i - 1] + share * (t[i] - t[i - 1]))


def reaction(r: BenchResult, part_id: str) -> Reaction | None:
    """Reaction of a BOA to the rising edge; ``None`` if there is no usable edge."""
    part = r.net.bench.parts[part_id]
    alone = Bench(generator={**r.net.bench.generator, "rounds": 1})
    alone.generator.update(mode="fixed", frequency_hz=1e9 / r.period_ns)
    values = {**part.values, "left_m": 0.0, "right_m": 0.0}
    boa = alone.add("boa", 0, 0, **values)
    diode = alone.add("photodiode", 0, 0, coax_m=0.0)
    alone.connect((boa.id, "b"), (diode.id, "a"))
    trace = run_bench(alone).traces[boa.id]
    gen = alone.generator
    t = trace.t_ns
    volts = level(gen, t, r.period_ns)
    end = int(np.argmax(volts >= 0.999 * volts.max())) + round(20 / float(t[1] - t[0]))
    use = slice(0, min(end, t.size))
    t, volts, current = t[use], volts[use], trace.current_ma[use]
    if volts.max() <= 0 or volts[0] > 0.1 * volts.max() or current.max() <= 0:
        return None
    start = _crossing(t, volts, 0.1 * float(volts.max()))
    if start is None:
        return None
    gain, light = trace.gain_db[0][use], trace.out["b"][0][use]
    steps = []
    for name, y, value in (
        ("Current begins (1 mA)", current, 1.0),
        ("Gain begins (0 dB)", gain, 0.0),
        ("Gain 10 dB", gain, 10.0),
        ("Gain 20 dB", gain, 20.0),
        ("Current at 50 %", current, 0.5 * float(current.max())),
        ("Light (ASE) at 50 %", light, 0.5 * float(light.max())),
        ("Light (ASE) at 90 %", light, 0.9 * float(light.max())),
    ):
        when = _crossing(t, y, value)
        if when is not None:
            steps.append(Step(name, when - start, float(np.interp(when, t, current))))
    return Reaction(start, sorted(steps, key=lambda s: s.after_ns))
