"""Signal of a photodiode as coloured layers: which wavelength causes how much of the pulse."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtGui import QColor

from pulssim.widgets import pen

if TYPE_CHECKING:
    from pulssim.bench import BenchResult, Port
    from pulssim.model import Array

__all__ = ["GROWTH", "MODES", "draw_layers", "lasing", "wanted"]

MODES = (("Lines", "lines"), ("Layers: all light", "all"), ("Layers: lasing only", "lasing"))
GROWTH = 10.0
"""A wavelength counts as lasing if it has this many times the energy of the first drive pulse."""


def lasing(r: BenchResult, port: Port, shot: int) -> list[bool]:
    """Which of the followed wavelengths have grown by feedback, or come from a laser source.

    The first drive pulse is pure amplified noise (ASE), so what is far above it was built up over
    round trips.
    """
    n = r.net.n_lines
    now, first = r.energies(port, shot)[:n], r.energies(port, 0)[:n]
    steady = np.zeros(n, dtype=bool)
    for w in r._ways(port):
        if w.emitter.steady:
            for k in w.channels[w.channels < n]:
                steady[k] |= bool(w.emitter.data[0, k].any())
    top = float(now.max(initial=0.0))
    return [
        bool(s or (e > GROWTH * f and e > 1e-4 * top))
        for e, f, s in zip(now, first, steady, strict=True)
    ]


def wanted(mode: str, lases: list[bool]) -> list[bool]:
    """Layers to draw; the last one is the other light (ASE)."""
    return [*(x or mode != "lasing" for x in lases), mode != "lasing"]


def draw_layers(
    plot: Any, t: Array, power: Array, names: list[str], colors: list[str], keep: list[bool]
) -> None:
    """Stack the wavelengths on top of the other light.

    Args:
        plot: Plot with a legend.
        t: Times, NaN between the pieces.
        power: [wavelength, time]; last = other light.
        names: Name of every layer.
        colors: Its colour.
        keep: Whether it is drawn.
    """
    good = np.isfinite(t)
    x, y = np.append(t, t[good][-1:]), np.nan_to_num(np.pad(power, ((0, 0), (0, 1))))
    x[:-1][~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), t[good])
    whole = max(float(y.sum()), 1e-300)
    order = [i for i in (len(names) - 1, *range(len(names) - 1)) if keep[i] and y[i].any()]
    sums = np.cumsum([y[i] for i in order], axis=0) if order else np.zeros((0, x.size))
    # from the top to the bottom: every layer covers the lower part of the one before
    for i, total in reversed(list(zip(order, sums, strict=True))):
        fill = QColor(colors[i]).lighter(125)
        share = 100 * float(y[i].sum()) / whole
        plot.plot(
            x,
            total,
            pen=pen(colors[i], 1.0),
            fillLevel=0.0,
            brush=fill,
            name=f"{names[i]}: {share:.3g} %" if share >= 0.1 else None,
        )
