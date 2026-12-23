"""OTDR measurements: read the file and turn it into sections of fiber.

Read are Telcordia files (``.sor``, SR-4731, versions 1 and 2) and text files with two columns
(distance, level). A ``.sor`` file usually has the event table of the instrument; without one the
steps are searched in the trace.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from pulssim.model import C0, Array

__all__ = ["OtdrTrace", "Section", "find_sections", "read_otdr"]


@dataclass(frozen=True)
class Section:
    """Piece of fiber and the loss at its end."""

    km: float
    db_km: float
    end_db: float = 0.0


@dataclass(frozen=True)
class OtdrTrace:
    """A measurement.

    Attributes:
        km: Distance with the group index of the instrument.
        level_db: Backscatter level, falling with the distance (one-way dB).
        sections: Fiber up to the end of the line.
        n_g: Group index the distances were calculated with (0 = not known).
        wavelength_nm: Wavelength (0 = not known).
        from_table: The sections come from the event table of the instrument.
    """

    km: Array
    level_db: Array
    sections: tuple[Section, ...]
    n_g: float = 0.0
    wavelength_nm: float = 0.0
    from_table: bool = False

    @property
    def length_km(self) -> float:
        """Length of the line."""
        return sum(s.km for s in self.sections)

    @property
    def loss_db(self) -> float:
        """Loss of the line."""
        return sum(s.km * s.db_km + s.end_db for s in self.sections)


def read_otdr(path: Path) -> OtdrTrace:
    """Read a measurement.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it is not an OTDR measurement.
    """
    data = path.read_bytes()
    if path.suffix.lower() == ".sor" or data[:4] == b"Map\0":
        try:
            return _read_sor(data)
        except (struct.error, IndexError) as exc:
            raise ValueError(f"the SOR file is damaged or incomplete ({exc})") from exc
    return _read_text(data.decode("utf-8-sig", errors="replace"))


# --------------------------------------------------------------------------- SOR
def _text(data: bytes, at: int) -> tuple[str, int]:
    """Text up to the next zero byte and the place behind it."""
    end = data.find(b"\0", at)
    if end < 0:
        raise ValueError("the SOR file is damaged")
    return data[at:end].decode("latin-1"), end + 1


def _blocks(data: bytes) -> tuple[dict[str, bytes], bool]:
    """Contents of the blocks, and whether the file has version 2."""
    second = data[:4] == b"Map\0"
    at = 4 if second else 0
    _version, start, count = struct.unpack_from("<HIH", data, at)
    at += 8
    out: dict[str, bytes] = {}
    for _ in range(count - 1):
        name, at = _text(data, at)
        _version, size = struct.unpack_from("<HI", data, at)
        at += 6
        body = data[start : start + size]
        if second and body.startswith(name.encode("latin-1") + b"\0"):
            body = body[len(name) + 1 :]
        out[name] = body
        start += size
    return out, second


def _read_sor(data: bytes) -> OtdrTrace:
    blocks, second = _blocks(data)
    if "FxdParams" not in blocks or "DataPts" not in blocks:
        raise ValueError("the SOR file has no trace")
    fixed = blocks["FxdParams"]
    (wavelength,) = struct.unpack_from("<H", fixed, 6)
    at = 16 if second else 12
    (widths,) = struct.unpack_from("<H", fixed, at)
    if widths != 1:
        raise ValueError("only SOR files with one pulse width are supported")
    spacing, _points, index = struct.unpack_from("<III", fixed, at + 4)
    n_g = index * 1e-5
    if not 1.3 < n_g < 1.7 or not spacing:
        raise ValueError("the SOR file has no usable group index or sample distance")
    per_unit = 1e-10 * C0 / n_g * 1e-3  # 100 ps one way in km
    points = blocks["DataPts"]
    count, _traces, size, scale = struct.unpack_from("<IHIH", points, 0)
    size = min(size, count, (len(points) - 12) // 2)
    raw = np.frombuffer(points, dtype="<u2", count=size, offset=12).astype(float)
    level = -raw * scale * 1e-6
    km = np.arange(size) * spacing * 1e-4 * per_unit
    sections = _event_table(blocks.get("KeyEvents", b""), second, per_unit)
    found = bool(sections)
    if not found:
        sections = find_sections(km, level)
    return OtdrTrace(km, level, sections, n_g, wavelength / 10, found)


def _event_table(block: bytes, second: bool, per_unit: float) -> tuple[Section, ...]:
    """Sections from the events up to the end of the line; empty without a usable table."""
    if len(block) < 2:
        return ()
    (count,) = struct.unpack_from("<H", block, 0)
    at, last = 2, 0.0
    out: list[Section] = []
    for _ in range(count):
        _number, time, slope, loss, _reflection = struct.unpack_from("<HIhhi", block, at)
        code = block[at + 14 : at + 22].decode("latin-1")
        at += 22 + (20 if second else 0)
        _comment, at = _text(block, at)
        place = time * per_unit
        if place - last < 1e-3:  # connector of the instrument
            continue
        end = code[1:2] == "E"
        out.append(Section(place - last, slope * 1e-3, 0.0 if end else loss * 1e-3))
        last = place
        if end:
            break
    ok = all(0 < s.db_km < 5 for s in out)
    return tuple(out) if ok else ()


# --------------------------------------------------------------------------- text
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _read_text(text: str) -> OtdrTrace:
    """Two columns: distance in km or m, level in dB; semicolon, tab, comma or blank between."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    split = next((s for s in (";", "\t") if sum(s in x for x in lines) > len(lines) / 2), None)
    if split is None:
        split = "," if sum(len(x.split(",")) >= 2 for x in lines) > len(lines) / 2 else None
    rows: list[tuple[float, float]] = []
    head = ""
    for line in lines:
        cells = [c.strip().strip('"') for c in line.split(split)]
        if split != ",":
            cells = [c.replace(",", ".") for c in cells]
        numbers = [float(c) for c in cells if _NUMBER.fullmatch(c)]
        if len(numbers) >= 2 and len(numbers) == len([c for c in cells if c]):
            rows.append((numbers[-2], numbers[-1]))  # a first column may be a counter
        elif not rows:
            head += " " + line.lower()
    if len(rows) < 100:
        raise ValueError("two columns are needed: distance and level, at least 100 rows")
    x, y = np.array(rows).T
    if np.any(np.diff(x) <= 0):
        raise ValueError("the first column must be a rising distance")
    metres = re.search(r"[\[(]\s*m\s*[\])]", head) or ("km" not in head and x[-1] > 1000)
    km = x / 1000 if metres else x
    n = x.size // 10
    if float(np.median(y[:n])) < float(np.median(y[-n:])):  # written as loss
        y = -y
    return OtdrTrace(km, y, find_sections(km, y))


# --------------------------------------------------------------------------- own analysis
def _line(x: Array, y: Array) -> tuple[float, float]:
    """Straight line that ignores reflections: slope and offset."""
    use = np.ones(x.size, dtype=bool)
    slope, offset = 0.0, float(np.median(y))
    for _ in range(4):
        slope, offset = np.polyfit(x[use], y[use], 1)
        rest = y - (slope * x + offset)
        spread = 1.4826 * float(np.median(np.abs(rest[use] - np.median(rest[use])))) + 1e-4
        new = np.abs(rest) < 3 * spread
        if new.sum() < max(8, x.size // 4):
            break
        use = new
    return float(slope), float(offset)


def _end_index(km: Array, level: Array) -> int:
    """Last sample of the fiber: behind it is the reflection of the end or only noise."""
    n = level.size
    width = max(n // 400, 10)
    for i in range(10 * width, n - width, width):
        part = level[i : i + width]
        noisy = 1.4826 * float(np.median(np.abs(np.diff(part)))) > 0.8
        if not noisy and float(np.median(part)) > float(np.median(level[i - width : i])) - 5:
            continue
        before = slice(max(i - 20 * width, 0), i - 8 * width)  # in front of the last reflection
        slope, offset = _line(km[before], level[before])
        start = i - 8 * width
        off = np.abs(level[start:] - slope * km[start:] - offset) > 1.0
        return start + max(int(np.argmax(off)) - 1, 0)
    return n - 1  # the file ends inside the fiber


def find_sections(km: Array, level_db: Array, smallest_db: float = 0.15) -> tuple[Section, ...]:
    """Search steps in a trace and fit the fiber between them.

    Args:
        km: Distances.
        level_db: Backscatter level (falling).
        smallest_db: Smaller steps are left to the attenuation.

    Raises:
        ValueError: If there is no fiber in the trace.
    """
    last = _end_index(km, level_db)
    length = float(km[last])
    if last < 50 or length <= 0:
        raise ValueError("no fiber found in the trace")
    step = float(np.median(np.diff(km)))
    window = max(round(max(length / 40, 0.2) / step), 12)  # samples of each fit
    gap = max(window // 3, 4)  # reflections and the pulse width are left out
    centres = np.arange(window + gap, last - window - gap, max(gap // 4, 1))
    jumps = np.zeros(centres.size)
    for j, c in enumerate(centres):
        a, b = slice(c - gap - window, c - gap), slice(c + gap, c + gap + window)
        s1, o1 = _line(km[a], level_db[a])
        s2, o2 = _line(km[b], level_db[b])
        jumps[j] = (s1 - s2) * km[c] + o1 - o2
    cuts: list[int] = []
    left = np.abs(jumps)
    while left.size and left.max() > smallest_db:
        top = left.max()
        plateau = np.flatnonzero(left > 0.6 * top)
        best = int(np.argmax(left))
        near = plateau[np.abs(centres[plateau] - centres[best]) <= 2 * gap]
        centre = int(np.mean(centres[near]))
        cuts.append(centre)
        left[np.abs(centres - centre) < window + gap] = 0.0
    cuts.sort()
    while True:
        fits, steps = _fit_between(km, level_db, [0, *cuts, last], gap)
        if not cuts or min(np.abs(steps)) >= smallest_db:
            break
        del cuts[int(np.argmin(np.abs(steps)))]
    for j, (c, step) in enumerate(zip(cuts, steps, strict=True)):  # exact place of the step
        slope, offset = fits[j]
        near = slice(c - gap - window // 2, c + gap + window // 2)
        off = np.abs(level_db[near] - slope * km[near] - offset) > max(abs(step) / 4, 0.03)
        if off.any():
            cuts[j] = near.start + int(np.argmax(off))
    places = [float(km[0]), *(float(km[c]) for c in cuts), float(km[last])]
    out = [
        Section(b - a, max(-fit[0], 0.0), step)
        for a, b, fit, step in zip(places[:-1], places[1:], fits, [*steps, 0.0], strict=True)
    ]
    if len(out) > 1 and out[0].km < 0.05 * length:  # dead zone behind the instrument
        first, second = out[:2]
        out[:2] = [Section(first.km + second.km, second.db_km, second.end_db)]
    return tuple(out)


def _fit_between(
    km: Array, level_db: Array, edges: list[int], gap: int
) -> tuple[list[tuple[float, float]], list[float]]:
    """Lines between the cuts, and the step at every cut."""
    fits = []
    for a, b in pairwise(edges):
        inner = slice(a + gap, max(b - gap, a + gap + 10))
        fits.append(_line(km[inner], level_db[inner]))
    steps = [
        (s1 - s2) * float(km[c]) + o1 - o2
        for (s1, o1), (s2, o2), c in zip(fits[:-1], fits[1:], edges[1:-1], strict=True)
    ]
    return fits, steps
