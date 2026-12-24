"""Setups put together from single parts (no Qt).

A :class:`Bench` holds parts and the connections of their ports. The light between two amplifiers
is linear, so :class:`Network` looks once for every way from an output (BOA, laser source) to an
input (BOA, detector): each way has a loss and a delay for every wavelength. The simulation then
goes from drive pulse to drive pulse and only calculates the BOAs, with the same gain model as
:mod:`.model`. Linear lasers, rings and setups with several BOAs need no special treatment.

Units: metres, nanoseconds, nanometres, watts; losses are positive dB values.
"""

from __future__ import annotations

import heapq
import itertools
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri

from pulssim.model import (
    C0,
    DIODE_OHM,
    DIODE_V,
    LAMBDA_REF_NM,
    Array,
    SimParams,
    _Boa,
    current_ma,
    drive,
)
from pulssim.otdr import OtdrTrace, Section

__all__ = [
    "KINDS",
    "TEMPLATES",
    "Bench",
    "BenchResult",
    "Loop",
    "Network",
    "Param",
    "Part",
    "run_bench",
    "sections_text",
    "template",
]

FLOOR = 1e-9
"""Ways with a higher loss (90 dB) are not followed."""
MAX_WAYS = 6000
MAX_SHOTS = 5000
MAX_BYTES = 1.5e9
BROAD_BINS, ASE_BINS = 120, 10
"""Wavelength bins of the light beside the followed wavelengths, with and without feedback."""


class Param(NamedTuple):
    """One value of a part; ``choices`` makes it a list, a text default makes it a text."""

    key: str
    label: str
    default: Any
    low: float = 0.0
    high: float = 1e6
    decimals: int = 2
    step: float = 0.1
    unit: str = ""
    tip: str = ""
    choices: tuple[tuple[str, str], ...] = ()


class Kind(NamedTuple):
    """Type of a part. Ports: name → (side, place on this side 0 … 1)."""

    title: str
    group: str
    ports: dict[str, tuple[str, float]]
    params: tuple[Param, ...]
    tip: str


_P = SimParams()
_LEFT_RIGHT = {"a": ("left", 0.5), "b": ("right", 0.5)}
_GRATING = (
    Param("reflectivity", "Reflectivity", 20.0, 0, 100, 1, 5, "%"),
    Param("width_nm", "Bandwidth", 0.1, 0.01, 20, 2, 0.05, "nm"),
)
_RETURN = Param(
    "return_db",
    "Return loss",
    0.0,
    0,
    80,
    1,
    5,
    "dB",
    "Light thrown back at the entrance; 0 = none. Typical: polished connector (PC) 45, angled (APC) "
    "60, coupler 55, open flat fiber end 14.7. In percent: 30 dB = 0.1 %, 20 dB = 1 %, 10 dB = 10 %. "
    "The page Simulate measurement compares a scan with and without it.",
)
_GLASS = (
    Param(
        "glass",
        "Fiber type",
        "smf",
        tip="Typical values at 1550 nm; choose Own values to type them",
        choices=(
            ("smf", "Standard single-mode (SMF-28, G.652)"),
            ("nzdsf", "Non-zero dispersion-shifted (G.655)"),
            ("dsf", "Dispersion-shifted (G.653)"),
            ("dcf", "Dispersion-compensating (DCF)"),
            ("pm", "Polarization-maintaining (PM 1550)"),
            ("own", "Own values"),
        ),
    ),
    Param("attenuation_db_km", "Attenuation", 0.19, 0, 10, 3, 0.01, "dB/km"),
    Param("dispersion", "Dispersion D", 16.9, -200, 200, 2, 1, "ps/(nm km)"),
    Param("slope", "Slope S", 0.058, -1, 1, 3, 0.01, "ps/(nm² km)"),
    Param("n_g", "Group index", 1.468, 1, 3, 4, 0.001),
)
REFERENCE_C = 20.0
"""Temperature at which the lengths, group indices and wavelengths are given."""
DELAY_PER_K = 7e-6
"""Relative change of the travel time in a fiber per kelvin (typical, about 7 ppm/K)."""
BRAGG_PER_K = 6.5e-6
"""Relative change of a Bragg wavelength per kelvin (typical, about 10 pm/K at 1550 nm)."""
_WARMER = Param(
    "extra_k",
    "Warmer by",
    0.0,
    -150,
    300,
    1,
    1,
    "K",
    "Only this part, for example a heated reel or grating. The room temperature is at the function "
    "generator.",
)
GLASS_KEYS = ("attenuation_db_km", "dispersion", "slope", "n_g")
GLASSES = {
    "smf": (0.19, 16.9, 0.058, 1.468),
    "nzdsf": (0.21, 4.5, 0.065, 1.469),
    "dsf": (0.21, 0.0, 0.07, 1.470),
    "dcf": (0.5, -100.0, -0.35, 1.475),
    "pm": (0.5, 17.0, 0.06, 1.468),
}
"""Typical values of the fiber types in the order of ``GLASS_KEYS`` (not measured)."""

GENERATOR = (
    Param("name", "Name", "Function generator"),
    Param(
        "shape",
        "Pulse shape",
        "edges",
        choices=(
            ("edges", "Rectangle with edges"),
            ("gauss", "Gaussian"),
            ("triangle", "Triangle"),
            ("measured", "Measured pulse"),
        ),
    ),
    Param("points", "Measured points", "", tip="Time [ns] and level 0 to 1, e.g. 0 0; 5 1; 40 1"),
    Param("pulse_ns", "Pulse width", 50.0, 0.5, 1e5, 1, 1, "ns"),
    Param("rise_ns", "Rise time", 5.0, 0.1, 1e4, 1, 0.5, "ns", "10 to 90 % of the level"),
    Param("fall_ns", "Fall time", 5.0, 0.1, 1e4, 1, 0.5, "ns", "90 to 10 % of the level"),
    Param("count", "Pulses per period", 1, 1, 20, 0, 1, "", "More than 1 = burst"),
    Param("gap_ns", "Pulse distance", 100.0, 1, 1e6, 1, 5, "ns", "Start to start in a burst"),
    Param(
        "current_ma",
        "BOA current",
        500.0,
        1,
        2000,
        0,
        10,
        "mA",
        "Peak current through the BOA during the pulse. The data sheet values are given at 900 mA.",
    ),
    Param(
        "cable_m",
        "Cable to the scope",
        1.0,
        0,
        1000,
        2,
        0.1,
        "m",
        "Coaxial cable for the drive pulse, 0.66 c. It only delays the drive pulse on the scope.",
    ),
    Param(
        "mode",
        "Frequency",
        "loop",
        choices=(("loop", "Follows the resonance"), ("fixed", "Fixed value")),
        tip="Resonance: the frequency is calculated from the round trip time of the setup",
    ),
    Param(
        "frequency_hz",
        "Value",
        10000.0,
        1,
        1e8,
        4,
        0.1,
        "Hz",
        "Type a value to leave the resonance and see what happens",
    ),
    Param("resonant_nm", "Resonant for", 1550.0, 1200, 1700, 2, 5, "nm"),
    Param("harmonic", "Harmonic N", 1, 1, 1000, 0, 1, "", "Pulses in the loop at once"),
    Param("detune_ns", "Offset Δt", 0.0, -1e5, 1e5, 3, 0.5, "ns", "Per round trip"),
    Param(
        "room_c",
        "Room temperature",
        20.0,
        -100,
        200,
        1,
        1,
        "°C",
        "Typical values: fibers get 7 ppm/K longer in time, gratings shift by about 10 pm/K. Lengths "
        "and wavelengths are given at 20 °C. The temperature of the BOA chip is not part of it.",
    ),
    Param("rounds", "Round trips", 40, 1, 500, 0, 5, "", "Calculated from the start"),
)
"""Values of the function generator panel. It drives every BOA and laser source."""
_DELAY = Param(
    "delay_ns", "Pulse delay", 0.0, 0, 1e6, 1, 5, "ns", "Later than the pulse of the generator"
)

KINDS: dict[str, Kind] = {
    "boa": Kind(
        "BOA",
        "Light",
        _LEFT_RIGHT,
        (
            Param("left_m", "Fiber at port a", 1.0, 0, 1000, 3, 0.1, "m", "Fiber fixed to the BOA"),
            Param(
                "right_m", "Fiber at port b", 1.0, 0, 1000, 3, 0.1, "m", "Fiber fixed to the BOA"
            ),
            *_GLASS,
            _WARMER,
            _DELAY,
            Param("gain_db", "Gain", _P.gain_db, 11, 45, 1, 1, "dB", "Data sheet, 900 mA"),
            Param("psat_dbm", "Output at -3 dB gain", _P.psat_dbm, -10, 40, 1, 1, "dBm"),
            Param("p10_dbm", "Output at -10 dB gain", _P.p10_dbm, -9, 45, 1, 1, "dBm"),
            Param(
                "gain_offset_db", "Gain correction (?)", _P.gain_offset_db, -30, 20, 1, 0.5, "dB"
            ),
            Param(
                "sat_offset_db", "Output correction (?)", _P.sat_offset_db, -30, 20, 1, 0.5, "dB"
            ),
            Param("carrier_ns", "Carrier lifetime (?)", 0.0, 0, 100, 2, 0.1, "ns"),
            Param("noise_figure_db", "Noise figure", _P.noise_figure_db, 3, 20, 1, 0.5, "dB"),
            Param("gain_center_nm", "Gain centre", _P.gain_center_nm, 1200, 1700, 0, 1, "nm"),
            Param("gain_width_nm", "Gain bandwidth", _P.gain_width_nm, 5, 300, 0, 5, "nm"),
        ),
        "Amplifies in both directions while the pulse of the function generator is on. Its two "
        "fibers belong to it.",
    ),
    "source": Kind(
        "Laser source",
        "Light",
        {"b": ("right", 0.5)},
        (
            Param("wavelength_nm", "Wavelength", 1550.0, 1200, 1700, 2, 1, "nm"),
            Param("power_mw", "Peak power", 1.0, 0, 1e4, 3, 0.5, "mW"),
            Param("width_nm", "Line width", 0.1, 0.01, 20, 2, 0.05, "nm"),
            _DELAY,
        ),
        "Sends light pulses with the shape of the generator, to follow one pulse without a laser "
        "cavity.",
    ),
    "fiber": Kind(
        "Patch fiber",
        "Fiber",
        _LEFT_RIGHT,
        (Param("length", "Length", 1.0, 0.0, 10000, 3, 0.1, "m"), *_GLASS, _WARMER),
        "Short fiber, length in metres",
    ),
    "spool": Kind(
        "Fiber spool",
        "Fiber",
        _LEFT_RIGHT,
        (
            Param("length", "Length", 25.0, 0.001, 1000, 4, 1, "km"),
            Param("parts", "Parts", 1, 1, 100, 0, 1, "", "Reels one after another"),
            Param("splice_db", "Between parts", 0.3, 0, 10, 2, 0.05, "dB"),
            Param(
                "sections",
                "Measured sections",
                "",
                tip="Replaces length, parts and attenuation: length [km] x attenuation [dB/km] + "
                "loss at its end [dB], sections separated by semicolons. Load OTDR fills this in.",
            ),
            *_GLASS,
            _WARMER,
        ),
        "Long fiber, length in kilometres",
    ),
    "pc": Kind(
        "Polarization controller",
        "Fiber",
        _LEFT_RIGHT,
        (
            Param("length", "Length", 2.0, 0.0, 1000, 2, 0.1, "m"),
            Param("loss_db", "Loss", 0.2, 0, 30, 2, 0.1, "dB"),
            *_GLASS,
            _WARMER,
        ),
        "Fiber with a loss; a misadjusted polarization acts like a higher loss",
    ),
    "loss": Kind(
        "Connector / attenuator",
        "Fiber",
        _LEFT_RIGHT,
        (Param("loss_db", "Loss", 0.3, 0, 80, 2, 0.1, "dB"), _RETURN),
        "A loss without length. Ports connected directly are lossless.",
    ),
    "fbg": Kind(
        "Single FBG",
        "Reflectors",
        _LEFT_RIGHT,
        (Param("wavelength_nm", "Wavelength", 1550.0, 1200, 1700, 2, 1, "nm"), *_GRATING, _WARMER),
        "Reflects its wavelength, all other light passes",
    ),
    "array": Kind(
        "FBG array",
        "Reflectors",
        _LEFT_RIGHT,
        (
            Param(
                "wavelengths_nm",
                "Wavelengths",
                "1545, 1550, 1555",
                unit="nm",
                tip="In the order of the gratings, first = at the left port; separated by commas",
            ),
            Param("spacing_cm", "Spacing", 10.0, 0, 1e6, 1, 0.5, "cm"),
            *_GRATING,
            _WARMER,
        ),
        "Several gratings one after another",
    ),
    "mirror": Kind(
        "Mirror",
        "Reflectors",
        {"a": ("left", 0.5)},
        (
            Param("reflectivity", "Reflectivity", 90.0, 0, 100, 1, 5, "%"),
            Param("length", "Fiber", 1.0, 0, 1000, 3, 0.1, "m", "Fiber fixed to the mirror"),
            *_GLASS,
            _WARMER,
        ),
        "Reflects every wavelength. Its fiber belongs to it.",
    ),
    "coupler": Kind(
        "2×2 coupler",
        "Routing",
        {"1": ("left", 0.25), "2": ("left", 0.75), "3": ("right", 0.25), "4": ("right", 0.75)},
        (
            Param("ratio", "Straight (1-3, 2-4)", 90.0, 0, 100, 1, 5, "%"),
            Param("loss_db", "Extra loss", 0.3, 0, 30, 2, 0.1, "dB"),
            _RETURN,
        ),
        "Splits the light. In a 90/10 coupler, light entering port 1 leaves with 90 % at port 3 and "
        "10 % at port 4; light entering port 2 leaves with 10 % at port 3 and 90 % at port 4. An open "
        "port absorbs its light.",
    ),
    "circulator": Kind(
        "Circulator",
        "Routing",
        {"1": ("left", 0.5), "2": ("right", 0.5), "3": ("top", 0.5)},
        (Param("loss_db", "Loss", 0.8, 0, 30, 2, 0.1, "dB"), _RETURN),
        "Light goes from 1 to 2 and from 2 to 3 only",
    ),
    "isolator": Kind(
        "Isolator",
        "Routing",
        _LEFT_RIGHT,
        (
            Param("loss_db", "Loss", 0.5, 0, 30, 2, 0.1, "dB"),
            Param("isolation_db", "Isolation", 40.0, 0, 100, 0, 5, "dB"),
            _RETURN,
        ),
        "Lets the light pass from a to b (arrow) and blocks the other direction",
    ),
    "filter": Kind(
        "Band-pass filter",
        "Routing",
        _LEFT_RIGHT,
        (
            Param("wavelength_nm", "Wavelength", 1550.0, 1200, 1700, 2, 1, "nm"),
            Param("width_nm", "Bandwidth", 2.0, 0.01, 200, 2, 0.5, "nm"),
            Param(
                "shape",
                "Shape",
                "gauss",
                choices=(("gauss", "Gaussian"), ("flat", "Flat with steep edges")),
                tip="Flat: the same loss in the whole bandwidth, 50 dB more outside of it.",
            ),
            Param("loss_db", "Loss", 1.0, 0, 30, 2, 0.1, "dB"),
            _RETURN,
        ),
        "Lets one wavelength range pass",
    ),
    "photodiode": Kind(
        "Photodiode",
        "Detectors",
        {"a": ("left", 0.5)},
        (
            Param(
                "coax_m", "Coaxial cable", 1.0, 0, 1000, 2, 0.1, "m", "Cable to the scope, 0.66 c"
            ),
            Param(
                "bandwidth_mhz",
                "Bandwidth",
                0.0,
                0,
                1e5,
                0,
                50,
                "MHz",
                "Photodiode and scope together (3 dB); 0 = unlimited",
            ),
        ),
        "Shows the power over time",
    ),
    "osa": Kind(
        "OSA",
        "Detectors",
        {"a": ("left", 0.5)},
        (Param("rbw_nm", "Resolution", 0.03, 0.01, 5, 3, 0.01, "nm"),),
        "Shows the spectrum",
    ),
}
FIBERS = ("fiber", "spool", "pc")
PIGTAILS = {"boa": {"a": "left_m", "b": "right_m"}, "mirror": {"a": "length"}}
"""Fibers that belong to a part: port → name of the length."""
DETECTORS = ("photodiode", "osa")
GRATINGS = ("fbg", "array")


# --------------------------------------------------------------------------- setup
def checked(params: tuple[Param, ...], given: dict[str, Any]) -> dict[str, Any]:
    """Complete set of values; missing ones get their default.

    Raises:
        ValueError: If a value does not fit.
    """
    out: dict[str, Any] = {}
    for p in params:
        value = given.get(p.key, p.default)
        if isinstance(p.default, str):
            value = str(value)
            if p.choices and value not in dict(p.choices):
                raise ValueError(f"{p.label}: {value!r} is not possible")
        else:
            value = type(p.default)(value)
            if not p.low <= value <= p.high:
                raise ValueError(f"{p.label} must be between {p.low:g} and {p.high:g}")
        out[p.key] = value
    return out


@dataclass
class Part:
    """One part on the bench."""

    id: str
    kind: str
    x: float = 0.0
    y: float = 0.0
    values: dict[str, Any] = field(default_factory=dict)
    flipped: bool = False
    name: str = ""
    width: float = 0.0
    height: float = 0.0
    """Size on the canvas, 0 = usual size. It has nothing to do with the length of a fiber."""
    kelvin: float = 0.0
    """Temperature above 20 °C, set for the simulation (see :meth:`Bench.expanded`)."""
    tempo: float = 1.0
    """Speed of the animation while the light is in this part; it changes nothing in the result."""
    average: bool = False
    """An OSA shows the average over many pulses on the canvas instead of the light of now."""

    def __post_init__(self) -> None:
        """Fill in the default values.

        Raises:
            ValueError: If the type is unknown or a value does not fit.
        """
        if self.kind not in KINDS:
            raise ValueError(f"unknown part {self.kind!r}")
        self.values = checked(KINDS[self.kind].params, self.values)

    def __getitem__(self, key: str) -> Any:
        """Value of a parameter; the values of a fiber follow from its type."""
        glass = self.values.get("glass", "own")
        if key in GLASS_KEYS and glass != "own":
            return GLASSES[glass][GLASS_KEYS.index(key)]
        return self.values[key]

    @property
    def n_g(self) -> float:
        """Group index at the temperature of the part."""
        return float(self["n_g"]) * (1 + DELAY_PER_K * self.kelvin)

    @property
    def shift_nm(self) -> float:
        """Change of a Bragg wavelength of about 1550 nm by the temperature."""
        return round(LAMBDA_REF_NM * BRAGG_PER_K * self.kelvin, 6)

    @property
    def title(self) -> str:
        """Own name or the name of the type."""
        return self.name or KINDS[self.kind].title

    @property
    def gratings(self) -> tuple[tuple[float, float], ...]:
        """Place [m] behind port a and wavelength [nm] of every grating."""
        if self.kind not in GRATINGS:
            return ()
        step = float(self["spacing_cm"]) * 1e-2 if self.kind == "array" else 0.0
        return tuple((i * step, lam) for i, lam in enumerate(self.wavelengths))

    @property
    def sections(self) -> tuple[Section, ...]:
        """Measured pieces of a spool, empty if it is described by its length.

        Raises:
            ValueError: If the text cannot be read.
        """
        text = str(self.values.get("sections", "")).strip()
        out = []
        for piece in (x.strip() for x in text.split(";")):
            if not piece:
                continue
            found = _SECTION.fullmatch(piece.replace(",", "."))
            if found is None:
                raise ValueError(f"{self.title}: write sections as 10 x 0.19 + 0.3; 10 x 0.2")
            km, db_km, end = (float(x or 0) for x in found.groups())
            if km <= 0:
                raise ValueError(f"{self.title}: a section needs a length")
            out.append(Section(km, db_km, end))
        return tuple(out)

    def loss_curve(self) -> tuple[Array, Array]:
        """Loss of a fiber over the distance from port a: places [m] and losses [dB]."""
        pieces = self.sections
        if not pieces:
            n = int(self["parts"]) if self.kind == "spool" else 1
            joint = float(self["splice_db"]) if n > 1 else 0.0
            one = Section(self.length_m / n * 1e-3, float(self["attenuation_db_km"]), joint)
            pieces = (*[one] * (n - 1), replace(one, end_db=0.0))
        x, y = [0.0], [0.0]
        for p in pieces:
            x += [x[-1] + p.km * 1e3] * 2
            y += [y[-1] + p.km * p.db_km]
            y += [y[-1] + p.end_db]
        if self.kind == "pc":  # at the entrance
            y[1:] = [v + float(self["loss_db"]) for v in y[1:]]
        return np.array(x), np.array(y)

    @property
    def length_m(self) -> float:
        """Fiber length, 0 for other parts."""
        if self.kind not in FIBERS:
            return 0.0
        if self.sections:
            return sum(s.km for s in self.sections) * 1e3
        return float(self["length"]) * (1e3 if self.kind == "spool" else 1.0)

    @property
    def wavelengths(self) -> tuple[float, ...]:
        """Wavelengths of a grating, an array, a filter or a source.

        Raises:
            ValueError: If the text of an array is not a list of different wavelengths.
        """
        if self.kind == "array":
            text = str(self["wavelengths_nm"]).replace(";", ",")
            try:
                lams = tuple(float(x) for x in text.split(",") if x.strip())
            except ValueError as exc:
                raise ValueError(
                    f"{self.title}: wavelengths such as 1545, 1550 are needed"
                ) from exc
            if not lams or len(set(lams)) != len(lams):
                raise ValueError(f"{self.title}: different wavelengths are needed")
            if not all(1200 <= x <= 1700 for x in lams):
                raise ValueError(f"{self.title}: wavelengths from 1200 to 1700 nm are possible")
            return tuple(round(x + self.shift_nm, 6) for x in lams)
        if "wavelength_nm" not in self.values:
            return ()
        shift = self.shift_nm if self.kind in GRATINGS else 0.0
        return (round(float(self["wavelength_nm"]) + shift, 6),)


COAX_NS_PER_M = 1e9 / (C0 * SimParams().coax_velocity)
"""Delay of a coaxial cable."""
_SECTION = re.compile(r"(\d*\.?\d+)\s*[x*]\s*(\d*\.?\d+)(?:\s*\+\s*(-?\d*\.?\d+))?")
Port = tuple[str, str]


@dataclass
class Bench:
    """Parts, their connections and the values of the function generator."""

    parts: dict[str, Part] = field(default_factory=dict)
    wires: list[tuple[Port, Port]] = field(default_factory=list)
    generator: dict[str, Any] = field(default_factory=lambda: checked(GENERATOR, {}))
    generator_at: tuple[float, float] | None = None
    """Place of the function generator on the canvas; ``None`` = below the first BOA."""
    scope_at: tuple[float, float] | None = None
    """Place of the oscilloscope on the canvas; ``None`` = below the photodiodes."""

    def add(self, kind: str, x: float = 0.0, y: float = 0.0, **values: Any) -> Part:
        """Put a part on the bench; ``name`` and ``flipped`` can be given with the values."""
        extra = {k: values.pop(k) for k in ("name", "flipped", "tempo", "average") if k in values}
        numbers = (n for n in itertools.count(1) if f"{kind}{n}" not in self.parts)
        part = Part(f"{kind}{next(numbers)}", kind, x, y, values, **extra)
        self.parts[part.id] = part
        return part

    def remove(self, part_id: str) -> None:
        """Take a part away with its connections."""
        self.parts.pop(part_id, None)
        self.wires = [w for w in self.wires if part_id not in (w[0][0], w[1][0])]

    def connect(self, a: Port, b: Port) -> None:
        """Connect two ports; older connections of these ports are removed.

        Raises:
            ValueError: If the ports do not fit together.
        """
        for part, port in (a, b):
            if part not in self.parts or port not in KINDS[self.parts[part].kind].ports:
                raise ValueError(f"unknown port {part}.{port}")
        if a == b:
            raise ValueError("A port cannot be connected with itself")
        self.disconnect(a)
        self.disconnect(b)
        self.wires.append((a, b))

    def disconnect(self, port: Port) -> None:
        """Remove all connections of a port."""
        self.wires = [w for w in self.wires if port not in w]

    def chain(self, *ports: tuple[Part, str, str] | tuple[Part, str]) -> None:
        """Connect parts one after another: (part, entrance, exit)."""
        for one, two in itertools.pairwise(ports):
            self.connect((one[0].id, one[-1]), (two[0].id, two[1]))

    @property
    def partner(self) -> dict[Port, Port]:
        """Connections in both directions."""
        return {**dict(self.wires), **{b: a for a, b in self.wires}}

    def expanded(self) -> Bench:
        """Setup with the fibers of BOAs and mirrors as parts of their own.

        They are called ``<id>.a`` and ``<id>.b`` after the port they belong to.
        """
        room = float(self.generator["room_c"]) - REFERENCE_C
        warm = {
            k: replace(p, kelvin=room + float(p.values.get("extra_k", 0.0)))
            for k, p in self.parts.items()
        }
        out = Bench(dict(warm), list(self.wires), self.generator)
        for part in warm.values():
            for port, key in PIGTAILS.get(part.kind, {}).items():
                if part[key] <= 0:
                    continue
                values = {k: part[k] for k in GLASS_KEYS}
                values.update(length=part[key], glass="own")
                fiber = Part(
                    f"{part.id}.{port}",
                    "fiber",
                    values=values,
                    name=f"{part.title} fiber {port}",
                    kelvin=part.kelvin,
                )
                out.parts[fiber.id] = fiber
                old, new = (part.id, port), (fiber.id, "a")
                out.wires = [(new if a == old else a, new if b == old else b) for a, b in out.wires]
                out.wires.append(((fiber.id, "b"), old))
        return out

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dictionary."""
        return {
            "parts": [
                {
                    "id": p.id,
                    "kind": p.kind,
                    "x": round(p.x, 1),
                    "y": round(p.y, 1),
                    "flipped": p.flipped,
                    "name": p.name,
                    "size": [p.width, p.height],
                    "tempo": p.tempo,
                    "average": p.average,
                    "values": dict(p.values),
                }
                for p in self.parts.values()
            ],
            "wires": [[list(a), list(b)] for a, b in self.wires],
            "generator": dict(self.generator),
            "generator_at": list(self.generator_at) if self.generator_at else None,
            "scope_at": list(self.scope_at) if self.scope_at else None,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Bench:
        """Read a dictionary.

        Raises:
            ValueError: If it does not describe a setup.
        """
        try:
            out = cls(generator=checked(GENERATOR, dict(data.get("generator") or {})))
            if data.get("generator_at"):
                x, y = data["generator_at"]
                out.generator_at = (float(x), float(y))
            if data.get("scope_at"):
                x, y = data["scope_at"]
                out.scope_at = (float(x), float(y))
            for d in data["parts"]:
                part = Part(
                    str(d["id"]),
                    str(d["kind"]),
                    float(d.get("x", 0)),
                    float(d.get("y", 0)),
                    dict(d.get("values") or {}),
                    bool(d.get("flipped", False)),
                    str(d.get("name", "")),
                    *(max(float(x), 0.0) for x in d.get("size") or (0, 0)),
                )
                part.tempo = min(max(float(d.get("tempo", 1.0)), 0.001), 1000.0)
                part.average = bool(d.get("average", False))
                out.parts[part.id] = part
            for a, b in data["wires"]:
                out.connect((str(a[0]), str(a[1])), (str(b[0]), str(b[1])))
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ValueError(f"not a setup of the construction kit: {exc!r}") from exc
        return out


# --------------------------------------------------------------------------- light paths
class Way(NamedTuple):
    """One way of the light from an output to an entrance, for every channel.

    ``target`` is the port the light arrives at; for a fiber on the way it is the entrance of this
    fiber.
    """

    source: Port
    target: Port
    gain: Array
    delay: Array
    smear: Array
    """Delay between the edges of the width of a channel; negative dispersion takes it back."""
    stray: bool = False
    """The light was thrown back by the surface of a connector or another part on its way."""


class Loop(NamedTuple):
    """Closed way through one or several BOAs for one wavelength."""

    wavelength_nm: float
    round_trip_ns: float
    loss_db: float
    boas: int
    """Passes through a BOA per round trip."""


def _gain_db(boa: Part) -> float:
    """Gain of a BOA for weak light."""
    return float(boa["gain_db"]) + float(boa["gain_offset_db"])


def _db(x: float) -> float:
    return float(10 ** (-x / 10))


class Network:
    """All ways of the light through a setup.

    Channels: the wavelengths of gratings, sources and filters, then bins for the light beside
    them. ``narrow`` marks the channels that belong to a grating, a source or a filter.
    """

    def __init__(self, bench: Bench) -> None:
        """Look for the ways.

        Raises:
            ValueError: If a value of a part is not valid.
        """
        self.bench = bench = bench.expanded()
        self.notes: list[str] = []
        self.partner = bench.partner
        self.boas = [p for p in bench.parts.values() if p.kind == "boa"]
        self.sources = [p for p in bench.parts.values() if p.kind == "source"]
        lines: dict[float, float] = {}
        for p in bench.parts.values():
            for lam in p.wavelengths:
                width = float(p["width_nm"])
                if p.kind == "filter":
                    width = min(width, 0.1)
                lines[lam] = min(width, lines.get(lam, width))
        gen = bench.generator
        self.narrow = np.ones(len(lines), dtype=bool)
        if not lines:
            lines[float(gen["resonant_nm"])] = 0.1
            self.narrow = np.zeros(1, dtype=bool)
        self.lines = np.array(sorted(lines))
        self.line_width = np.array([lines[x] for x in self.lines])
        self._channels(ASE_BINS)
        self._search()
        self.broad = self._feedback()
        if self.broad:
            self._channels(BROAD_BINS)
            self._search()
        self.loops = self._find_loops()
        self._check()

    def _channels(self, bins: int) -> None:
        """Followed wavelengths, then the bins over the gain bandwidth."""
        centre, half = _P.gain_center_nm, _P.gain_width_nm
        if self.boas:
            centre, half = (float(self.boas[0][k]) for k in ("gain_center_nm", "gain_width_nm"))
        edges = np.linspace(centre - half, centre + half, bins + 1)
        self.lam = np.append(self.lines, (edges[:-1] + edges[1:]) / 2)
        self.width = np.append(self.line_width, np.full(bins, edges[1] - edges[0]))
        self.n_lines = self.lines.size

    @property
    def gaussian(self) -> npt.NDArray[np.bool_]:
        """Channels with a Gaussian line; the bins and a wavelength without a part are flat."""
        return np.append(self.narrow, np.zeros(self.lam.size - self.n_lines, dtype=bool))

    def _band(self, centre: float, fwhm: float) -> Array:
        """Gaussian band for every channel (mean over the width of a bin)."""
        x = np.linspace(-0.5, 0.5, 41)
        lam = (
            self.lam[:, None]
            + np.where(np.arange(self.lam.size) < self.n_lines, 0, self.width)[:, None] * x
        )
        return np.asarray(np.exp(-4 * math.log(2) * ((lam - centre) / fwhm) ** 2).mean(axis=1))

    def _flat_band(self, centre: float, width: float) -> Array:
        """Band with vertical edges and 50 dB suppression beside it (mean over a bin)."""
        low, high = centre - width / 2, centre + width / 2
        inside = ((self.lam >= low - 1e-9) & (self.lam <= high + 1e-9)).astype(float)
        bins = slice(self.n_lines, None)
        half = self.width[bins] / 2
        both = np.minimum(self.lam[bins] + half, high) - np.maximum(self.lam[bins] - half, low)
        inside[bins] = np.clip(both, 0, None) / self.width[bins]
        return np.asarray(np.maximum(inside, 1e-5))

    def _reflection(self, part: Part, lam: float) -> Array:
        """Reflectivity of one grating; the bins pass (their share is in the own channel)."""
        band = self._band(lam, float(part["width_nm"])) * float(part["reflectivity"]) / 100
        band[self.n_lines :] = 0.0
        return np.where(band > 1e-4, band, 0.0)

    def scatter(self, part: Part, port: str) -> list[tuple[str, Array, Array, Array]]:
        """Where light goes that enters a passive part: (exit, factor, delay, smear)."""
        one, zero = np.ones(self.lam.size), np.zeros(self.lam.size)
        other = {"a": "b", "b": "a"}.get(port, "")
        kind = part.kind
        if kind in FIBERS:
            km = part.length_m * 1e-3
            loss = float(part.loss_curve()[1][-1])
            d = self.lam - LAMBDA_REF_NM
            slope = float(part["slope"])
            extra = (float(part["dispersion"]) * d + slope * d**2 / 2) * km * 1e-3
            delay = part.length_m * part.n_g / C0 * 1e9 + extra
            smear = (float(part["dispersion"]) + slope * d) * self.width * km * 1e-3
            return [(other, one * _db(loss), delay, smear)]
        if kind == "loss":
            return [(other, one * _db(part["loss_db"]), zero, zero)]
        if kind == "mirror":
            return [("a", one * float(part["reflectivity"]) / 100, zero, zero)]
        if kind in ("fbg", "array"):
            lams = part.wavelengths
            if port == "b":
                lams = lams[::-1]
            step = 0.0
            if kind == "array":
                step = float(part["spacing_cm"]) * 1e-2 * _P.ns_per_m
            out = []
            passed = one
            for i, lam in enumerate(lams):
                r = self._reflection(part, lam)
                out.append((port, passed**2 * r, zero + 2 * i * step, zero))
                passed = passed * (1 - r)
            return [*out, (other, passed, zero + (len(lams) - 1) * step, zero)]
        if kind == "isolator":
            back = 0.0 if port == "a" else float(part["isolation_db"])
            return [(other, one * _db(float(part["loss_db"]) + back), zero, zero)]
        if kind == "filter":
            shape = self._flat_band if part["shape"] == "flat" else self._band
            band = shape(float(part["wavelength_nm"]), float(part["width_nm"]))
            return [(other, band * _db(part["loss_db"]), zero, zero)]
        if kind == "circulator":
            target = {"1": "2", "2": "3"}.get(port)
            return [(target, one * _db(part["loss_db"]), zero, zero)] if target else []
        if kind == "coupler":
            straight = float(part["ratio"]) / 100
            exits = {"1": "34", "2": "43", "3": "12", "4": "21"}[port]
            t = _db(part["loss_db"])
            return [
                (exits[0], one * straight * t, zero, zero),
                (exits[1], one * (1 - straight) * t, zero, zero),
            ]
        return []

    def stray(self, part: Part, port: str) -> list[tuple[str, Array, Array, Array]]:
        """Light thrown back at the entrance of a part, like :meth:`scatter`; empty without."""
        back = float(part.values.get("return_db", 0.0))
        if back <= 0:
            return []
        zero = np.zeros(self.lam.size)
        return [(port, np.ones(self.lam.size) * _db(back), zero, zero)]

    def _passed(self, part: Part, port: str) -> list[tuple[str, Array, Array, Array]]:
        """Like :meth:`scatter`, but no more light than the reflection at the entrance leaves."""
        ways = self.scatter(part, port)
        back = float(part.values.get("return_db", 0.0))
        if back <= 0 or not ways:
            return ways
        through = np.asarray(sum(w[1] for w in ways))
        # the loss of a connector contains its reflection
        left = np.minimum(1.0, (1 - _db(back)) / np.maximum(through, 1e-12))
        return [(exit_, g * left, d, s) for exit_, g, d, s in ways]

    def _search(self) -> None:
        """Follow the light from every output, strongest ways first."""
        self.arrivals: list[Way] = []
        self.passages: list[Way] = []
        self.others: list[Way] = []
        """Light arriving at parts without a picture of it (connectors, couplers, ...)."""
        self.open_ports: set[Port] = set()
        table: dict[Port, list[tuple[bool, str, Array, Array, Array]]] = {}
        count = itertools.count()
        self.cut = False
        starts = [(p.id, side) for p in self.boas for side in "ab"]
        starts += [(p.id, "b") for p in self.sources]
        zero = np.zeros(self.lam.size)
        for start in starts:
            queue = [(-1.0, next(count), start, np.ones(self.lam.size), zero, zero, False)]
            for _ in range(MAX_WAYS):
                if not queue:
                    break
                _strength, _n, port, gain, delay, smear, stray = heapq.heappop(queue)
                entrance = self.partner.get(port)
                if entrance is None:
                    self.open_ports.add(port)
                    continue
                part = self.bench.parts[entrance[0]]
                way = Way(start, entrance, gain, delay, smear, stray)
                if part.kind in ("boa", "source", *DETECTORS):
                    if part.kind == "photodiode":
                        coax = float(part["coax_m"]) * COAX_NS_PER_M
                        way = way._replace(delay=delay + coax)
                    if part.kind != "source":
                        self.arrivals.append(way)
                    continue
                if part.kind in GRATINGS or (part.kind in FIBERS and part.length_m > 0):
                    self.passages.append(way)
                else:
                    self.others.append(way)
                if entrance not in table:
                    table[entrance] = [
                        *((False, *x) for x in self._passed(part, entrance[1])),
                        *((True, *x) for x in self.stray(part, entrance[1])),
                    ]
                for back, exit_, g, d, s in table[entrance]:
                    new = gain * g
                    top = float(new.max())
                    if top > FLOOR:
                        to = (part.id, exit_)
                        item = (-top, next(count), to, new, delay + d, smear + s, stray or back)
                        heapq.heappush(queue, item)
            else:
                self.cut = True

    def _edges(self) -> dict[Port, list[tuple[Port, Way]]]:
        """BOA output → next BOA output, without the light thrown back by connectors."""
        boas = {p.id for p in self.boas}
        out: dict[Port, list[tuple[Port, Way]]] = {(b, s): [] for b in boas for s in "ab"}
        for w in self.arrivals:
            if w.source[0] in boas and w.target[0] in boas and not w.stray:
                through = (w.target[0], "b" if w.target[1] == "a" else "a")
                out[w.source].append((through, w))
        return out

    def _feedback(self) -> bool:
        """Whether the light beside the followed wavelengths comes back to where it started."""
        graph = {
            node: {to for to, w in ways if float(w.gain[self.n_lines :].max()) > 1e-7}
            for node, ways in self._edges().items()
        }
        for start, first in graph.items():
            seen: set[Port] = set()
            todo = list(first)
            while todo:
                node = todo.pop()
                if node == start:
                    return True
                if node not in seen:
                    seen.add(node)
                    todo += graph[node]
        return self._stray_feedback()

    def _stray_feedback(self) -> bool:
        """Whether reflections close a loop in which light beside the lines is amplified."""
        if not any(w.stray for w in self.arrivals):
            return False
        nodes = [(p.id, side) for p in self.boas for side in "ab"]
        place = {node: i for i, node in enumerate(nodes)}
        small = {p.id: _gain_db(p) for p in self.boas}
        step = np.full((len(nodes), len(nodes)), -np.inf)
        for w in self.arrivals:
            top = float(w.gain[self.n_lines :].max())
            if top <= 0 or w.source not in place or w.target[0] not in small:
                continue
            i = place[w.source]
            j = place[w.target[0], "b" if w.target[1] == "a" else "a"]
            step[i, j] = max(step[i, j], 10 * math.log10(top) + small[w.target[0]])
        whole = step
        for _ in nodes:
            if np.diag(whole).max() > 0:
                return True
            whole = (whole[:, :, None] + step[None, :, :]).max(axis=1)
        return False

    def _find_loops(self) -> list[Loop]:
        """Closed ways of every followed wavelength, lowest loss first."""
        edges = self._edges()
        order = {node: i for i, node in enumerate(sorted(edges))}
        found: list[Loop] = []
        for k, lam in enumerate(self.lines):
            strong = {
                node: sorted(
                    ((to, float(w.gain[k]), float(w.delay[k])) for to, w in ways if w.gain[k] > 0),
                    key=lambda x: -x[1],
                )[:12]
                for node, ways in edges.items()
            }
            for start in strong:
                todo: list[tuple[Port, float, float, tuple[Port, ...]]] = [(start, 1.0, 0.0, ())]
                while todo:
                    node, gain, delay, path = todo.pop()
                    for to, g, d in strong[node]:
                        if to == start:
                            loss = -10 * math.log10(gain * g)
                            found.append(Loop(float(lam), delay + d, loss, len(path) + 1))
                        elif order[to] > order[start] and to not in path and gain * g > FLOOR:
                            todo.append((to, gain * g, delay + d, (*path, to)))
        found.sort(key=lambda x: (x.loss_db / x.boas, x.wavelength_nm))
        seen: dict[tuple[float, float, int], Loop] = {}
        for loop in found:
            key = (loop.wavelength_nm, round(loop.round_trip_ns, 4), round(loop.loss_db))
            seen.setdefault(key, loop)
        return list(seen.values())[:60]

    def best_loop(self, lam_nm: float) -> Loop | None:
        """Loop with the lowest loss per BOA pass for the wavelength next to ``lam_nm``."""
        if not self.loops:
            return None
        near = min((x.wavelength_nm for x in self.loops), key=lambda x: abs(x - lam_nm))
        return next(x for x in self.loops if x.wavelength_nm == near)

    @property
    def period_ns(self) -> float:
        """Time between two drive periods.

        Raises:
            ValueError: If the offset or the harmonic does not fit.
        """
        gen = self.bench.generator
        loop = self.best_loop(float(gen["resonant_nm"])) if gen["mode"] == "loop" else None
        if loop is None:
            return 1e9 / float(gen["frequency_hz"])
        period = (loop.round_trip_ns - float(gen["detune_ns"])) / int(gen["harmonic"])
        if period <= 1.0:
            raise ValueError("The offset Δt or the harmonic is too large for this round trip")
        return float(period)

    def _check(self) -> None:
        """Hints for the user."""
        gen, parts = self.bench.generator, self.bench.parts
        if self.boas and not self.loops:
            self.notes.append("No closed loop through a BOA: only noise (ASE), no laser.")
            if gen["mode"] == "loop":
                self.notes.append("Without a loop the frequency value of the generator is used.")
        if not self.boas and not self.sources:
            self.notes.append("There is no light yet: add a BOA or a laser source.")
        used = {parts[p].title + " " + port for p, port in self.open_ports}
        if used:
            self.notes.append("Open ends absorb the light: " + ", ".join(sorted(used)) + ".")
        if self.cut:
            self.notes.append("Very many ways of the light: the weakest ones are left out.")
        if self.broad:
            step = self.width[-1]
            self.notes.append(
                f"All wavelengths can circulate. They are calculated in steps of {step:.1f} nm, so "
                "the width of the laser line is not a prediction."
            )


# --------------------------------------------------------------------------- simulation
def level(gen: dict[str, Any], t: Array, period: float) -> Array:
    """Waveform of the generator 0 … 1, repeated with the period."""
    measured = gen["shape"] == "measured"
    p = replace(
        _P,
        pulse_shape="edges" if measured else gen["shape"],
        drive_shape=pulse_points(gen) if measured else (),
        pulse_ns=gen["pulse_ns"],
        rise_ns=gen["rise_ns"],
        fall_ns=gen["fall_ns"],
    )
    out = np.zeros_like(t)
    first, last = _window(gen)
    reach = range(-math.ceil((last - t.min()) / period), math.ceil((t.max() - first) / period) + 1)
    for n in reach if len(reach) < 200 else range(-100, 100):
        for i in range(int(gen["count"])):
            out += drive(p, t - n * period - i * float(gen["gap_ns"]))
    return np.asarray(np.minimum(out, 1.0))


DIRECT_OHM = 1e6
"""So large that the current follows the shape of the generator, whatever the BOA does."""


def drive_volts(current: float, resistor_ohm: float) -> float:
    """Voltage in front of the series resistor that gives a peak current [mA]."""
    return current * 1e-3 * (resistor_ohm + DIODE_OHM) + DIODE_V


def pulse_points(gen: dict[str, Any]) -> tuple[tuple[float, float], ...]:
    """Points of a measured pulse.

    Raises:
        ValueError: If they are missing or cannot be read.
    """
    try:
        points = [x.split() for x in str(gen["points"]).split(";") if x.strip()]
        out = tuple((float(t), float(y)) for t, y in points)
    except ValueError as exc:
        raise ValueError("The points of the measured pulse cannot be read") from exc
    if len(out) < 2 or any(b[0] <= a[0] for a, b in itertools.pairwise(out)):
        raise ValueError("Load a measured pulse at the function generator, or choose another shape")
    return out


def _window(gen: dict[str, Any]) -> tuple[float, float]:
    """Start and end of the drive pulse(s) with their edges."""
    width = float(gen["pulse_ns"])
    if gen["shape"] == "measured":
        points = pulse_points(gen)
        first, last = points[0][0] - 5, points[-1][0] + 5
    elif gen["shape"] == "edges":
        margin = 2 * max(float(gen["rise_ns"]), float(gen["fall_ns"])) + 5
        first, last = -margin, width + margin
    else:
        first, last = -width - 5, 2 * width + 5
    return first, last + (int(gen["count"]) - 1) * float(gen["gap_ns"])


class _Emitter:
    """Light leaving one port, stored for the time around every drive pulse."""

    def __init__(
        self, t: Array, period: float, closed: bool, data: npt.NDArray[np.float32]
    ) -> None:
        self.t, self.period, self.closed, self.data = t, period, closed, data
        self.dt = float(t[1] - t[0])
        self.steady = data.shape[0] == 1
        """The same light in every period (laser source)."""

    def at(self, when: Array, channels: npt.NDArray[np.intp]) -> Array:
        """Power at absolute times [channel, time] (0 = first drive pulse)."""
        n, shots = self.t.size, self.data.shape[0]
        shot = np.floor((when - self.t[0]) / self.period).astype(int)
        pos = (when - self.t[0] - shot * self.period) / self.dt
        i = pos.astype(int)
        w = pos - i
        ch = np.broadcast_to(channels[:, None], when.shape)
        ok = (shot >= 0) & (i < n)
        after, follow = i + 1, shot
        ok_next = ok & (after < n)
        if self.closed:  # the next pulse follows without a gap
            wrap = after >= n
            after, follow = np.where(wrap, 0, after), shot + wrap
            ok_next = ok
        if self.steady:
            now = nxt = np.zeros_like(shot)
        else:
            ok, ok_next = ok & (shot < shots), ok_next & (follow < shots)
            now, nxt = np.clip(shot, 0, shots - 1), np.clip(follow, 0, shots - 1)
        a = self.data[now, ch, np.minimum(i, n - 1)] * ok
        b = self.data[nxt, ch, np.minimum(after, n - 1)] * ok_next
        return np.asarray(a * (1 - w) + b * w, dtype=float)


class _Way(NamedTuple):
    """A way with only its used channels, prepared for the simulation."""

    emitter: _Emitter
    channels: npt.NDArray[np.intp]
    gain: Array
    delays: Array
    """[sample of the smearing, channel]"""


def _offsets(n: int, gauss: bool) -> Array:
    """``n`` equally strong samples of a band, in units of its width (Gaussian: FWHM)."""
    x = (np.arange(n) + 0.5) / n
    if not gauss or n == 1:
        return np.asarray(x - 0.5)
    x = ndtri(x)
    return np.asarray(x / x.std() / math.sqrt(8 * math.log(2)))


def _prepare(w: Way, emitter: _Emitter, narrow: npt.NDArray[np.bool_], limit: float = 0.0) -> _Way:
    """Used channels of a way; ``narrow`` = channels with a Gaussian line, the others are flat."""
    used = np.flatnonzero(w.gain > limit)
    smear = np.abs(w.smear[used])
    line = narrow[used]
    # a Gaussian reaches further than a flat band and needs more samples
    longest = float((smear * np.where(line, 2, 1)).max(initial=0.0))
    n = int(np.clip(math.ceil(longest / 0.4), 1, 9))
    offsets = np.where(line, _offsets(n, True)[:, None], _offsets(n, False)[:, None])
    return _Way(emitter, used, w.gain[used], w.delay[used] + offsets * smear)


def _light(ways: list[_Way], when: Array, channels: int) -> Array:
    """Power of all ways [channel, time] at absolute times (same for all channels)."""
    out = np.zeros((channels, when.size))
    for w in ways:
        total = np.zeros((w.channels.size, when.size))
        for d in w.delays:
            total += w.emitter.at(when - d[:, None], w.channels)
        out[w.channels] += total * (w.gain / len(w.delays))[:, None]
    return out


@dataclass
class BoaTrace:
    """What happens at one BOA: [period, time]; powers of all wavelengths together in W."""

    t_ns: Array
    level: Array
    current_ma: Array
    into: dict[str, Array]
    out: dict[str, Array]
    gain_db: Array


class Moment(NamedTuple):
    """Light in one fiber: power [channel, position] from port a to b and back (last = rest)."""

    x_m: Array
    forward: Array
    backward: Array


class BenchResult:
    """Finished simulation of a setup."""

    def __init__(
        self,
        net: Network,
        period: float,
        shots: int,
        emitters: dict[Port, _Emitter],
        traces: dict[str, BoaTrace],
    ) -> None:
        """Keep the light of all outputs."""
        self.net, self.period_ns, self.shots = net, period, shots
        self.emitters, self.traces = emitters, traces
        self.inputs: dict[Port, list[_Way]] = {}
        self._strongest: dict[Port, list[Way]] = {}
        for w in (*net.passages, *net.arrivals):
            self._strongest.setdefault(w.target, []).append(w)
            self.inputs.setdefault(w.target, []).append(self._ready(w))
        for w in net.others:
            self._strongest.setdefault(w.target, []).append(w)
        self.first = min((e.t[0] for e in emitters.values()), default=0.0)

    @property
    def lines(self) -> Array:
        """Followed wavelengths [nm]."""
        return self.net.lines

    def _ready(self, w: Way) -> _Way:
        return _prepare(w, self.emitters[w.source], self.net.gaussian, 1e-9)

    def _ways(self, port: Port) -> list[_Way]:
        """Light arriving at a port; prepared at the first use."""
        if port not in self.inputs:
            ways = self._strongest.get(port, [])
            self.inputs[port] = [self._ready(w) for w in ways]
        return self.inputs[port]

    def merge(self, x: Array) -> Array:
        """Followed channels and the sum of the bins as last one [channel, ...]."""
        n = self.net.n_lines
        return np.concatenate([x[:n], x[n:].sum(axis=0, keepdims=True)])

    def main_ways(self, port: Port) -> list[Way]:
        """Ways that reach a port with at least 1/3000 of the strongest one."""
        ways = self._strongest.get(port, [])
        top = max((float(w.gain.max()) for w in ways), default=0.0)
        return [w for w in ways if float(w.gain.max()) >= top / 3000]

    def fiber(self, part_id: str, shot: int, t_ns: float, x_m: Array | None = None) -> Moment:
        """Light along a fiber at a time after the start of drive pulse ``shot``.

        ``x_m`` = distances from port a, otherwise the whole fiber in 80 steps.
        """
        part = self.net.bench.parts[part_id]
        length = part.length_m
        x = np.linspace(0, length, 80) if x_m is None else np.clip(x_m, 0, length)
        now = shot * self.period_ns + t_ns
        rows = [
            self._along(part, self.inputs.get((part_id, port), []), now, way, port)
            for port, way in (("a", x), ("b", length - x))
        ]
        return Moment(x, rows[0], rows[1])

    def gratings(self, part_id: str, shot: int, t_ns: float, points: int = 160) -> Moment:
        """Light between the gratings of an array and a little in front of and behind them.

        Forward = away from port a. Every wavelength turns round at its own grating.
        """
        part = self.net.bench.parts[part_id]
        places = np.array([x for x, _lam in part.gratings])
        mirrors = np.array([self.net._reflection(part, lam) for _x, lam in part.gratings])
        length = float(places[-1])
        lead = float(places[1]) / 2 if places.size > 1 and places[1] > 0 else 0.05
        x = np.linspace(-lead, length + lead, points)
        now = shot * self.period_ns + t_ns
        out = [np.zeros((self.net.lam.size, points)) for _ in "ab"]
        for side, port in enumerate("ab"):
            at, mirror, way = places, mirrors, x
            if port == "b":
                at, mirror, way = length - places[::-1], mirrors[::-1], length - x
            # share of the light left behind the gratings in front of a place [grating, channel]
            passed = np.cumprod(np.vstack([np.ones(self.net.lam.size), 1 - mirror]), axis=0)
            behind = passed[np.searchsorted(at, way)]  # [position, channel]
            for w in self.inputs.get((part_id, port), []):
                ch, middle = w.channels, w.delays.mean(axis=0)[:, None]
                gain = w.gain[:, None]
                when = now - middle - way * _P.ns_per_m
                out[side][ch] += w.emitter.at(when, ch) * gain * behind[:, ch].T
                for i, place in enumerate(at):
                    if not mirror[i, ch].any():
                        continue
                    when = now - middle - (2 * place - way) * _P.ns_per_m
                    share = passed[i, ch] ** 2 * mirror[i, ch] / np.maximum(behind[:, ch], 1e-12)
                    back = w.emitter.at(when, ch) * gain * share.T * (way < place)
                    out[1 - side][ch] += back
        return Moment(x, self.merge(out[0]), self.merge(out[1]))

    def _along(self, part: Part, ways: list[_Way], now: float, x: Array, port: str) -> Array:
        """Power at distances ``x`` from the entrance."""
        lam = self.net.lam
        _exit, _loss, delay, _s = self.net.scatter(part, "a")[0]
        length = max(part.length_m, 1e-9)
        out = np.zeros((lam.size, x.size))
        for w in ways:
            per_m = delay[w.channels] / length
            middle = w.delays.mean(axis=0)
            when = now - middle[:, None] - per_m[:, None] * x
            out[w.channels] += w.emitter.at(when, w.channels) * w.gain[:, None]
        return self.merge(out * _passed(part, x, port))

    def pulses(self, part_id: str, shot: int, t_ns: float) -> list[tuple[int, int, float, float]]:
        """Pulses on the way in a long fiber: (channel, direction, place [m], peak power [W])."""
        part = self.net.bench.parts[part_id]
        _exit, _loss, delay, _s = self.net.scatter(part, "a")[0]
        now = shot * self.period_ns + t_ns
        n = self.net.n_lines
        out = []
        for port, direction in (("a", 1), ("b", -1)):
            for w in self.inputs.get((part_id, port), []):
                peaks, middle = self._peaks(w.emitter)
                for j, k in enumerate(w.channels):
                    if k > n or (k == n and not self.net.broad):
                        continue  # the bins are drawn as one dot at their strongest wavelength
                    if k == n:
                        shown = peaks[min(shot, peaks.shape[0] - 1), w.channels[j:]]
                        j += int(np.argmax(shown * w.gain[j:]))
                        k = int(w.channels[j])
                    transit = float(delay[k])
                    age = now - float(w.delays[:, j].mean()) - middle
                    newest = math.floor(age / self.period_ns)
                    oldest = math.ceil((age - transit) / self.period_ns)
                    for s in range(max(oldest, 0), min(newest, self.shots - 1) + 1):
                        share = (age - s * self.period_ns) / transit
                        power = peaks[min(s, peaks.shape[0] - 1), k] * w.gain[j]
                        power *= float(_passed(part, np.array(share * part.length_m), port))
                        place = share if direction > 0 else 1 - share
                        out.append((min(k, n), direction, place * part.length_m, float(power)))
        return out

    def _peaks(self, e: _Emitter) -> tuple[Array, float]:
        """Peak power [period, channel] and middle of the pulse."""
        if not hasattr(e, "peaks"):
            e.peaks = e.data.max(axis=2)  # type: ignore[attr-defined]
            total = e.data[-1].sum(axis=0)
            e.middle = float((total * e.t).sum() / max(float(total.sum()), 1e-300))  # type: ignore[attr-defined]
        return e.peaks, e.middle  # type: ignore[attr-defined]

    def middle(self, port: Port) -> float:
        """Middle of the pulse leaving a BOA or source, after the drive pulse [ns]."""
        return self._peaks(self.emitters[port])[1]

    def is_long(self, part_id: str) -> bool:
        """Whether a pulse is only a dot in this fiber."""
        window = max((e.t[-1] - e.t[0] for e in self.emitters.values()), default=100.0)
        return self.net.bench.parts[part_id].length_m * _P.ns_per_m > 4 * window

    def signal(self, part_id: str, shot: int, side: str = "a") -> tuple[Array, Array]:
        """Power over time arriving at a detector or at any port, [channel, time] in W.

        Only the times when light of drive pulse ``shot`` arrives; NaN between them.
        """
        port = (part_id, side)
        spans = []
        for w in self.main_ways(port):
            e = self.emitters[w.source]
            d = w.delay[w.gain > float(w.gain.max()) / 3000]
            spans.append((float(e.t[0] + d.min()), float(e.t[-1] + d.max())))
        times: list[Array] = []
        for a, b in _union(spans):
            times += [np.arange(a, b, max(0.2, (b - a) / 6000)), np.array([np.nan])]
        if not times:
            return np.zeros(0), np.zeros((self.net.n_lines + 1, 0))
        t = np.concatenate(times[:-1])
        gap = np.isnan(t)
        when = np.where(gap, 0.0, t) + shot * self.period_ns
        power = self.merge(_light(self._ways(port), when, self.net.lam.size))
        limit = float(self.net.bench.parts[part_id].values.get("bandwidth_mhz", 0.0))
        if limit > 0:  # Gaussian response, 1/√2 of the signal at the bandwidth
            sigma = math.sqrt(math.log(2)) / (2 * math.pi * limit * 1e-3)
            for piece in np.split(np.arange(t.size), np.flatnonzero(gap)):
                use = piece[~gap[piece]]
                if use.size > 1:
                    width = sigma / float(t[use[1]] - t[use[0]])
                    power[:, use] = gaussian_filter1d(power[:, use], width, axis=1, mode="constant")
        power[:, gap] = np.nan
        return t, power

    def at_place(
        self, part_id: str, port: str, shot: int, x_m: float
    ) -> tuple[Array, Array, Array]:
        """Light that entered a fiber at ``port``, ``x_m`` behind this port.

        Returns:
            Times after drive pulse ``shot`` [ns], power [channel, time] of the followed wavelengths
            and the other light [W], and the energy per period of all channels [J].
        """
        part = self.net.bench.parts[part_id]
        way = x_m / max(part.length_m, 1e-9)
        delay, smear = (x * way for x in self.net.scatter(part, "a")[0][2:])
        share = float(_passed(part, np.array(x_m), port))
        spans = []
        for w in self.main_ways((part_id, port)):
            e = self.emitters[w.source]
            d = (w.delay + delay)[w.gain > float(w.gain.max()) / 3000]
            spans.append((float(e.t[0] + d.min()), float(e.t[-1] + d.max())))
        if not spans:
            return np.zeros(0), np.zeros((self.net.n_lines + 1, 0)), np.zeros(self.net.lam.size)
        # only the time around the strongest way: the others are far away in a long fiber
        ways = self.main_ways((part_id, port))
        best = max(range(len(ways)), key=lambda i: float(ways[i].gain.max()))
        first, last = next((a, b) for a, b in _union(spans) if a <= spans[best][0] <= b)
        t = np.arange(first, last, max(0.2, (last - first) / 6000))
        late = [
            self._ready(w._replace(delay=w.delay + delay, smear=w.smear + smear))
            for w in self._strongest.get((part_id, port), [])
        ]
        power = self.merge(_light(late, t + shot * self.period_ns, self.net.lam.size)) * share
        return t, power, self.energies((part_id, port), shot) * share

    def spectrum_of(self, energy: Array, rbw_nm: float, lam_nm: Array) -> Array:
        """Mean power per resolution bandwidth [W] for an energy per period and channel [J]."""
        return self._spread(None, energy / (self.period_ns * 1e-9), lam_nm, rbw_nm)

    def energies(self, port: Port, shot: int) -> Array:
        """Energy per drive period arriving at a port, for every channel [J]."""
        out = np.zeros(self.net.lam.size)
        for w in self._ways(port):
            e = w.emitter
            s = 0 if e.steady else shot
            out[w.channels] += e.data[s, w.channels].sum(axis=1) * e.dt * 1e-9 * w.gain
        return out

    def spectrum(self, part_id: str, shot: int, lam_nm: Array) -> Array:
        """Mean power per resolution bandwidth at an OSA [W], pulses repeated as in ``shot``.

        This is what a real OSA shows: it needs many pulses for one sweep.
        """
        energy = self.energies((part_id, "a"), shot)
        return self._spread(part_id, energy / (self.period_ns * 1e-9), lam_nm)

    def spectrum_now(self, part_id: str, shot: int, t_ns: float, lam_nm: Array) -> Array:
        """Power per resolution bandwidth arriving at an OSA at one moment [W]."""
        when = np.array([shot * self.period_ns + t_ns])
        ways = self.inputs.get((part_id, "a"), [])
        return self._spread(part_id, _light(ways, when, self.net.lam.size)[:, 0], lam_nm)

    def _spread(
        self, part_id: str | None, power: Array, lam_nm: Array, rbw_nm: float = 0.1
    ) -> Array:
        """Power of the channels [W] over the wavelength, seen with the resolution of an OSA."""
        net, n = self.net, self.net.n_lines
        rbw = rbw_nm
        if part_id is not None:
            rbw = float(net.bench.parts[part_id].values.get("rbw_nm", rbw_nm))
        density = power[n:] / net.width[n:]
        out = np.interp(lam_nm, net.lam[n:], density, left=0, right=0) * rbw
        for k in np.flatnonzero(net.narrow):
            floor = np.interp(net.lam[k], net.lam[n:], density)
            line = max(power[k] - floor * net.width[k], 0.0)
            width = math.hypot(net.width[k], rbw)
            y = np.exp(-4 * math.log(2) * ((lam_nm - net.lam[k]) / width) ** 2)
            out = out + line * min(rbw / (width * 1.0645), 1.0) * y
        return np.asarray(out)

    def build_up(self, boa: str, side: str) -> Array:
        """Energy leaving a BOA [period, channel] in J (last = other light)."""
        e = self.emitters[(boa, side)]
        return self.merge((e.data.sum(axis=2, dtype=float) * e.dt * 1e-9).T).T

    def steady_from(self, part: float = 0.02) -> int | None:
        """First drive pulse (from 1) after which the light of the BOAs no longer changes.

        From this pulse on every wavelength stays within ``part`` of the strongest one, and the other
        light within ``part`` of itself. ``None`` if this is not reached early enough before the
        last pulse to be sure.
        """
        if not self.traces:
            return None
        energy = np.concatenate([self.build_up(b, s) for b in self.traces for s in "ab"], axis=1)
        width = self.net.n_lines + 1
        limit = np.empty(energy.shape[1])
        for i in range(0, limit.size, width):
            limit[i : i + width - 1] = part * energy[-1, i : i + width - 1].max(initial=0.0)
            limit[i + width - 1] = part * energy[-1, i + width - 1]
        off = np.flatnonzero((np.abs(energy - energy[-1]) > limit + 1e-30).any(axis=1))
        first = int(off[-1]) + 1 if off.size else 0
        return first + 1 if first < min(0.8 * self.shots, self.shots - 5) else None

    def timeline(self) -> tuple[Array, list[tuple[str, float]]]:
        """Times for the animation over one period, and moments to jump to.

        Fine steps while a pulse is in short parts or enters or leaves a long fiber, big steps on
        the long ways.
        """
        period = self.period_ns
        spans: list[tuple[float, float]] = []
        marks: list[tuple[str, float]] = [("Drive pulse on", 0.0)]
        for part_id, port in self.inputs:
            part = self.net.bench.parts[part_id]
            for i, w in enumerate(self.main_ways((part_id, port))):
                e = self.emitters[w.source]
                k = int(np.argmax(w.gain))
                a, b = float(e.t[0] + w.delay[k]), float(e.t[-1] + w.delay[k])
                middle = float(w.delay[k]) + self._peaks(e)[1]
                long = part.kind in FIBERS and self.is_long(part_id)
                transit = part.length_m * _P.ns_per_m
                if long:
                    spans.append((a + transit, b + transit))
                    if i == 0:
                        marks.append((f"Into {part.title} at {port}", middle % period))
                        marks.append((f"Out of {part.title}", (middle + transit) % period))
                    transit = 0.0
                elif part.kind in (*DETECTORS, *GRATINGS) and i == 0:
                    marks.append((f"At {part.title}", middle % period))
                if part.kind == "photodiode":  # the signal is in the cable before
                    a -= float(part["coax_m"]) * COAX_NS_PER_M
                spans.append((a, b + transit))
        for e in self.emitters.values():
            spans.append((float(e.t[0]), float(e.t[-1])))
        cut: list[tuple[float, float]] = []
        for a, b in spans:
            if b - a >= period:
                cut = [(0.0, period)]
                break
            a, b = a % period, a % period + (b - a)
            cut.append((a, min(b, period)))
            if b > period:
                cut.append((0.0, b - period))
        cut = _union(cut)
        busy = sum(b - a for a, b in cut)
        step = max(0.5, busy / 4000)
        times: list[Array] = []
        last = 0.0
        for a, b in [*cut, (period, period)]:
            if a - last > step:
                n = int(np.clip((a - last) / 50, 2, 60))
                times.append(np.linspace(last, a, n)[:-1])
            if b > a:
                times.append(np.arange(a, b, step))
            last = b
        return np.unique(np.concatenate(times)), sorted(set(marks), key=lambda x: x[1])


def _passed(part: Part, way_m: Array, port: str) -> Array:
    """Share of the light left after a way into a fiber from one of its ports."""
    x, y = part.loss_curve()
    if port == "a":
        loss = np.interp(way_m, x, y)
    else:
        loss = y[-1] - np.interp(x[-1] - np.asarray(way_m), x, y)
    return np.asarray(10 ** (-loss / 10))


def sections_text(trace: OtdrTrace, n_g: float) -> str:
    """Text for the measured sections of a spool with the group index ``n_g``.

    An OTDR measures times. The lengths are converted from the group index of the instrument, so
    that the round trip time stays as it was measured.
    """
    factor = trace.n_g / n_g if trace.n_g else 1.0
    return "; ".join(
        f"{s.km * factor:.4f} x {s.db_km / factor:.4f}" + (f" + {s.end_db:.3f}" if s.end_db else "")
        for s in trace.sections
    )


def _union(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Join overlapping intervals."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def run_bench(bench: Bench, dt: float = 0.1, net: Network | None = None) -> BenchResult:
    """Simulate a setup from the first drive pulse on.

    ``net`` = known light paths of this setup, if only the generator has changed since then.

    Raises:
        ValueError: If the setup cannot be simulated; the text says what to change.
    """
    if net is None:
        net = Network(bench)
    net.bench.generator = bench.generator
    period = net.period_ns
    gen = bench.generator
    looped = gen["mode"] == "loop" and bool(net.loops)
    shots = int(gen["rounds"]) * (int(gen["harmonic"]) if looped else 1)
    if shots > MAX_SHOTS:
        raise ValueError(f"Round trips times harmonic: at most {MAX_SHOTS} pulses are possible")
    first, last = _window(gen)
    closed = last - first >= period
    if closed:
        first, last = 0.0, period
    n = math.ceil((last - first) / dt)
    if n > 40000:
        dt = (last - first) / 40000
        n = 40000
    if closed:
        dt = period / n
    base = first + np.arange(n) * dt
    size = 4.0 * 2 * len(net.boas) * shots * net.lam.size * n
    if size > MAX_BYTES:
        raise ValueError(
            f"This needs {size / 1e9:.0f} GB of memory. Use fewer round trips, a lower harmonic or "
            "shorter pulses."
        )
    late = {p.id: float(p["delay_ns"]) for p in (*net.boas, *net.sources)}
    shape = level(gen, base, period)
    emitters: dict[Port, _Emitter] = {}
    for p in net.sources:
        light = np.zeros((1, net.lam.size, n), dtype=np.float32)
        k = int(np.argmin(np.abs(net.lines - float(p["wavelength_nm"]))))
        light[0, k] = shape * float(p["power_mw"]) * 1e-3
        emitters[(p.id, "b")] = _Emitter(base + late[p.id], period, closed, light)
    for p in net.boas:
        for side in "ab":
            light = np.zeros((shots, net.lam.size, n), dtype=np.float32)
            emitters[(p.id, side)] = _Emitter(base + late[p.id], period, closed, light)
    traces = _run_boas(net, gen, emitters, shape, shots) if net.boas else {}
    return BenchResult(net, period, shots, emitters, traces)


def run_until_steady(bench: Bench) -> BenchResult:
    """Simulate with more and more round trips until the light no longer changes.

    The number of round trips is stored in ``bench.generator``. It ends without a steady state at
    the largest possible number.
    """
    net = Network(bench)
    most = int(next(p.high for p in GENERATOR if p.key == "rounds"))
    rounds = max(int(bench.generator["rounds"]), 40)
    bench.generator["rounds"] = rounds
    result = run_bench(bench, net=net)
    while result.steady_from() is None and rounds < most and result.traces:
        more = min(2 * rounds, most)
        bench.generator["rounds"] = more
        try:
            result = run_bench(bench, net=net)
        except ValueError:  # too much memory or too many pulses
            bench.generator["rounds"] = rounds
            break
        rounds = more
    return result


def _run_boas(
    net: Network,
    gen: dict[str, Any],
    emitters: dict[Port, _Emitter],
    shape: Array,
    shots: int,
) -> dict[str, BoaTrace]:
    """Calculate all BOAs in short blocks in the order of time.

    A block is shorter than the shortest way from a BOA to a BOA, so its input is always known.
    """
    boas = {p.id for p in net.boas}
    any_e = emitters[(net.boas[0].id, "a")]
    n, dt, period = any_e.t.size, any_e.dt, any_e.period
    ways: dict[Port, list[_Way]] = {}
    shortest = float(n * dt)
    for w in net.arrivals:
        if w.target[0] in boas:
            ready = _prepare(w, emitters[w.source], net.gaussian)
            ways.setdefault(w.target, []).append(ready)
            if w.source[0] in boas:
                shortest = min(shortest, float(ready.delays.min()))
    block = math.floor(shortest / dt) - 1
    if block < 1:
        raise ValueError(
            "There must be at least a few centimetres of fiber between a BOA and the next "
            "mirror, BOA or part with a return loss"
        )
    block = min(block, n)
    models: dict[str, _Boa] = {}
    traces: dict[str, BoaTrace] = {}
    ref: dict[str, int] = {}
    for p in net.boas:
        t = emitters[(p.id, "a")].t
        names = ("gain_db", "psat_dbm", "p10_dbm", "gain_offset_db")
        names += ("sat_offset_db", "carrier_ns", "noise_figure_db", "gain_center_nm")
        values = {k: p[k] for k in (*names, "gain_width_nm")}
        params = replace(
            _P,
            ch2_v=drive_volts(float(gen["current_ma"]), DIRECT_OHM),
            resistor_ohm=DIRECT_OHM,
            **values,
        )
        model = _Boa(params, t, shape, (net.lam, net.width))
        model.keep_state = any_e.closed
        models[p.id] = model
        traces[p.id] = BoaTrace(
            t,
            shape,
            current_ma(params, shape),
            {s: np.zeros((shots, n)) for s in "ab"},
            {s: np.zeros((shots, n)) for s in "ab"},
            np.zeros((shots, n)),
        )
        ref[p.id] = int(np.argmin(np.abs(net.lines - float(gen["resonant_nm"]))))
    steps = sorted(
        (emitters[(b, "a")].t[0] + a * dt + s * period, b, s, a)
        for s in range(shots)
        for b in sorted(boas)
        for a in range(0, n, block)
    )
    for _time, b, s, a in steps:
        part = slice(a, min(a + block, n))
        trace = traces[b]
        when = trace.t_ns[part] + s * period
        left = _light(ways.get((b, "a"), []), when, net.lam.size)
        right = _light(ways.get((b, "b"), []), when, net.lam.size)
        gain, noise = models[b].gain((left + right)[None], part)
        gain, noise = gain[0], noise[0]
        out = {"b": gain * left + noise, "a": gain * right + noise}
        for side, x in out.items():
            emitters[(b, side)].data[s][:, part] = x
            trace.out[side][s, part] = x.sum(axis=0)
        trace.into["a"][s, part] = left.sum(axis=0)
        trace.into["b"][s, part] = right.sum(axis=0)
        trace.gain_db[s, part] = 10 * np.log10(np.maximum(gain[ref[b]], 1e-12))
    return traces


GENERATORS = ("Keysight 33500B",)
"""Known function generators (only the name, the values are the ones of the panel)."""


# --------------------------------------------------------------------------- templates
TEMPLATES = {
    "linear_fbg": "Linear laser between two gratings",
    "ring_array": "Ring laser with FBG array",
    "ring_filter": "Ring laser with filter",
    "pulse": "One pulse through a fiber",
    "empty": "Empty bench",
}
REFERENCE = "linear"
"""Not in the list: the setup of ``model.py``, to compare both calculations with each other."""


def template(name: str, p: SimParams | None = None) -> Bench:
    """A ready setup to start from, with the values of ``p``.

    Raises:
        ValueError: If there is no such template.
    """
    p = p or SimParams()
    if name not in TEMPLATES and name != REFERENCE:
        raise ValueError(f"unknown template {name!r}")
    level_ma = (p.ch2_v - DIODE_V) / (p.resistor_ohm + DIODE_OHM) * 1e3
    given = {
        "shape": p.pulse_shape,
        "pulse_ns": p.pulse_ns,
        "rise_ns": p.rise_ns,
        "fall_ns": p.fall_ns,
        "current_ma": round(level_ma, 3),
        "resonant_nm": float(p.lambdas[p.resonant_index]),
        "harmonic": p.harmonic,
        "detune_ns": p.detune_ns,
        "rounds": p.round_trips,
    }
    b = Bench(generator=checked(GENERATOR, given))
    if name == "empty":
        return b
    glass: dict[str, Any] = {k: getattr(p, k) for k in GLASS_KEYS}
    same = [k for k, v in GLASSES.items() if v == tuple(glass.values())]
    glass["glass"] = same[0] if same else "own"
    waves = ", ".join(f"{x:g}" for x in p.wavelengths_nm)
    grating = {"reflectivity": p.grating_reflectivity * 100, "width_nm": p.grating_width_nm}
    line = {"length": p.line_km, "parts": p.segments, "splice_db": p.splice_db, **glass}

    def fiber(x: float, y: float, m: float, **kw: Any) -> Part:
        return b.add("fiber", x, y, length=m, **glass, **kw)

    def loss(x: float, y: float, db: float = p.connector_db, **kw: Any) -> Part:
        return b.add("loss", x, y, loss_db=db, **kw)

    def detectors(x: float, y: float) -> None:
        """50/50 coupler with photodiode and OSA behind port 4 of the splitter."""
        plug = loss(x, y)
        x += 60
        half = b.add("coupler", x + 180, y, ratio=p.pd_share * 100, loss_db=0.0, name="50/50")
        f = fiber(x, y, p.half_splitter_m)
        one = fiber(x + 290, y - 60, p.pd_fiber_m - p.half_splitter_m)
        two = fiber(x + 290, y + 60, p.osa_fiber_m - p.half_splitter_m)
        diode = b.add("photodiode", x + 470, y - 60, coax_m=p.coax_m)
        osa = b.add("osa", x + 470, y + 60, rbw_nm=p.osa_rbw_nm)
        b.chain(
            (splitter, "4"),
            (plug, "a", "b"),
            (f, "a", "b"),
            (half, "1", "3"),
            (one, "a", "b"),
            (diode, "a"),
        )
        b.chain((half, "4"), (two, "a", "b"), (osa, "a"))

    boa_values = {**_boa_values(p), **glass, "left_m": p.boa_left_m, "right_m": p.boa_right_m}
    if name == "pulse":
        b.generator.update(mode="fixed", rounds=1, frequency_hz=1000.0, harmonic=1, detune_ns=0.0)
        src = b.add("source", 0, 100)
        f1, spool = fiber(140, 100, 5.0), b.add("spool", 330, 100, **line)
        f2, diode = fiber(540, 100, 5.0), b.add("photodiode", 730, 100)
        b.chain((src, "b"), (f1, "a", "b"), (spool, "a", "b"), (f2, "a", "b"), (diode, "a"))
    elif name == "linear_fbg":
        # the laser light leaves through the second grating, which reflects only a part
        lam = float(p.lambdas[p.resonant_index])
        back = b.add("fbg", 0, 100, wavelength_nm=lam, reflectivity=99.0, width_nm=0.2)
        boa = b.add("boa", 130, 100, **boa_values)
        spool = b.add("spool", 450, 100, **line)
        front = b.add("fbg", 640, 100, wavelength_nm=lam, reflectivity=30.0, width_nm=0.1)
        iso = b.add("isolator", 770, 100)
        half = b.add("coupler", 880, 100, ratio=50.0, loss_db=0.3, name="50/50")
        diode = b.add("photodiode", 1030, 40, coax_m=p.coax_m)
        osa = b.add("osa", 1030, 160, rbw_nm=p.osa_rbw_nm)
        b.chain(
            (back, "b"),
            (boa, "a", "b"),
            (spool, "a", "b"),
            (front, "a", "b"),
            (iso, "a", "b"),
            (half, "1", "3"),
            (diode, "a"),
        )
        b.connect((half.id, "4"), (osa.id, "a"))
    elif name == REFERENCE:
        mirror = b.add(
            "mirror",
            0,
            100,
            reflectivity=p.mirror_reflectivity * 100,
            length=p.mirror_fiber_m,
            flipped=True,
            **glass,
        )
        c1, boa = loss(170, 100), b.add("boa", 230, 100, **boa_values)
        c2 = loss(540, 100)
        pc = b.add("pc", 600, 100, length=p.pc_m, loss_db=p.pc_loss_db, **glass)
        c3 = loss(780, 100)
        splitter = b.add(
            "coupler",
            850,
            100,
            ratio=p.splitter_ratio * 100,
            loss_db=p.splitter_loss_db,
            name=f"{p.splitter_ratio * 100:.0f}/{100 - p.splitter_ratio * 100:.0f}",
        )
        c5, spool = loss(970, 80), b.add("spool", 1030, 80, **line)
        c4 = loss(1210, 80, p.connector_db + p.array_loss_db)
        end = b.add(
            "array", 1280, 80, wavelengths_nm=waves, spacing_cm=p.spacing_m * 100, **grating
        )
        b.chain(
            (mirror, "a"),
            (c1, "a", "b"),
            (boa, "a", "b"),
            (c2, "a", "b"),
            (pc, "a", "b"),
            (c3, "a", "b"),
            (splitter, "1", "3"),
            (c5, "a", "b"),
            (spool, "a", "b"),
            (c4, "a", "b"),
            (end, "a"),
        )
        detectors(980, 290)
    else:
        boa = b.add("boa", 0, 100, **boa_values)
        iso = b.add("isolator", 320, 100)
        splitter = b.add("coupler", 430, 100, ratio=90.0, loss_db=0.3, name="90/10")
        plug, spool = loss(560, 80), b.add("spool", 620, 80, **line)
        f2 = fiber(420, -100, 2.0, flipped=True)
        if name == "ring_array":
            circ = b.add("circulator", 840, 80)
            end = b.add(
                "array", 970, 80, wavelengths_nm=waves, spacing_cm=p.spacing_m * 100, **grating
            )
            middle = [(circ, "1", "3")]
            b.connect((circ.id, "2"), (end.id, "a"))
        else:
            lam = float(p.lambdas[p.resonant_index])
            middle = [(b.add("filter", 840, 80, wavelength_nm=lam), "a", "b")]
        b.chain(
            (boa, "b"),
            (iso, "a", "b"),
            (splitter, "1", "3"),
            (plug, "a", "b"),
            (spool, "a", "b"),
            *middle,
            (f2, "a", "b"),
            (boa, "a"),
        )
        detectors(570, 290)
    return b


def _boa_values(p: SimParams) -> dict[str, Any]:
    """Values of the BOA part from the start values."""
    known = p.to_dict()
    return {x.key: known[x.key] for x in KINDS["boa"].params if x.key in known}
