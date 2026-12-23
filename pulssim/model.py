"""Physical model of the linear pulsed FBG laser (no Qt).

Setup, seen from the mirror (position z = 0)::

    mirror - fiber - C - fiber - BOA - fiber - C - PC - C - 90/10 - line - C - array

Ports of the 2×2 splitter: 1 = BOA side, 2 = 10 % input (blue), 3 = line, 4 = 10 % output (red)
with a 50/50 splitter and the photodiode. Outgoing light leaves at 3 and 4, returning light at
1 and 2, so the photodiode sees only the outgoing pulse.

The BOA is a gate that amplifies in both directions. Its noise (ASE) leaves to both sides; the
part going left returns from the mirror after ``tau_mirror`` and is amplified again. Every
grating of the array reflects only its own wavelength, so each wavelength has its own round
trip time (grating position + chromatic dispersion of the line).

The model works with **optical power envelopes** (no phase, no interference), one channel per
grating plus the remaining broadband ASE (calculated in several wavelength bins, given out as
one channel), which only saturates the BOA. The gain follows drive and saturation instantly, or
with the carrier lifetime if one is given. Rayleigh scattering, nonlinear effects and
reflections at the connectors are left out. Formulas: ``docs/calculations.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import constants
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.special import erf

__all__ = [
    "ENDS",
    "SHAPES",
    "PulseState",
    "PulseTrain",
    "ScanResult",
    "SimParams",
    "SimResult",
    "attenuation_change",
    "current_ma",
    "drive",
    "pulse_width",
    "read_driver_pulse",
    "scan",
    "shape_from_trace",
    "simulate",
]

Array = npt.NDArray[np.float64]

C0 = float(constants.c)
H_PLANCK = float(constants.h)

LAMBDA_REF_NM = 1550.0
"""Wavelength at which ``n_g`` and ``dispersion`` are valid."""
MAX_ROUNDS = 500
ENDS = ("array", "fbg", "mirror")
SHAPES = ("edges", "gauss", "triangle")
ASE_BINS = 10
"""Wavelength bins of the broadband light (gain centre ± gain bandwidth)."""
DIODE_V, DIODE_OHM = 0.82, 0.87
"""Forward voltage of the BOA1550S ≈ 0.82 V + 0.87 Ω · I (read from the data sheet curve)."""


def _lin(db: float) -> float:
    return float(10 ** (db / 10))


def _lin_array(db: Array) -> Array:
    return np.asarray(10 ** (np.asarray(db) / 10))


def attenuation_change(lam_nm: Array) -> Array:
    """Attenuation of standard single-mode fiber against 1550 nm [dB/km].

    Textbook values: Rayleigh scattering 0.8/λ⁴ and infrared absorption
    7.81·10¹¹·exp(−48.48/λ), λ in µm. The water peak is not included.
    """

    def curve(um: Array) -> Array:
        return np.asarray(0.8 / um**4 + 7.81e11 * np.exp(-48.48 / um))

    return np.asarray(
        curve(np.asarray(lam_nm, dtype=float) * 1e-3) - curve(np.asarray(LAMBDA_REF_NM * 1e-3))
    )


@dataclass(frozen=True)
class SimParams:
    """Setup and drive. Losses are positive dB values, lengths in metres unless noted."""

    # mirror side
    mirror_fiber_m: float = 1.0
    boa_left_m: float = 1.0
    mirror_reflectivity: float = 0.9
    # line side
    boa_right_m: float = 1.0
    pc_m: float = 2.0
    pc_loss_db: float = 0.2
    splitter_ratio: float = 0.9
    splitter_loss_db: float = 0.3
    """Loss of the 90/10 splitter beyond its ratio."""
    line_km: float = 25.0
    # photodiode at port 4 of the splitter
    pd_share: float = 0.5
    """Share of the 50/50 splitter that goes to the photodiode."""
    pd_fiber_m: float = 1.0
    osa_fiber_m: float = 1.0
    """Fiber from the splitter to the OSA (assumption; only shifts the drawing)."""
    osa_rbw_nm: float = 0.03
    """Resolution bandwidth of the OSA."""
    coax_m: float = 1.0
    coax_velocity: float = 0.66
    """Signal velocity in the coaxial cable / c₀ (typical for RG-58)."""
    segments: int = 1
    # fiber
    n_g: float = 1.468
    dispersion: float = 17.0
    """Chromatic dispersion at 1550 nm [ps/(nm km)]."""
    slope: float = 0.058
    """Dispersion slope [ps/(nm² km)]."""
    attenuation_db_km: float = 0.2
    connector_db: float = 0.3
    splice_db: float = 0.3
    # end of the line
    end: str = "array"
    """``array`` (gratings one after another), ``fbg`` (one grating) or ``mirror`` (reflects
    every wavelength; ``wavelengths_nm`` are then the ones that are followed)."""
    end_mirror_reflectivity: float = 0.9
    mirror_bins: int = 120
    """Wavelength bins of the light beside ``wavelengths_nm`` with a mirror at the end."""
    # first wavelength = nearest to the BOA
    wavelengths_nm: tuple[float, ...] = (1545.0, 1550.0, 1555.0)
    spacing_m: float = 0.1
    grating_reflectivity: float = 0.2
    grating_width_nm: float = 0.1
    array_loss_db: float = 0.0
    """Loss in front of the gratings (connection of the array) beyond the connector."""
    # BOA
    pulse_shape: str = "edges"
    """``edges`` (flat top with the edges below), ``gauss`` or ``triangle``."""
    pulse_ns: float = 50.0
    rise_ns: float = 5.0
    fall_ns: float = 5.0
    drive_shape: tuple[tuple[float, float], ...] = ()
    """Recorded drive pulse as (time [ns], level 0 … 1); replaces width and edges."""
    ch2_v: float = 12.0
    """Peak voltage in front of the series resistor (channel 2 of the scope)."""
    resistor_ohm: float = 20.0
    # gain data: Thorlabs BOA1550S (QTN042067-S01), typical values at 900 mA, CW
    gain_db: float = 27.0
    psat_dbm: float = 18.0
    """Output power at which the gain has dropped by 3 dB."""
    p10_dbm: float = 21.0
    """Output power at which the gain has dropped by 10 dB (read from the gain curve)."""
    # Unknown at the pulse current: free corrections of the estimate from the data sheet, for a fit
    # to a measurement of the own BOA.
    gain_offset_db: float = 0.0
    sat_offset_db: float = 0.0
    carrier_ns: float = 0.0
    """Carrier lifetime; 0 = the gain follows instantly."""
    noise_figure_db: float = 8.5
    gain_center_nm: float = 1557.0
    gain_width_nm: float = 105.0
    off_loss_db: float = 40.0
    # drive
    harmonic: int = 1
    resonant_nm: float = 1550.0
    """The drive frequency is resonant for the grating next to this wavelength ..."""
    detune_ns: float = 0.0
    """... plus this offset Δt per round trip (positive = higher frequency)."""
    round_trips: int = 40

    def __post_init__(self) -> None:
        """Check the values.

        Raises:
            ValueError: If the setup cannot be simulated.
        """
        for name in ("mirror_fiber_m", "boa_left_m", "boa_right_m", "pc_m", "spacing_m"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.mirror_arm_m < 0.1:
            raise ValueError("The mirror arm must be at least 0.1 m long")
        if self.line_km <= 0 or self.segments < 1:
            raise ValueError("The line needs a length and at least one part")
        if self.end not in ENDS:
            raise ValueError(f"The end of the line must be one of {', '.join(ENDS)}")
        if self.pulse_shape not in SHAPES:
            raise ValueError(f"The pulse shape must be one of {', '.join(SHAPES)}")
        if not self.wavelengths_nm:
            raise ValueError("At least one wavelength is needed")
        if len(set(self.wavelengths_nm)) != len(self.wavelengths_nm):
            raise ValueError("Every wavelength can be used only once")
        if self.end == "fbg" and len(self.wavelengths_nm) != 1:
            raise ValueError("A single grating has one wavelength")
        if self.mirror_bins < 1:
            raise ValueError("At least one wavelength bin is needed")
        if self.grating_width_nm <= 0:
            raise ValueError("The bandwidth must be positive")
        if min(self.rise_ns, self.fall_ns, self.pulse_ns) <= 0:
            raise ValueError("Pulse width, rise and fall time must be positive")
        if not (0 < self.splitter_ratio <= 1 and 0 <= self.pd_share <= 1):
            raise ValueError("The splitter ratios must be between 0 and 1")
        if self.osa_rbw_nm <= 0:
            raise ValueError("The OSA resolution must be positive")
        if (
            min(self.pd_fiber_m, self.osa_fiber_m, self.coax_m) < 0
            or not 0 < self.coax_velocity <= 1
        ):
            raise ValueError("Photodiode fiber and cable: length ≥ 0, velocity 0 to 1")
        mirrors = (self.mirror_reflectivity, self.end_mirror_reflectivity)
        if not all(0 <= x <= 1 for x in (*mirrors, self.grating_reflectivity)):
            raise ValueError("Reflectivities must be between 0 and 1")
        if self.harmonic < 1 or not 1 <= self.round_trips <= MAX_ROUNDS:
            raise ValueError(f"Harmonic ≥ 1 and 1 to {MAX_ROUNDS} round trips are needed")
        times = [x for x, _ in self.drive_shape]
        if times and (len(times) < 3 or sorted(set(times)) != times):
            raise ValueError("The recorded drive pulse needs at least 3 increasing times")
        if self.ch2_v <= DIODE_V or self.resistor_ohm < 0:
            raise ValueError(f"Driver voltage above {DIODE_V} V and resistor ≥ 0 Ω are needed")
        if min(self.carrier_ns, self.splitter_loss_db, self.array_loss_db) < 0:
            raise ValueError("Carrier lifetime and losses must not be negative")
        if self.gain_db <= 10.5:
            raise ValueError("The gain must be above 10.5 dB")
        if self.p10_dbm <= self.psat_dbm:
            raise ValueError("The 10-dB saturation power must be above the 3-dB one")

    # ------------------------------------------------------------------ geometry
    @property
    def mirror_arm_m(self) -> float:
        """Fiber between mirror and BOA."""
        return self.mirror_fiber_m + self.boa_left_m

    @property
    def z_boa(self) -> float:
        """Position of the BOA."""
        return self.mirror_arm_m

    @property
    def z_splitter(self) -> float:
        """Position of the splitter = start of the line."""
        return self.z_boa + self.boa_right_m + self.pc_m

    @property
    def z_array(self) -> float:
        """Position of the first grating (end of the line)."""
        return self.z_splitter + self.line_km * 1e3

    @property
    def z_gratings(self) -> Array:
        """Positions of all gratings."""
        spacing = 0.0 if self.end == "mirror" else self.spacing_m
        return np.asarray(self.z_array + spacing * np.arange(len(self.wavelengths_nm)))

    @property
    def end_reflectivity(self) -> float:
        """Reflectivity of the gratings or of the mirror at the end."""
        return self.end_mirror_reflectivity if self.end == "mirror" else self.grating_reflectivity

    @property
    def light_bins(self) -> tuple[Array, float]:
        """Centres and width [nm] of the bins for the light beside ``wavelengths_nm``.

        A mirror sends this light back as well; the bins are then finer because every one has its
        own round trip time.
        """
        n = self.mirror_bins if self.end == "mirror" else ASE_BINS
        edges = self.gain_center_nm + self.gain_width_nm * np.linspace(-1, 1, n + 1)
        return np.asarray((edges[:-1] + edges[1:]) / 2), float(edges[1] - edges[0])

    @property
    def lambdas(self) -> Array:
        """Grating wavelengths as array [nm]."""
        return np.asarray(self.wavelengths_nm, dtype=float)

    @property
    def ns_per_m(self) -> float:
        """Group delay of the fiber at 1550 nm."""
        return self.n_g / C0 * 1e9

    @property
    def tau_mirror_ns(self) -> float:
        """BOA → mirror → BOA."""
        return 2 * self.mirror_arm_m * self.ns_per_m

    def dispersion_ns_per_km(self, lam_nm: Array) -> Array:
        """Extra group delay against 1550 nm: D·Δλ + S·Δλ²/2."""
        d = np.asarray(lam_nm, dtype=float) - LAMBDA_REF_NM
        return np.asarray((self.dispersion * d + self.slope * d**2 / 2) * 1e-3)

    def delay_ns(self, z: Array, lam_nm: Array) -> Array:
        """One-way group delay from the BOA to position ``z`` ≥ ``z_boa``."""
        z = np.asarray(z, dtype=float)
        line = np.clip(z - self.z_splitter, 0, self.line_km * 1e3) * 1e-3
        return np.asarray(
            (z - self.z_boa) * self.ns_per_m + line * self.dispersion_ns_per_km(lam_nm)
        )

    @property
    def return_ns(self) -> Array:
        """BOA → grating → BOA for every wavelength."""
        return 2 * self.delay_ns(self.z_gratings, self.lambdas)

    @property
    def round_trip_ns(self) -> Array:
        """Complete round trip (line side + mirror arm) for every wavelength."""
        return self.return_ns + self.tau_mirror_ns

    @property
    def resonant_index(self) -> int:
        """Index of the grating the drive frequency is derived from."""
        return int(np.argmin(np.abs(self.lambdas - self.resonant_nm)))

    def frequency_hz(self, detune_ns: float | None = None) -> float:
        """Drive frequency: N / (round trip of the resonant grating − Δt)."""
        d = self.detune_ns if detune_ns is None else detune_ns
        return float(self.harmonic / ((self.round_trip_ns[self.resonant_index] - d) * 1e-9))

    @property
    def resonances_hz(self) -> Array:
        """Resonance frequency of every grating at the chosen harmonic."""
        return np.asarray(self.harmonic / (self.round_trip_ns * 1e-9))

    # ------------------------------------------------------------------ losses
    @property
    def splitter_db(self) -> float:
        """Loss from port 1 to port 3 of the splitter."""
        return self.splitter_loss_db - 10 * math.log10(self.splitter_ratio)

    def loss_db(self, z: Array) -> Array:
        """One-way loss from the BOA output to a position on the line side."""
        z = np.asarray(z, dtype=float)
        c1, c2 = self.z_boa + self.boa_right_m, self.z_splitter
        x = np.clip(z - self.z_splitter, 0, self.line_km * 1e3)
        part = self.line_km * 1e3 / self.segments
        splices = np.clip(np.floor(x / part), 0, self.segments - 1)
        return np.asarray(
            self.connector_db * (z >= c1)
            + (self.pc_loss_db + self.connector_db + self.splitter_db) * (z >= c2)
            + self.connector_db * (z > c2)  # splitter to the long fiber
            + self.attenuation_db_km * x * 1e-3
            + self.splice_db * splices
            + (self.connector_db + self.array_loss_db) * (z >= self.z_array)
        )

    def fiber_loss_db(self, km: float, lam_nm: Array, returning: bool = False) -> Array:
        """Loss from the BOA output to a place in the long fiber, without the reflection.

        Args:
            km: Distance from the start of the long fiber.
            lam_nm: Wavelengths (attenuation changes with :func:`attenuation_change`).
            returning: Way to the gratings and back to this place.
        """
        z = np.array([self.z_splitter + km * 1e3, self.z_array])
        here, end = self.loss_db(np.minimum(z, [self.z_array - 1e-3, np.inf]))
        way, loss = (2 * self.line_km - km, 2 * end - here) if returning else (km, here)
        return np.asarray(loss + attenuation_change(lam_nm) * way)

    @property
    def line_transmission(self) -> float:
        """BOA → grating → BOA as power factor."""
        one_way = float(self.loss_db(np.asarray(self.z_array)))
        return _lin(-2 * one_way) * self.end_reflectivity

    @property
    def port1_transmission(self) -> float:
        """BOA output → port 1 of the splitter as power factor."""
        return _lin(self.splitter_db - float(self.loss_db(np.asarray(self.z_splitter))))

    @property
    def half_splitter_m(self) -> float:
        """Place of the 50/50 splitter behind port 4: half way (assumption for the drawing)."""
        return min(self.pd_fiber_m, self.osa_fiber_m) / 2

    @property
    def port4_transmission(self) -> float:
        """BOA output → port 4 (10 % output) and its connector as power factor."""
        extra = _lin(-self.splitter_loss_db - self.connector_db)
        return self.port1_transmission * extra * (1 - self.splitter_ratio)

    @property
    def splitter_ns(self) -> float:
        """BOA → splitter."""
        return (self.z_splitter - self.z_boa) * self.ns_per_m

    @property
    def photodiode_delay_ns(self) -> float:
        """BOA output → scope: fiber to the splitter and photodiode plus coaxial cable."""
        coax = self.coax_m / (C0 * self.coax_velocity) * 1e9
        return self.splitter_ns + self.pd_fiber_m * self.ns_per_m + coax

    @property
    def mirror_transmission(self) -> float:
        """BOA → mirror → BOA as power factor (one connector, passed twice)."""
        return _lin(-2 * self.connector_db) * self.mirror_reflectivity

    # ------------------------------------------------------------------ storing
    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dictionary."""
        out: dict[str, Any] = {f.name: getattr(self, f.name) for f in fields(self)}
        out["wavelengths_nm"] = list(self.wavelengths_nm)
        out["drive_shape"] = [list(x) for x in self.drive_shape]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimParams:
        """Read a dictionary; unknown keys are ignored.

        Raises:
            ValueError: If a value is not valid.
        """
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in data.items() if k in known}
        try:
            if "wavelengths_nm" in kw:
                kw["wavelengths_nm"] = tuple(float(x) for x in kw["wavelengths_nm"])
            if "drive_shape" in kw:
                kw["drive_shape"] = tuple((float(a), float(b)) for a, b in kw["drive_shape"])
            return cls(**kw)
        except TypeError as exc:
            raise ValueError(f"invalid simulation parameters: {exc}") from exc


# --------------------------------------------------------------------------- BOA
def drive(p: SimParams, t: Array) -> Array:
    """Driver voltage relative to its peak, 0 … 1.

    Either a recorded pulse (``drive_shape``), a Gaussian or triangle, or smooth edges with the given 10-90 % times whose
    50 % points are at t = 0 and t = ``pulse_ns``.
    """
    if p.drive_shape:
        x, y = np.asarray(p.drive_shape, dtype=float).T
        return np.asarray(np.interp(t, x, y, left=0.0, right=0.0))
    middle, width = p.pulse_ns / 2, p.pulse_ns
    if p.pulse_shape == "gauss":
        return np.asarray(np.exp(-4 * math.log(2) * ((t - middle) / width) ** 2))
    if p.pulse_shape == "triangle":  # width = full width at half maximum
        return np.asarray(np.clip(1 - np.abs(t - middle) / width, 0, 1))
    k = 1.8124  # erf edge: 10-90 % time = 1.8124 · scale
    up = erf(t / (p.rise_ns / k))
    down = erf((t - p.pulse_ns) / (p.fall_ns / k))
    return np.asarray(np.clip((up - down) / 2, 0, 1))


def current_ma(p: SimParams, level: Array) -> Array:
    """BOA current for a driver voltage level 0 … 1: (U − U_F) / (R + R_D), never negative."""
    volts = p.ch2_v * np.asarray(level) - DIODE_V
    return np.asarray(np.maximum(volts, 0) / (p.resistor_ohm + DIODE_OHM) * 1e3)


GAIN_DROP_DB = (
    (100.0, 16.4),
    (150.0, 11.5),
    (200.0, 8.0),
    (300.0, 4.1),
    (400.0, 2.0),
    (500.0, 0.8),
    (600.0, 0.2),
    (700.0, 0.0),
)
"""Current [mA] → gain below the full gain [dB], estimated from the ASE power over the current
in the BOA1550S data sheet (ASE ∝ G − 1; the thermal decrease above 700 mA is left out)."""
DATA_SHEET_MA = 900.0
"""Operating current of the data sheet values."""
TRANSPARENCY_MA = 50.0
"""Current without gain and loss (assumption: the ASE starts here)."""


def gain_of_current(p: SimParams, current_ma: Array) -> Array:
    """Small-signal gain [dB] at a drive current; −``off_loss_db`` without current."""
    x = [0.0, TRANSPARENCY_MA, *(c for c, _ in GAIN_DROP_DB)]
    top = p.gain_db + p.gain_offset_db
    y = [-p.off_loss_db, 0.0, *(max(top - d, 0.0) for _, d in GAIN_DROP_DB)]
    return np.asarray(np.interp(current_ma, x, y))


def saturation_scale(current: Array) -> Array:
    """Power the BOA can give, relative to the data sheet current of 900 mA.

    Estimate: the power taken from the BOA is limited by the injected carriers, so it grows with
    the current above transparency. The lower limit only matters for the switched-off BOA.
    """
    rel = (np.asarray(current) - TRANSPARENCY_MA) / (DATA_SHEET_MA - TRANSPARENCY_MA)
    return np.asarray(np.maximum(rel, 0.05))


def shape_from_trace(
    t_ns: Array, volts: Array, points: int = 60
) -> tuple[tuple[float, float], ...]:
    """Drive shape from a recorded driver pulse (scope trace).

    Baseline (median) subtracted, 1-ns mean, peak = 1, undershoot cut at 0, first 50 % point at
    t = 0.

    Raises:
        ValueError: If there is no pulse in the trace.
    """
    ok = np.isfinite(t_ns) & np.isfinite(volts)
    t, v = np.asarray(t_ns)[ok], np.asarray(volts)[ok]
    if t.size < 20:
        raise ValueError("The trace is too short")
    v = uniform_filter1d(v - np.median(v), max(1, round(1.0 / float(np.median(np.diff(t))))))
    noise = 1.4826 * float(np.median(np.abs(v)))
    top = float(v.max())
    if top <= 10 * noise or top <= 0:
        raise ValueError("No driver pulse found in the trace")
    v = np.clip(v / top, 0, 1)
    peak = int(np.argmax(v))
    low = v < 0.02
    a = int(np.flatnonzero(low[:peak])[-1]) if low[:peak].any() else 0
    b = peak + int(np.argmax(low[peak:])) if low[peak:].any() else v.size - 1
    start = float(t[a + int(np.argmax(v[a : peak + 1] >= 0.5))])
    x = np.linspace(t[a], t[b], points)
    y = np.interp(x, t, v)
    y[[0, -1]] = 0.0
    return tuple(
        (round(float(p - start), 3), round(float(q), 4)) for p, q in zip(x, y, strict=True)
    )


def read_driver_pulse(path: Path) -> tuple[tuple[float, float], ...]:
    """Drive shape from CH2 (median of all sweeps) of a measurement file.

    Reads the array ``scope`` [sweep, sample, (time, CH1 … CH4)] of an ``.npz`` file, as written by
    the Fiber Resonance Suite.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it has no usable scope trace.
    """
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError("an .npz measurement file is needed")  # noqa: TRY004
    with data:
        if "scope" not in data.files:
            raise ValueError("the file has no scope trace")
        scope = data["scope"]
    if scope.ndim != 3 or scope.shape[-1] < 3 or not np.isfinite(scope[..., 2]).any():
        raise ValueError("the file has no scope trace with CH2")
    used = scope[np.isfinite(scope[..., 2]).any(axis=1)]
    return shape_from_trace(used[0, :, 0] * 1e9, np.median(used[..., 2], axis=0))


def _saturation(p: SimParams) -> tuple[float, float]:
    """Coefficients a, b of h₀ − h = a·P + b·P² through the 3-dB and the 10-dB point (900 mA)."""

    def point(drop_db: float, out_dbm: float) -> tuple[float, float]:
        return drop_db * math.log(10) / 10, _lin(out_dbm) * 1e-3 * (1 - _lin(drop_db - p.gain_db))

    (d1, p1), (d2, p2) = point(3.0, p.psat_dbm), point(10.0, p.p10_dbm)
    b = (d2 / p2 - d1 / p1) / (p2 - p1)
    a = d1 / p1 - b * p1
    if b < 0:  # softer than the plain saturation law
        return d1 / p1, 0.0
    if a < 0:  # harder than quadratic
        return 0.0, d1 / p1**2
    return a, b


def _gain_shape(p: SimParams, lam_nm: Array) -> Array:
    """Gain in dB relative to the gain centre (parabola, never below 0)."""
    x = 2 * (np.asarray(lam_nm) - p.gain_center_nm) / p.gain_width_nm
    return np.asarray(np.maximum(1 - 3 * x**2 / p.gain_db, 0.0))


def _ase_per_nm(p: SimParams) -> float:
    """Noise power density for G − 1 = 1 [W/nm], one polarisation, n_sp ≈ F/2."""
    nu = C0 / (LAMBDA_REF_NM * 1e-9)
    return _lin(p.noise_figure_db) / 2 * H_PLANCK * nu * nu / LAMBDA_REF_NM


class _Boa:
    """Saturated gain shared by both directions and all channels."""

    def __init__(
        self,
        p: SimParams,
        t: Array,
        level: Array | None = None,
        channels: tuple[Array, Array] | None = None,
    ) -> None:
        """Prepare the gain over the drive pulse.

        Args:
            p: Values of the BOA and its drive.
            t: Times of the samples [ns].
            level: Driver voltage 0 … 1 instead of the pulse of ``p``.
            channels: Wavelengths and widths [nm] instead of gratings and bins of ``p``.
        """
        self.dt = float(t[1] - t[0]) if t.size > 1 else 1.0
        self.carrier_ns = p.carrier_ns
        self.keep_state = False
        """The samples follow the ones of the last pulse without a gap (carrier lifetime)."""
        current = current_ma(p, drive(p, t) if level is None else level)
        self.h0 = math.log(10) / 10 * gain_of_current(p, current)
        self.scale = saturation_scale(current) * _lin(p.sat_offset_db)
        # channels: gratings, then the bins of the broadband ASE
        if channels is None:
            bins, bin_nm = p.light_bins
            lam = np.append(p.lambdas, bins)
            widths = (np.full(p.lambdas.size, p.grating_width_nm), np.full(bins.size, bin_nm))
            width = np.concatenate(widths)
        else:
            lam, width = channels
        self.shape = _gain_shape(p, lam)[:, None]
        self.sat = _saturation(p)
        self.ase = (_ase_per_nm(p) * width)[:, None]
        self._last: Array | None = None

    def _drop(self, h: Array, power_in: Array, part: slice) -> tuple[Array, Array]:
        """Gain lost by saturation, a·P + b·P², and its derivative for the state ``h``."""
        gain = np.exp(h * self.shape)
        slope = (gain * (power_in + 2 * self.ase) * self.shape).sum(axis=1, keepdims=True)
        used = ((gain - 1) * power_in + 2 * self.ase * np.maximum(gain - 1, 0)).sum(
            axis=1, keepdims=True
        )
        p_rel = used / self.scale[part]
        a, b = self.sat
        return (a + b * p_rel) * p_rel, (a + 2 * b * np.abs(p_rel)) * slope / self.scale[part]

    def _static(self, power_in: Array, part: slice) -> Array:
        """Solve h₀ − h = a·P + b·P² (P = extracted power): Newton steps inside a bracket."""
        h0 = np.broadcast_to(self.h0[part], (power_in.shape[0], 1, power_in.shape[2]))
        lo, hi = np.minimum(h0, 0.0), np.maximum(h0, 0.0)
        h = h0
        for _ in range(40):
            drop, slope = self._drop(h, power_in, part)
            off = h0 - h - drop
            lo, hi = np.where(off > 0, h, lo), np.where(off > 0, hi, h)
            new = h + off / (1 + np.maximum(slope, 0.0))
            new = np.where((new < lo) | (new > hi), (lo + hi) / 2, new)
            change = float(np.abs(new - h).max())
            h = new
            if change < 1e-8:
                break
        return np.asarray(h)

    def _dynamic(self, power_in: Array, part: slice) -> Array:
        """Integrate τ·dh/dt = h₀ − h − a·P − b·P² (implicit Euler, Newton steps)."""
        n = power_in.shape[0]
        out = np.empty((n, 1, power_in.shape[2]))
        if self._last is None or (part.start == 0 and not self.keep_state):
            self._last = np.full((n, 1, 1), self.h0[0])
        h = self._last
        q = self.dt / self.carrier_ns
        for j in range(power_in.shape[2]):
            i = part.start + j
            now = slice(i, i + 1)
            x = power_in[..., j : j + 1]
            free = (h + q * self.h0[i]) / (1 + q)  # value without saturation
            h = np.minimum(h, free)
            for _ in range(8):
                drop, slope = self._drop(h, x, now)
                step = (h - free + q / (1 + q) * drop) / (1 + q / (1 + q) * slope)
                h = np.minimum(h - step, np.maximum(free, 0.0))
                if float(np.abs(step).max()) < 1e-6:
                    break
            out[..., j : j + 1] = h
        self._last = h
        return out

    def gain(self, power_in: Array, part: slice) -> tuple[Array, Array]:
        """Gain and ASE power (one direction) of every channel for one time block.

        Args:
            power_in: Input of both directions together [frequency, channel, time] in W.
            part: Time block; with a carrier lifetime the blocks have to follow each other.
        """
        h = self._dynamic(power_in, part) if self.carrier_ns > 0 else self._static(power_in, part)
        g1 = np.expm1(h * self.shape)
        return g1 + 1, self.ase * np.maximum(g1, 0)


def _delayed(x: Array, shift: Array) -> Array:
    """``x(t − shift)`` along the last axis, linear interpolation, 0 outside.

    ``shift`` (in samples) has the shape of ``x`` without the last axis.
    """
    n = x.shape[-1]
    pos = np.arange(n) - shift[..., None]
    i = np.floor(pos).astype(int)
    w = pos - i
    ok0, ok1 = (i >= 0) & (i < n), (i >= -1) & (i < n - 1)
    a = np.take_along_axis(x, np.clip(i, 0, n - 1), axis=-1) * ok0
    b = np.take_along_axis(x, np.clip(i + 1, 0, n - 1), axis=-1) * ok1
    return np.asarray(a * (1 - w) + b * w)


# --------------------------------------------------------------------------- round trips
class _Cavity:
    """Repeats pulse after pulse for one or several drive frequencies."""

    def __init__(self, p: SimParams, detune_ns: Array, dt: float) -> None:
        margin = 2 * max(p.rise_ns, p.fall_ns) + 5
        self.p = p
        first, last = -margin, p.pulse_ns + margin
        if p.drive_shape:
            first, last = p.drive_shape[0][0] - 5, p.drive_shape[-1][0] + 5
        elif p.pulse_shape != "edges":
            first, last = -p.pulse_ns - 5, 2 * p.pulse_ns + 5
        self.t = np.arange(first, last, dt)
        self.boa = _Boa(p, self.t)
        self.n_mirror = max(1, round(p.tau_mirror_ns / dt))
        period = p.round_trip_ns[p.resonant_index] - detune_ns
        if (period / p.harmonic).min() < self.t[-1] - self.t[0]:
            raise ValueError("The repetition rate is too high: the pulses overlap")
        # arrival of the returning pulse relative to the next gate, [frequency, channel];
        # −n_mirror·dt = perfectly resonant
        trips, spread = p.round_trip_ns, abs(p.dispersion) * 2 * p.line_km * 1e-3 / dt
        self.blur = [p.grating_width_nm * spread / 2.3548]
        bins, bin_nm = p.light_bins
        self.n_bins = bins.size
        if p.end == "mirror":  # the other light comes back, too
            z = np.asarray(p.z_array)
            trips = np.append(trips, 2 * p.delay_ns(z, bins) + p.tau_mirror_ns)
            self.blur.append(bin_nm * spread / math.sqrt(12))
        drift = trips[None, :] - period[:, None]
        self.shift = drift / dt - self.n_mirror

    def step(self, out: Array | None, n_freq: int) -> tuple[Array, Array, Array, Array]:
        """One gate; ``out`` = previous output to the line.

        Returns:
            Returning light at the BOA, output to the mirror, output to the line
            ([frequency, channel, time]; the last channels are the bins of the other light), and
            the gain of all channels.
        """
        p, nt = self.p, self.t.size
        nk = len(p.wavelengths_nm)
        back = np.zeros((n_freq, nk + self.n_bins, nt))
        if out is not None:
            n = self.shift.shape[1]
            back[:, :n] = _delayed(out[:, :n], self.shift) * p.line_transmission
            for part, blur in zip((slice(0, nk), slice(nk, None)), self.blur, strict=False):
                if blur > 0.05:
                    back[:, part] = gaussian_filter1d(back[:, part], blur, axis=-1, mode="constant")
        left, right, gain = np.zeros_like(back), np.zeros_like(back), np.zeros_like(back)
        nm = self.n_mirror
        for a in range(0, nt, nm):  # the mirror echo of a block is known from the block before
            part = slice(a, min(a + nm, nt))
            echo = np.zeros_like(back[..., part])
            if a >= nm:
                echo = left[..., a - nm : part.stop - nm] * p.mirror_transmission
            g, ase = self.boa.gain(back[..., part] + echo, part)
            left[..., part] = g * back[..., part] + ase
            right[..., part] = g * echo + ase
            gain[..., part] = g
        return back, left, right, gain


@dataclass(frozen=True)
class PulseState:
    """Where the pulse centre of one wavelength is at one moment.

    Attributes:
        wavelength_nm: Wavelength of the grating.
        z: Position of the pulse centre [m] (mirror = 0).
        direction: ``+1`` towards the array, ``−1`` reflected, ``0`` not on the way (still
            in the BOA, or already back).
        to_grating_m: Distance to its own grating [m].
    """

    wavelength_nm: float
    z: float
    direction: int
    to_grating_m: float


@dataclass(frozen=True)
class PulseTrain:
    """Pulses of all wavelengths at one place.

    Attributes:
        t_ns: Time; 0 = light of 1550 nm that left the BOA at the start of the gate.
        power: Power [wavelength, time] in W.
        centre_ns: Centre of gravity of every pulse.
        start_ns: Pulse width (FWHM) at the start of the fiber.
        width_ns: Pulse width (FWHM) at this place.
        longer_ns: Growth of the full width at 10 % of the height. Dispersion first rounds the
            edges: the FWHM of a flat pulse hardly changes, while its feet move apart.
        spread_ns: Delay between the edges of the bandwidth of one wavelength (D·way·bandwidth).
    """

    t_ns: Array
    power: Array
    centre_ns: Array
    start_ns: Array
    width_ns: Array
    longer_ns: Array
    spread_ns: Array

    @property
    def distance_ns(self) -> Array:
        """Distances of the pulse centres: row minus column, positive = arrives later."""
        return np.asarray(self.centre_ns[:, None] - self.centre_ns[None, :])


def pulse_width(t: Array, x: Array, level: float = 0.5) -> float:
    """Full width at ``level`` times the maximum with interpolated edges."""
    half = float(x.max()) * level
    if half <= 0:
        return 0.0
    i = np.flatnonzero(x >= half)
    a, b = int(i[0]), int(i[-1])
    left = t[a] if a == 0 else np.interp(half, [x[a - 1], x[a]], [t[a - 1], t[a]])
    right = t[b] if b == x.size - 1 else np.interp(-half, [-x[b], -x[b + 1]], [t[b], t[b + 1]])
    return float(right - left)


@dataclass(frozen=True)
class SimResult:
    """Pulses at the BOA for every round trip, and the light anywhere in the setup.

    Arrays are [round trip, channel, time] in W; the last channel is the other light (broadband
    ASE; with a mirror at the end everything beside the followed wavelengths). ``bins`` is
    this light towards the line in the wavelength bins of :attr:`SimParams.light_bins`.
    """

    params: SimParams
    t_ns: Array
    gate: Array
    back: Array
    left: Array
    right: Array
    gain_db: Array
    bins: npt.NDArray[np.float32]

    @property
    def dt(self) -> float:
        """Time step [ns]."""
        return float(self.t_ns[1] - self.t_ns[0])

    @property
    def period_ns(self) -> float:
        """Time between two gates."""
        return 1e9 / self.params.frequency_hz()

    @property
    def energy_j(self) -> Array:
        """Pulse energy towards the line [round trip, channel]."""
        return np.asarray(self.right.sum(axis=-1) * self.dt * 1e-9)

    @property
    def echo(self) -> Array:
        """Light coming back from the mirror at the BOA."""
        n = max(1, round(self.params.tau_mirror_ns / self.dt))
        out = np.zeros_like(self.left)
        if n < out.shape[-1]:
            out[..., n:] = self.left[..., :-n] * self.params.mirror_transmission
        return out

    @property
    def photodiode(self) -> Array:
        """Light on the photodiode: port 4 (10 % of the outgoing pulse) after the 50/50 splitter.

        Appears on the scope :attr:`SimParams.photodiode_delay_ns` after the BOA output. Light
        returning from the line cannot reach port 4 of the 2×2 splitter.
        """
        return np.asarray(self.right * self.params.port4_transmission * self.params.pd_share)

    def side_arm(self, rnd: int, t_ns: float, x: Array) -> tuple[Array, Array, Array]:
        """Power in the side arm at one moment.

        Args:
            rnd: Round trip whose gate opens at ``t_ns`` = 0.
            t_ns: Time after this gate.
            x: Distances from the 90/10 splitter [m].

        Returns:
            Light in front of the 50/50 splitter, behind it towards the photodiode and behind it
            towards the OSA, each [channel, position] in W (0 outside of the piece of fiber).
        """
        p = self.params
        x = np.asarray(x, dtype=float)
        when = t_ns + rnd * p.harmonic * self.period_ns - p.splitter_ns - x * p.ns_per_m
        rows = [self._emitted(self.right, when, k) for k in range(self.right.shape[1])]
        light = np.stack(rows) * p.port4_transmission
        behind = x > p.half_splitter_m
        to_pd = light * p.pd_share * (behind & (x <= p.pd_fiber_m))
        return light * ~behind, to_pd, light * (1 - p.pd_share) * (behind & (x <= p.osa_fiber_m))

    def gate_level(self, t_ns: float) -> float:
        """Drive of the BOA (0 … 1) at any time; the pulses repeat."""
        start = float(self.t_ns[0])
        local = (t_ns - start) % self.period_ns + start
        return float(np.interp(local, self.t_ns, self.gate, left=0.0, right=0.0))

    def osa_spectrum(self, rnd: int, lam_nm: Array) -> Array:
        """Mean power per resolution bandwidth at the OSA [W], pulses repeated as in ``rnd``.

        Noise of the whole gain band, plus the light of every grating as a Gaussian line with
        grating bandwidth and resolution added in squares. The noise floor of the OSA is not
        included.
        """
        p = self.params
        share = p.port4_transmission * (1 - p.pd_share)
        return self._spectrum(rnd, np.asarray(lam_nm, dtype=float)) * share

    def _noise(self, rnd: int, lam_nm: Array) -> Array:
        """Noise leaving the BOA towards the line [wavelength, time] in W/nm (both passes)."""
        p = self.params
        k = p.resonant_index
        h = self.gain_db[rnd] * math.log(10) / 10 / _gain_shape(p, p.lambdas)[k]
        mirror = max(1, round(p.tau_mirror_ns / self.dt))
        g = np.exp(h * _gain_shape(p, lam_nm)[:, None])
        ase = _ase_per_nm(p) * np.maximum(g - 1, 0)
        echo = np.zeros_like(ase)
        echo[:, mirror:] = ase[:, :-mirror] * p.mirror_transmission
        return np.asarray(g * echo + ase)

    def _lines(self, lam: Array, energy: Array) -> Array:
        """Lines of the gratings [J per resolution bandwidth] for the given pulse energies."""
        p = self.params
        width = math.hypot(p.grating_width_nm, p.osa_rbw_nm)
        out = np.zeros_like(lam)
        for centre, e in zip(p.lambdas, energy, strict=True):
            y = np.exp(-4 * math.log(2) * ((lam - centre) / width) ** 2)
            out += e * p.osa_rbw_nm / (width * 1.0645) * y
        return out

    def _spectrum(self, rnd: int, lam: Array) -> Array:
        """Mean power per resolution bandwidth at the BOA output [W]."""
        p = self.params

        def noise(x: Array) -> Array:
            if p.end == "mirror":
                energy = self.bins[rnd].sum(axis=1) * self.dt * 1e-9
                centres, width = p.light_bins
                return np.asarray(np.interp(x, centres, energy / width))
            return np.asarray(self._noise(rnd, x).sum(axis=1) * self.dt * 1e-9)

        if p.end == "mirror":  # continuous spectrum, no finer than the bins
            return np.asarray(noise(lam) * p.osa_rbw_nm * p.frequency_hz())
        coarse = np.arange(lam.min(), lam.max() + 1.0, 1.0)
        line = np.maximum(self.energy_j[rnd, :-1] - noise(p.lambdas) * p.grating_width_nm, 0)
        out = np.interp(lam, coarse, noise(coarse)) * p.osa_rbw_nm + self._lines(lam, line)
        return np.asarray(out * p.frequency_hz())

    # ------------------------------------------------------------------ along the long fiber
    def fiber_spectrum(self, rnd: int, lam_nm: Array, km: float, returning: bool = False) -> Array:
        """Spectrum of all light at one place of the long fiber [W per resolution bandwidth].

        Args:
            rnd: Round trip shown.
            lam_nm: Wavelengths.
            km: Distance from the start of the long fiber (port 3 of the splitter).
            returning: Light reflected by the gratings instead of the light running to them.
        """
        p = self.params
        lam = np.asarray(lam_nm, dtype=float)
        loss = _lin_array(-p.fiber_loss_db(km, lam, returning))
        if not returning:
            return np.asarray(self._spectrum(rnd, lam) * loss)
        if p.end == "mirror":
            return np.asarray(self._spectrum(rnd, lam) * loss * p.end_reflectivity)
        energy = self.energy_j[rnd, :-1] * p.end_reflectivity
        return np.asarray(self._lines(lam, energy) * p.frequency_hz() * loss)

    def fiber_power(self, rnd: int, km: float, returning: bool = False) -> Array:
        """Mean power of every grating channel at one place of the long fiber [W]."""
        p = self.params
        loss = _lin_array(-p.fiber_loss_db(km, p.lambdas, returning))
        r = p.end_reflectivity if returning else 1.0
        return np.asarray(self.energy_j[rnd, :-1] * loss * r * p.frequency_hz())

    def fiber_pulse(self, rnd: int, km: float, returning: bool = False) -> tuple[Array, Array]:
        """Power over time of all light at one place of the long fiber.

        The noise is calculated in steps of 2 nm, each with its own group delay, so it spreads
        with the distance.

        Returns:
            Time [ns] (0 = light of 1550 nm that left the BOA at the start of the gate) and
            power [W].
        """
        p = self.params
        way = (2 * p.line_km - km) if returning else km
        half = p.gain_width_nm
        bins = np.arange(p.gain_center_nm - half, p.gain_center_nm + half, 2.0) + 1.0
        parts = [(self.right[rnd, k], lam) for k, lam in enumerate(p.lambdas)]
        extra = np.zeros(len(parts))
        if p.end == "mirror":
            centres, _width = p.light_bins
            rows = self.bins[rnd].astype(float)
            parts += [(row, lam) for row, lam in zip(rows, centres, strict=True)]
            extra = np.zeros(len(parts))
        elif returning:
            extra = 2 * (p.z_gratings - p.z_array) * p.ns_per_m
        else:
            noise = self._noise(rnd, bins) * 2.0
            scale = self.energy_j[rnd, -1] / max(float(noise.sum()) * self.dt * 1e-9, 1e-300)
            parts += [(row * scale, lam) for row, lam in zip(noise, bins, strict=True)]
            extra = np.zeros(len(parts))
        lams = np.array([lam for _x, lam in parts])
        shift = p.dispersion_ns_per_km(lams) * way + extra
        loss = _lin_array(-p.fiber_loss_db(km, lams, returning))
        if returning:
            loss = loss * p.end_reflectivity
        t = np.arange(self.t_ns[0] + shift.min(), self.t_ns[-1] + shift.max(), 2 * self.dt)
        out = np.zeros_like(t)
        for (x, _lam), d, a in zip(parts, shift, loss, strict=True):
            out += np.interp(t - d, self.t_ns, x, left=0.0, right=0.0) * a
        return t, out

    @property
    def port2(self) -> Array:
        """Returning light at port 2 (10 % input), as seen when the rest is back at the BOA."""
        p = self.params
        return np.asarray(
            self.back / p.port1_transmission * (1 - p.splitter_ratio) / p.splitter_ratio
        )

    def centre_ns(self, rnd: int) -> float:
        """Centre of gravity of the output pulse of the resonant wavelength.

        Used as the common start time of all wavelengths, so their positions differ only by
        dispersion and grating position and not by their pulse shapes.
        """
        x = self.right[rnd, self.params.resonant_index]
        return float((x * self.t_ns).sum() / max(float(x.sum()), 1e-300))

    # ------------------------------------------------------------------ light in the fiber
    def _emitted(self, x: Array, u: Array, k: int) -> Array:
        """Power emitted by the BOA at absolute time ``u`` (gate 0 of round trip 0 = 0)."""
        shot = np.floor((u - self.t_ns[0]) / self.period_ns).astype(int)
        local = u - shot * self.period_ns
        rnd = np.clip(shot // self.params.harmonic, 0, x.shape[0] - 1)
        i = np.rint((local - self.t_ns[0]) / self.dt).astype(int)
        ok = (shot >= 0) & (i >= 0) & (i < self.t_ns.size)
        return np.asarray(np.where(ok, x[rnd, k, np.clip(i, 0, self.t_ns.size - 1)], 0.0))

    def light(self, rnd: int, t_ns: float, z: Array) -> tuple[Array, Array]:
        """Power along the fiber at one moment.

        Args:
            rnd: Round trip whose gate opens at ``t_ns`` = 0.
            t_ns: Time after this gate.
            z: Positions [m].

        Returns:
            Light towards the array and towards the mirror, each [channel, position] in W.
            The broadband ASE leaves the setup behind the array.
        """
        p = self.params
        z = np.asarray(z, dtype=float)
        now = t_ns + rnd * p.harmonic * self.period_ns
        nk = len(p.wavelengths_nm)
        fwd, bwd = np.zeros((nk + 1, z.size)), np.zeros((nk + 1, z.size))
        arm = z < p.z_boa
        conn = p.mirror_fiber_m  # connector of the mirror arm
        att = np.asarray([_lin(-v) for v in p.loss_db(z)])
        for k in range(nk + 1):
            lam = p.lambdas[k] if k < nk else LAMBDA_REF_NM
            # mirror arm: left output, reflected at z = 0
            once = np.where(z < conn, _lin(-p.connector_db), 1.0)
            to_mirror = self._emitted(self.left, now - (p.z_boa - z) * p.ns_per_m, k) * once
            reflected = (
                self._emitted(self.left, now - (p.z_boa + z) * p.ns_per_m, k)
                * p.mirror_reflectivity
                * _lin(-p.connector_db)
                * np.where(z < conn, 1.0, _lin(-p.connector_db))
            )
            delay = p.delay_ns(z, np.asarray(lam))
            out = self._emitted(self.right, now - delay, k) * att
            fwd[k] = np.where(arm, reflected, out)
            bwd[k] = np.where(arm, to_mirror, 0.0)
            if k == nk:
                continue
            zg = p.z_gratings[k]
            fwd[k] = np.where(z > zg, fwd[k] * (1 - p.end_reflectivity), fwd[k])
            total = p.return_ns[k] - delay
            ref = self._emitted(self.right, now - total, k) * p.line_transmission / att
            bwd[k] = np.where(~arm & (z <= zg), ref, bwd[k])
        if p.end == "mirror":  # the other light: every bin with its own delay, and reflected
            going, coming = np.zeros(z.size), np.zeros(z.size)
            for k, lam in enumerate(p.light_bins[0]):
                delay = p.delay_ns(z, lam)
                total = 2 * float(p.delay_ns(np.asarray(p.z_array), lam)) - delay
                going += self._emitted(self.bins, now - delay, k)
                coming += self._emitted(self.bins, now - total, k)
            behind = z > p.z_array
            going *= att * np.where(behind, 1 - p.end_reflectivity, 1.0)
            coming *= p.line_transmission / att * ~behind
            fwd[nk] = np.where(arm, fwd[nk], going)
            bwd[nk] = np.where(arm, bwd[nk], coming)
        return fwd, bwd

    # ------------------------------------------------------------------ pulse train
    def train(self, rnd: int, way_km: float, same_start: bool = True) -> PulseTrain:
        """The pulses of all wavelengths after a way through the long fiber.

        Every pulse is delayed by its own group delay and broadened by the dispersion within its
        bandwidth (convolution with a Gaussian of the width D·way·bandwidth).

        Args:
            rnd: Round trip shown.
            way_km: Way in the long fiber: 0 … length = towards the end, up to twice the length =
                on the way back.
            same_start: Start every wavelength with the pulse of the resonant one, so that only
                the fiber and the grating positions make a difference.
        """
        p = self.params
        way = min(max(way_km, 0.0), 2 * p.line_km)
        back = way > p.line_km
        start = self.right[rnd, :-1]
        if same_start:
            start = np.repeat(start[[p.resonant_index]], p.lambdas.size, axis=0)
        delay = p.dispersion_ns_per_km(p.lambdas) * way
        if back:
            delay = delay + 2 * (p.z_gratings - p.z_array) * p.ns_per_m
        slope = p.dispersion + p.slope * (p.lambdas - LAMBDA_REF_NM)
        spread = np.abs(slope) * p.grating_width_nm * way * 1e-3
        margin = 1.5 * float(spread.max()) + 2.0
        step = self.dt / 2
        t = np.arange(
            self.t_ns[0] + delay.min() - margin, self.t_ns[-1] + delay.max() + margin, step
        )
        power = np.stack(
            [
                np.interp(t - d, self.t_ns, x, left=0.0, right=0.0)
                for x, d in zip(start, delay, strict=True)
            ]
        )
        first = np.array([pulse_width(self.t_ns, x) for x in start])
        for k, s in enumerate(spread):
            if s / step > 0.1:
                power[k] = gaussian_filter1d(power[k], s / 2.3548 / step, mode="constant")
        km = 2 * p.line_km - way if back else way
        loss = _lin_array(-p.fiber_loss_db(km, p.lambdas, back))
        power *= (loss * (p.end_reflectivity if back else 1.0))[:, None]
        centre = (power * t).sum(axis=1) / np.maximum(power.sum(axis=1), 1e-300)
        width = np.array([pulse_width(t, x) for x in power])
        feet = [
            pulse_width(t, x, 0.1) - pulse_width(self.t_ns, y, 0.1)
            for x, y in zip(power, start, strict=True)
        ]
        return PulseTrain(t, power, centre, first, width, np.array(feet), spread)

    def when_at_grating(self, rnd: int, index: int) -> float:
        """Time after the gate when the pulse centre of a wavelength is at its grating."""
        return float(self.centre_ns(rnd) + self.params.return_ns[index] / 2)

    def positions(self, rnd: int, t_ns: float) -> list[PulseState]:
        """Pulse centre of every wavelength at one moment."""
        p = self.params
        out = []
        travel = t_ns - self.centre_ns(rnd)
        for k in range(len(p.wavelengths_nm)):
            lam, zg = float(p.lambdas[k]), float(p.z_gratings[k])
            half = float(p.return_ns[k]) / 2
            going = travel <= half
            way = travel if going else 2 * half - travel  # delay seen from the BOA
            if way < 0:
                out.append(PulseState(lam, p.z_boa, 0, zg - p.z_boa))
                continue
            z = self._position(way, lam)
            out.append(PulseState(lam, z, 1 if going else -1, zg - z))
        return out

    def _position(self, delay: float, lam: float) -> float:
        """Inverse of :meth:`SimParams.delay_ns` (piecewise linear)."""
        p = self.params
        knots = np.array([p.z_boa, p.z_splitter, p.z_array, p.z_array + 1e3])
        return float(np.interp(delay, p.delay_ns(knots, np.asarray(lam)), knots))


def simulate(p: SimParams, dt: float = 0.1) -> SimResult:
    """Follow the light over ``p.round_trips`` round trips, starting from noise.

    Raises:
        ValueError: If the pulses overlap (repetition rate too high).
    """
    cav = _Cavity(p, np.array([p.detune_ns]), dt)
    nk = len(p.wavelengths_nm)
    rows: list[list[Array]] = [[], [], []]
    gains: list[Array] = []
    bins: list[npt.NDArray[np.float32]] = []
    out: Array | None = None
    for _ in range(p.round_trips):
        state = cav.step(out, 1)
        out = state[2]
        for r, x in zip(rows, state[:3], strict=True):
            r.append(np.concatenate([x[0, :nk], x[0, nk:].sum(axis=0, keepdims=True)]))
        gains.append(state[3][0, p.resonant_index])
        bins.append(out[0, nk:].astype(np.float32))
    back, left, right = (np.stack(r) for r in rows)
    return SimResult(
        p,
        cav.t,
        drive(p, cav.t),
        back,
        left,
        right,
        10 * np.log10(np.maximum(np.stack(gains), 1e-12)),
        np.stack(bins),
    )


@dataclass(frozen=True)
class ScanResult:
    """Simulated frequency scan.

    Attributes:
        detune_ns: Δt per round trip against the resonant grating.
        frequency_hz: Drive frequencies.
        energy_j: Pulse energy after the last round trip [frequency, channel].
    """

    params: SimParams
    detune_ns: Array
    frequency_hz: Array
    energy_j: Array


def scan(p: SimParams, span_ns: float = 30.0, points: int = 121, dt: float = 0.25) -> ScanResult:
    """Pulse energy of every wavelength over the drive frequency.

    Args:
        p: Setup; ``detune_ns`` is replaced by the scan.
        span_ns: Scan from −span to +span around the resonant grating.
        points: Number of frequencies.
        dt: Time step [ns].
    """
    setup = p
    if p.end == "mirror":  # many wavelength bins: coarser, otherwise it takes minutes
        points, p = (points + 1) // 2, replace(p, mirror_bins=40)
    det = np.linspace(-span_ns, span_ns, points)
    cav = _Cavity(replace(p, detune_ns=0.0), det, dt)
    out: Array | None = None
    for _ in range(p.round_trips):
        out = cav.step(out, points)[2]
    assert out is not None
    freq = np.array([p.frequency_hz(float(d)) for d in det])
    energy = np.asarray(out.sum(axis=-1) * dt * 1e-9)
    nk = len(p.wavelengths_nm)
    merged = np.concatenate([energy[:, :nk], energy[:, nk:].sum(axis=1, keepdims=True)], axis=1)
    return ScanResult(setup, det, freq, merged)
