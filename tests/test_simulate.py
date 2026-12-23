"""Model and window of the pulse simulation."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from pulssim.model import (
    SimParams,
    SimResult,
    attenuation_change,
    current_ma,
    drive,
    saturation_scale,
    scan,
    shape_from_trace,
    simulate,
)

LINE = {
    "wavelengths_nm": (1540.0, 1545.0, 1550.0, 1555.0, 1560.0),
    "line_km": 50.0,
    "segments": 4,
}


def line(**values: Any) -> SimParams:
    """A 50 km line of four parts with five gratings."""
    return SimParams(**{**LINE, **values})


@pytest.fixture(scope="module")
def result() -> SimResult:
    return simulate(line())  # clearly above threshold


def test_delays_and_resonance() -> None:
    p = line()
    ns_per_m = 1.468 / 0.299792458
    assert p.tau_mirror_ns == pytest.approx(4.0 * ns_per_m)
    # 10 nm: 2·50 km·(17·10 + slope) plus two grating distances there and back
    rt = p.round_trip_ns
    disp = 2 * p.line_km * (17 * 10 + 0.058 * 50) * 1e-3
    assert rt[4] - rt[2] == pytest.approx(disp + 0.4 * ns_per_m)
    assert p.frequency_hz() == pytest.approx(1e9 / rt[2])
    assert p.frequency_hz(5.0) > p.frequency_hz()
    assert replace(p, harmonic=3).frequency_hz() == pytest.approx(3 * p.frequency_hz())


def test_loss_budget() -> None:
    p = line(
        connector_db=0,
        splice_db=0,
        pc_loss_db=0,
        splitter_ratio=0.5,
        splitter_loss_db=1,
        grating_reflectivity=1,
        attenuation_db_km=0.2,
        line_km=50,
    )
    assert 10 * np.log10(p.line_transmission) == pytest.approx(-2 * (10 + 4.0103), abs=1e-3)
    p = line()  # 4 connectors, 3 splices, PC, splitter, fiber
    assert float(p.loss_db(np.asarray(p.z_array))) == pytest.approx(
        1.2 + 0.9 + 0.2 + 0.4576 + 0.3 + 0.2 * p.line_km, abs=1e-3
    )


def test_gate_edges() -> None:
    p = line(rise_ns=4, fall_ns=2)
    t = np.arange(-20, 70, 0.01)
    g = drive(p, t)
    up = t[np.argmax(g > 0.9)] - t[np.argmax(g > 0.1)]
    assert up == pytest.approx(4, abs=0.03)
    assert (g > 0.5).sum() * 0.01 == pytest.approx(50, abs=0.05)


def test_recorded_driver_pulse() -> None:
    t = np.arange(0, 300, 0.1)
    volts = 0.02 + 1.7 * np.interp(t, [100, 105, 110, 145, 150], [0, 0.45, 1, 0.9, 0])
    volts[1510:1600] -= 0.3  # undershoot
    shape = shape_from_trace(t, volts)
    x, y = np.asarray(shape).T
    assert y.max() == pytest.approx(1, abs=0.02)
    assert np.interp(0, x, y) == pytest.approx(0.5, abs=0.08)
    assert y[0] == y[-1] == 0
    assert x[-1] - x[0] == pytest.approx(50, abs=1.5)
    p = line(drive_shape=shape, line_km=25, segments=2, round_trips=20)
    assert SimParams.from_dict(p.to_dict()) == p
    assert simulate(p).energy_j[-1, 2] > 1e-10
    with pytest.raises(ValueError, match="No driver pulse"):
        shape_from_trace(t, np.random.default_rng(0).normal(size=t.size))


def test_driver_current() -> None:
    p = line(ch2_v=12, resistor_ohm=22)
    i = current_ma(p, np.array([0.0, 0.05, 1.0]))
    assert i[:2].tolist() == [0, 0]  # below the forward voltage
    volts = i[2] * 1e-3 * 22 + 0.82 + 0.87 * i[2] * 1e-3
    assert volts == pytest.approx(12)
    assert current_ma(line(), np.array([1.0]))[0] == pytest.approx(536, abs=3)


def test_carrier_lifetime() -> None:
    """A short lifetime gives the instant gain, a long one a later and weaker pulse."""
    p = line(round_trips=3)
    ref, fast, slow = (simulate(replace(p, carrier_ns=x), 0.2) for x in (0.0, 0.01, 3.0))
    np.testing.assert_allclose(fast.right.sum(axis=(1, 2)), ref.right.sum(axis=(1, 2)), rtol=0.03)
    first = [int(np.argmax(r.gain_db[0] > 10)) for r in (ref, slow)]
    assert first[1] > first[0]
    assert np.isfinite(slow.right).all()
    assert slow.right[0].sum() < ref.right[0].sum()


def test_less_current_gives_less_power() -> None:
    assert saturation_scale(np.array([0.0, 475.0, 900.0])) == pytest.approx([0.05, 0.5, 1.0])
    peak = [
        simulate(line(resistor_ohm=r, round_trips=20)).right[-1].sum(axis=0).max()
        for r in (11.0, 22.0)
    ]
    assert 0.4 < peak[1] / peak[0] < 0.65


def test_only_the_resonant_grating_lases(result: SimResult) -> None:
    e = result.energy_j
    assert e[-1, 2] > 100 * np.delete(e[-1, :5], 2).max()
    assert e[-1, 2] > 100 * e[0, 2]
    assert e[-1, 2] == pytest.approx(e[-2, 2], rel=1e-3)  # steady
    # the strong part starts one mirror round trip after the gate opens
    total = result.right[-1].sum(axis=0)
    start = result.t_ns[np.argmax(total > total.max() / 2)]
    assert start == pytest.approx(result.params.tau_mirror_ns, abs=6)


def test_gate_shorter_than_mirror_arm_does_not_lase() -> None:
    r = simulate(line(pulse_ns=15, round_trips=15))
    assert r.energy_j[-1, 2] <= r.energy_j[0, 2] * 1.01


def test_gain_equation_holds(result: SimResult) -> None:
    """Extracted power matches h0 − h in the saturated pulse."""
    from pulssim.model import _Boa

    p = result.params
    boa = _Boa(p, result.t_ns)
    i = int(np.argmin(abs(result.t_ns - 35)))
    h = np.log(10 ** (result.gain_db[-1, i] / 10)) / boa.shape[p.resonant_index, 0]
    p_in = (result.back[-1] + result.echo[-1])[:, i].sum()
    used = (result.left[-1] + result.right[-1])[:, i].sum() - p_in
    a, b = boa.sat
    used /= boa.scale[i]
    assert a * used + b * used**2 == pytest.approx(boa.h0[i] - h, rel=1e-3)
    assert result.gain_db[-1, i] < p.gain_db - 10  # saturated


def test_gain_curve_of_the_data_sheet() -> None:
    """BOA1550S: −3 dB at 18 dBm, −10 dB at 21 dBm, 0.6 dB at 14 dBm, ASE about 3 mW."""
    from pulssim.model import _Boa

    at_900_ma = line(
        ch2_v=12,
        resistor_ohm=(12 - 0.82) / 0.9 - 0.87,
        gain_offset_db=0,
        sat_offset_db=0,
        gain_center_nm=1557,
        gain_width_nm=105,
    )
    p = replace(at_900_ma, wavelengths_nm=(1557.0,), noise_figure_db=-40)
    boa = _Boa(p, np.array([20.0]))
    p_in = np.zeros((400, boa.shape.size, 1))
    p_in[:, 0, 0] = np.logspace(-7, -2, 400)
    gain = boa.gain(p_in, slice(0, 1))[0][:, 0, 0]
    out = 10 * np.log10(gain * p_in[:, 0, 0] * 1e3)
    drop = 27 - 10 * np.log10(gain)
    assert np.interp([14, 18, 21], out, drop) == pytest.approx([0.6, 3.0, 10.0], abs=0.15)
    noise = _Boa(at_900_ma, np.array([20.0])).gain(np.zeros((1, 1, 1)), slice(0, 1))[1]
    assert noise.sum() * 1e3 == pytest.approx(3.0, abs=0.5)


def test_positions_when_1550_is_at_its_grating(result: SimResult) -> None:
    p, rnd = result.params, 39
    t = result.when_at_grating(rnd, 2)
    s = result.positions(rnd, t)
    assert s[2].to_grating_m == pytest.approx(0, abs=1e-6)
    assert [x.direction for x in s[:2]] == [-1, -1]  # shorter wavelengths are already reflected
    assert [x.direction for x in s[3:]] == [1, 1]
    way = (
        17 * 5 - 0.058 * 12.5
    ) * p.line_km * 1e-3 / p.ns_per_m + 0.1  # dispersion + grating distance
    assert s[1].to_grating_m == pytest.approx(way, abs=1e-3)


def test_light_in_the_fiber(result: SimResult) -> None:
    p, rnd = result.params, 39
    t = result.when_at_grating(rnd, 2)
    zg = p.z_gratings[2]
    fwd, bwd = result.light(rnd, t, np.array([zg - 0.01, zg + 0.01]))
    assert bwd[2, 0] == pytest.approx(fwd[2, 0] * p.grating_reflectivity, rel=0.01)
    assert bwd[2, 1] == 0
    assert fwd[2, 1] == pytest.approx(fwd[2, 0] * (1 - p.grating_reflectivity), rel=0.01)
    # the light arriving at the BOA is the returning pulse of the solver
    back = p.round_trip_ns[2] + 10.0
    _f, b = result.light(rnd - 1, back, np.array([p.z_boa]))
    i = int(np.argmin(abs(result.t_ns - 10.0)))
    assert b[2, 0] == pytest.approx(result.back[rnd, 2, i], rel=0.02)
    # mirror arm: arriving light is the echo
    f, _b = result.light(rnd, 35.0, np.array([p.z_boa - 1e-6]))
    i = int(np.argmin(abs(result.t_ns - 35.0)))
    assert f[2, 0] == pytest.approx(result.echo[rnd, 2, i], rel=0.02)


def test_photodiode_sees_the_outgoing_pulse(result: SimResult) -> None:
    p = result.params
    ns_per_m = 1.468 / 0.299792458
    assert p.photodiode_delay_ns == pytest.approx((1.0 + 2.0 + 1) * ns_per_m + 5.054, abs=0.01)
    # connector, PC, connector, 10 % port, connector, 50/50
    share = 10 ** (-(0.3 + 0.2 + 0.3 + 0.3 + 0.3) / 10) * 0.1 * 0.5
    np.testing.assert_allclose(result.photodiode, result.right * share)
    # port 1 and port 2 share the returning light 90:10
    at_port1 = result.back / p.port1_transmission
    np.testing.assert_allclose(result.port2, at_port1 / 9)


def test_side_arm_and_osa(result: SimResult) -> None:
    p, rnd = result.params, 39
    i = int(np.argmin(abs(result.t_ns - 40.0)))
    t = float(result.t_ns[i]) + p.splitter_ns + 0.8 * p.ns_per_m
    common, pd, osa = result.side_arm(rnd, t, np.array([0.8, 5.0]))
    assert p.half_splitter_m == 0.5
    assert not common.any()  # both places are behind the 50/50 splitter
    first = result.side_arm(rnd, t - 0.6 * p.ns_per_m, np.array([0.2]))
    np.testing.assert_allclose(first[0][:, 0], (pd + osa)[:, 0], rtol=0.02)
    assert not first[1].any()
    assert result.gate_level(20.0) > 0.95
    assert result.gate_level(20.0 + result.period_ns) > 0.95
    assert result.gate_level(5000.0) == 0
    np.testing.assert_allclose(pd[:, 0], result.photodiode[rnd, :, i], rtol=0.02)
    np.testing.assert_allclose(osa[:, 0], pd[:, 0])  # 50/50
    assert not pd[:, 1].any()  # behind the photodiode
    # the spectrum contains the energy of all channels
    lam = np.arange(1440, 1700, 0.005)
    power = result.osa_spectrum(rnd, lam).sum() * 0.005 / p.osa_rbw_nm
    expected = result.energy_j[rnd].sum() * p.frequency_hz() * p.port4_transmission * 0.5
    assert power == pytest.approx(expected, rel=0.06)
    assert lam[np.argmax(result.osa_spectrum(rnd, lam))] == pytest.approx(1550, abs=0.01)


def test_light_along_the_fiber(result: SimResult) -> None:
    p, rnd = result.params, 39
    # attenuation of single-mode fiber: nearly flat at the gratings, higher at 1600 nm
    change = attenuation_change(np.array([1540.0, 1550.0, 1560.0, 1600.0]))
    assert abs(change[:3]).max() < 0.0015
    assert 0.005 < change[3] < 0.03
    # half of the line: connector behind the splitter, fiber and the splices passed
    half = p.fiber_loss_db(20.0, np.array([1550.0])) - p.fiber_loss_db(0.0, np.array([1550.0]))
    assert half[0] == pytest.approx(0.3 + 20 * 0.2 + 0.3)
    # the light coming back has the power the solver uses (before splitter, PC and connectors)
    back = result.fiber_power(rnd, 0.0, returning=True)
    front = float(p.loss_db(np.asarray(p.z_splitter)))
    energy = back[2] / p.frequency_hz() * 10 ** (-front / 10)
    assert energy == pytest.approx(result.energy_j[rnd, 2] * p.line_transmission, rel=1e-3)
    # spectrum and pulse contain this power
    lam = np.arange(1530, 1570, 0.005)
    for place, returning in ((0.0, True), (30.0, True)):
        total = result.fiber_power(rnd, place, returning).sum()
        seen = result.fiber_spectrum(rnd, lam, place, returning).sum() * 0.005 / p.osa_rbw_nm
        assert seen == pytest.approx(total, rel=0.01)
        t, y = result.fiber_pulse(rnd, place, returning)
        mean = y.sum() * (t[1] - t[0]) * 1e-9 * p.frequency_hz()
        assert mean == pytest.approx(total, rel=0.01)
    # the noise spreads by dispersion
    first = simulate(replace(p, round_trips=1))
    lengths = [np.ptp(t[y > y.max() / 2]) for t, y in (first.fiber_pulse(0, d) for d in (0, 49.9))]
    assert lengths[1] > 1.5 * lengths[0]


def test_end_of_the_line() -> None:
    p = line(line_km=25.0, segments=2)
    one = simulate(replace(p, end="fbg", wavelengths_nm=(1550.0,)))
    many = simulate(p)
    assert one.energy_j[-1, 0] == pytest.approx(many.energy_j[-1, 2], rel=0.02)
    mirror = replace(p, end="mirror", mirror_bins=60)
    assert np.ptp(mirror.z_gratings) == 0
    # the drive frequency chooses the wavelength out of the whole spectrum
    for lam in (1550.0, 1560.0):
        r = simulate(replace(mirror, resonant_nm=lam))
        energy = r.bins[-1].sum(axis=1)
        centres, width = r.params.light_bins
        assert abs(centres[energy.argmax()] - lam) <= width
        assert r.bins.sum() == pytest.approx(r.right[:, -1].sum(), rel=1e-4)
        assert energy.max() > 20 * np.median(energy)
        # reflected light: what arrives, reflectivity, connector passed twice
        t = r.when_at_grating(39, 0)
        fwd, bwd = r.light(39, t, np.array([r.params.z_array - 0.001]))
        assert bwd[-1, 0] == pytest.approx(0.9 * 10**-0.06 * fwd[-1, 0], rel=0.02)
        x = np.arange(1500, 1640, 0.02)
        there = r.fiber_spectrum(39, x, 10.0)
        back = r.fiber_spectrum(39, x, 10.0, returning=True)
        assert back.sum() < 0.9 * there.sum()
    for wrong in ({"end": "wall"}, {"end": "fbg"}, {"pulse_shape": "x"}):
        with pytest.raises(ValueError, match="must be one of|one wavelength"):
            line(**wrong)  # type: ignore[arg-type]


def test_pulse_shapes() -> None:
    t = np.arange(-60, 120, 0.01)
    for shape in ("gauss", "triangle"):
        g = drive(line(pulse_shape=shape, pulse_ns=40), t)
        assert (g >= 0.5).sum() * 0.01 == pytest.approx(40, abs=0.05)
        assert t[g.argmax()] == pytest.approx(20, abs=0.02)
        assert simulate(line(pulse_shape=shape, round_trips=2)).energy_j[-1].sum() > 0


def test_scan_finds_every_grating() -> None:
    p = line(round_trips=25)
    s = scan(p, 25, 51)
    best = s.detune_ns[s.energy_j[:, :5].argmax(axis=0)]
    np.testing.assert_allclose(best, p.round_trip_ns[2] - p.round_trip_ns, atol=1.6)
    assert (np.diff(s.frequency_hz) > 0).all()


def test_harmonic_gives_the_same_pulse(result: SimResult) -> None:
    r = simulate(replace(result.params, harmonic=10))
    assert r.energy_j[-1, 2] == pytest.approx(result.energy_j[-1, 2], rel=1e-6)


def test_bad_values() -> None:
    with pytest.raises(ValueError, match="mirror arm"):
        line(mirror_fiber_m=0, boa_left_m=0)
    with pytest.raises(ValueError, match="overlap"):
        simulate(line(harmonic=100000))
    p = line(line_km=25)
    assert SimParams.from_dict({**p.to_dict(), "unknown": 1}) == p
    with pytest.raises(ValueError, match="invalid"):
        SimParams.from_dict({"pulse_ns": "x"})
