"""Construction kit: calculation of any setup and the page with the canvas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pulssim.bench import DIRECT_OHM, TEMPLATES, Bench, Network, drive_volts, run_bench, template
from pulssim.model import DIODE_OHM, DIODE_V, SimParams, simulate

P = SimParams(line_km=25.0, segments=1)


def test_linear_agrees_with_the_lab_model() -> None:
    """The kit has no series resistor: the current follows the shape of the generator."""
    peak = (P.ch2_v - DIODE_V) / (P.resistor_ohm + DIODE_OHM) * 1e3
    direct = replace(P, resistor_ohm=DIRECT_OHM, ch2_v=drive_volts(peak, DIRECT_OHM))
    r, old = run_bench(template("linear", P)), simulate(direct)
    assert 1e9 / r.period_ns == pytest.approx(P.frequency_hz(), rel=1e-9)
    np.testing.assert_allclose(r.build_up("boa1", "b")[-1], old.energy_j[-1], rtol=0.01)


def test_ring_round_trip_passes_the_boa_once() -> None:
    net = Network(template("ring_array", P))
    loop = net.best_loop(1550.0)
    assert loop is not None and loop.boas == 1
    metres = 25000 + P.boa_left_m + P.boa_right_m + 2.0 + 2 * P.spacing_m
    assert loop.round_trip_ns == pytest.approx(metres * P.ns_per_m, abs=0.01)


def test_ring_direction_without_isolator() -> None:
    """The isolator blocks one of the two directions."""
    b = template("ring_filter", P)
    r = run_bench(b)
    assert r.build_up("boa1", "b")[-1].sum() > 20 * r.build_up("boa1", "a")[-1].sum()


def test_fibers_of_boa_and_mirror_count() -> None:
    b = template("linear", P)
    before = Network(b).best_loop(1550.0)
    b.parts["mirror1"].values["length"] += 1.0
    b.parts["boa1"].values["right_m"] += 0.5
    after = Network(b).best_loop(1550.0)
    assert before is not None and after is not None
    assert after.round_trip_ns - before.round_trip_ns == pytest.approx(3.0 * P.ns_per_m, abs=1e-3)


def test_fiber_type() -> None:
    b = template("linear", P)
    b.parts["spool1"].values["glass"] = "dsf"
    assert b.parts["spool1"]["dispersion"] == 0.0
    b.parts["spool1"].values["glass"] = "own"
    assert b.parts["spool1"]["dispersion"] == P.dispersion


def test_current_of_the_generator() -> None:
    b = template("linear", P)
    b.generator["current_ma"] = 600.0
    trace = run_bench(b).traces["boa1"]
    assert trace.current_ma.max() == pytest.approx(600, rel=1e-3)


def test_osa_moment_and_average() -> None:
    """The moments of one period add up to the averaged spectrum."""
    r = run_bench(template("linear", P))
    lam = np.arange(1530, 1600, 0.5)
    times = np.arange(-30, 130, 0.5)
    shot = r.shots - 1
    total = sum(r.spectrum_now("osa1", shot, float(t), lam) for t in times) * 0.5
    np.testing.assert_allclose(total / r.period_ns, r.spectrum("osa1", shot, lam), rtol=0.02)
    assert not r.spectrum_now("osa1", shot, 5000.0, lam).any()


def test_photodiode_bandwidth() -> None:
    """A slow scope makes the pulse lower and longer but keeps its energy."""
    b = template("linear", P)
    t, fast = run_bench(b).signal("photodiode1", 39)
    b.parts["photodiode1"].values["bandwidth_mhz"] = 20.0
    _t, slow = run_bench(b).signal("photodiode1", 39)
    fast, slow = np.nan_to_num(fast.sum(axis=0)), np.nan_to_num(slow.sum(axis=0))
    assert slow.max() < 0.95 * fast.max() and t.size == slow.size
    assert slow.sum() == pytest.approx(fast.sum(), rel=0.02)


def test_storing_and_wrong_input() -> None:
    b = template("ring_array", P)
    again = Bench.from_dict(b.to_dict())
    assert again.to_dict() == b.to_dict()
    for wrong in ({}, {"parts": [{"id": "x", "kind": "nothing"}], "wires": []}, []):
        with pytest.raises(ValueError):
            Bench.from_dict(wrong)
    with pytest.raises(ValueError, match="itself"):
        b.connect(("boa1", "a"), ("boa1", "a"))


def test_mirror_directly_at_the_boa() -> None:
    b = Bench()
    boa = b.add("boa", left_m=0.0)
    mirror = b.add("mirror", length=0.0)
    b.connect((boa.id, "a"), (mirror.id, "a"))
    with pytest.raises(ValueError, match="centimetres"):
        run_bench(b)


def test_page(qtbot: Any, tmp_path: Path) -> None:
    from pulssim.kit import KitView

    view = KitView(tmp_path / "kit.json", lambda: P)
    qtbot.addWidget(view)
    view.show()
    done: Callable[[], bool] = lambda: view.result is not None and not view._dirty
    qtbot.waitUntil(done, timeout=20000)
    # typing a frequency leaves the resonance
    knob = view.knobs["frequency_hz"]
    knob.setValue(knob.value() + 0.5)  # type: ignore[attr-defined]
    assert view.bench.generator["mode"] == "fixed"
    view.undo()
    assert view.bench.generator["mode"] == "loop"
    # the OSA shows the light of the moment
    assert view._osa_data
    osa = next(iter(view._osa_data))
    view.canvas.select(osa)
    assert view.plots.currentWidget() is view.osa_box
    view._osa_jump()
    assert "Strongest now" in view.osa_info.text() and view.canvas.items_of[osa].picture
    pd = next(iter(view._pd_data))
    view.canvas.select(pd)
    assert view.plots.currentWidget() is view.pd_box and "FWHM" in view.pd_info.text()
    assert view.canvas.items_of[pd].trace is not None
    # build a setup by hand
    view.use_template("empty")
    boa = view.canvas.add("boa")
    mirror = view.canvas.add("mirror")
    assert view.canvas.connect_ports((boa.id, "a"), (mirror.id, "a"))
    view.result = None
    qtbot.waitUntil(done, timeout=20000)
    assert "No closed loop" in view.notes.text()
    view.canvas.select(mirror.id)
    view.canvas.remove_selected()
    assert list(view.bench.parts) == [boa.id] and not view.bench.wires
    view.save()
    assert KitView(tmp_path / "kit.json").bench.to_dict() == view.bench.to_dict()
    qtbot.waitUntil(lambda: not view._running, timeout=20000)


def test_light_at_the_gratings() -> None:
    """Every wavelength turns round at its own grating, the energies agree with the network."""
    b = template("linear", P)
    b.parts["array1"].values["reflectivity"] = 100.0  # nothing left behind the grating
    r = run_bench(b)
    lams = b.parts["array1"].wavelengths
    way = r.main_ways(("array1", "a"))[0]
    emitter = r.emitters[way.source]
    middle = float(way.delay[0]) + float(emitter.t[emitter.data[-1].sum(axis=0).argmax()])
    shot = emitter.data.shape[0] - 1
    seen = np.zeros((2, r.net.n_lines))
    places = np.zeros(r.net.n_lines)
    for t in np.arange(middle - 40, middle + 40, 1.0):
        m = r.gratings("array1", shot, t)
        assert np.isfinite(m.forward).all() and np.isfinite(m.backward).all()
        light = m.forward[: r.net.n_lines]
        seen += [light.max(axis=1), m.backward[: r.net.n_lines].max(axis=1)]
        for k, row in enumerate(light):
            lit = m.x_m[row > 1e-3 * max(row.max(), 1e-12)]
            places[k] = max(places[k], lit.max(initial=0))
    assert (seen > 0).all()
    np.testing.assert_allclose(places, [x for x, _ in b.parts["array1"].gratings], atol=0.01)
    assert len(lams) == r.net.n_lines


def test_sizes_do_not_change_the_result() -> None:
    b = template("linear", P)
    before = run_bench(b)
    b.parts["spool1"].width = 900.0
    again = Bench.from_dict(b.to_dict())
    assert again.parts["spool1"].width == 900.0
    np.testing.assert_array_equal(
        run_bench(again).build_up("boa1", "b"), before.build_up("boa1", "b")
    )
    old = b.to_dict()
    for d in old["parts"]:
        del d["size"]
    assert Bench.from_dict(old).parts["spool1"].width == 0.0


def make_view(qtbot: Any, folder: Path) -> Any:
    from pulssim.kit import KitView

    view = KitView(folder / "kit.json", lambda: P)
    qtbot.addWidget(view)
    view.resize(1500, 900)
    view.show()
    return view


def test_delete_and_resize_on_the_canvas(qtbot: Any, tmp_path: Path) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    view = make_view(qtbot, tmp_path)
    canvas = view.canvas
    view.use_template("linear")
    canvas.select("spool1")
    item = canvas.items_of["spool1"]
    left, wide = item.part.x, item.size[0]
    press, move, release = QTest.mousePress, QTest.mouseMove, QTest.mouseRelease
    button = Qt.MouseButton.LeftButton
    area = canvas.viewport()
    grip = canvas.mapFromScene(item.mapToScene(item.grip))
    press(area, button, pos=grip)
    move(area, grip + QPoint(60, 0))
    release(area, button, pos=grip + QPoint(60, 0))
    assert item.size[0] > wide and item.part.x == left
    assert item.part["length"] == pytest.approx(P.line_km)
    canvas.usual_size()
    assert item.size[0] == wide
    press(area, button, pos=canvas.mapFromScene(item.mapToScene(item.cross)))
    assert "spool1" not in view.bench.parts
    view.undo()
    assert "spool1" in view.bench.parts
    menu = canvas.menu_for(canvas.items_of["pc1"])
    menu.actions()[0].trigger()
    assert "pc1" not in view.bench.parts


def test_own_setups_are_templates(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pulssim.local.SETUPS", tmp_path)
    view = make_view(qtbot, tmp_path)
    view.use_template("ring_filter")
    assert view.save_file(tmp_path / "Mine.json")
    view.use_template("linear")
    view._fill_templates()
    view._template_chosen(view.templates.findText("Mine"))
    assert "filter1" in view.bench.parts


def test_laser_between_two_gratings() -> None:
    b = template("linear_fbg", P)
    r = run_bench(b)
    way = 1e9 / r.period_ns
    arms = P.line_km * 1e3 + P.boa_left_m + P.boa_right_m
    assert way == pytest.approx(299792458.0 / (2 * P.n_g * arms), rel=1e-3)
    _t, power = r.signal("photodiode1", r.shots - 1)
    first = r.signal("photodiode1", 0)[1]
    assert np.nanmax(power) > 10 * np.nanmax(first)  # it lases


def test_reference_setup_is_not_offered() -> None:
    assert "linear" not in TEMPLATES and all(template(name, P).generator for name in TEMPLATES)
