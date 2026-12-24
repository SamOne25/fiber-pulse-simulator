"""Reels, power, scan, temperature, reaction of the BOA and own parts of the construction kit."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import Qt

from pulssim.bench import Bench, Network, run_bench, template
from pulssim.catalog import DEVICES
from pulssim.focus import FAST_PICTURES, SLOW_PICTURES, next_moment, visits
from pulssim.follow import TRACK_PX, time_text
from pulssim.layers import lasing, wanted
from pulssim.measure import (
    Scan,
    changes,
    echoes,
    frequency_scan,
    reflectors,
    scan_range,
    with_reflection,
)
from pulssim.model import SimParams
from pulssim.power import inner_port, kerr_warning, part_ways, port_power, pulse_numbers
from pulssim.reels import CONNECTOR_DB, add_reel, join, reels_of, split
from pulssim.reflect import meetings
from pulssim.route import destinations, find_route, peak_after, pulse_of, side_ways
from pulssim.snapshots import read_snapshots
from pulssim.time_window import PICTURES, return_time
from pulssim.timing import reaction
from pulssim.widgets import energy_text, power_text

P = SimParams(wavelengths_nm=(1545.0, 1550.0, 1555.0), line_km=10.0, segments=1)


@pytest.fixture(scope="module")
def result() -> Any:
    return run_bench(template("linear", P))


def ready(view: Any) -> bool:
    """The simulation of the present setup has finished."""
    from pulssim.widgets import pending_tasks

    return view.result is not None and not view._delay.isActive() and not pending_tasks()


def make_view(qtbot: Any, folder: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from pulssim.kit import KitView

    monkeypatch.setattr("pulssim.local.SETUPS", folder / "setups")
    monkeypatch.setattr("pulssim.local.PARTS", folder / "my_parts.json")
    view = KitView(folder / "kit.json", lambda: P)
    qtbot.addWidget(view)
    view.resize(1500, 900)
    view.show()
    view.use_template("linear")
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    return view


def test_reels_split_and_join_change_nothing() -> None:
    b = template("linear", P)
    line = b.parts["spool1"]
    add_reel(line, 5.0)
    assert [r.km for r in reels_of(line)] == pytest.approx([10.0, 5.0])
    assert reels_of(line)[0].end_db == CONNECTOR_DB
    before = run_bench(b).build_up("boa1", "b")
    pieces = split(b, line.id)
    assert sum(p.kind == "spool" for p in b.parts.values()) == 2
    np.testing.assert_allclose(run_bench(b).build_up("boa1", "b"), before, rtol=1e-6)
    joined = join(b, [getattr(p, "id", p) for p in pieces])
    assert joined.length_m == pytest.approx(15000)
    np.testing.assert_allclose(run_bench(b).build_up("boa1", "b"), before, rtol=1e-6)


def test_join_puts_missing_connectors() -> None:
    b = Bench()
    one, two = b.add("spool", 0, 0, length=3.0), b.add("spool", 200, 0, length=4.0)
    b.connect((one.id, "b"), (two.id, "a"))
    assert [r.end_db for r in reels_of(join(b, [one.id, two.id]))] == [CONNECTOR_DB, 0.0]


def test_power_falls_by_the_loss_of_the_part(result: Any) -> None:
    shot = result.shots - 1
    way = next(w for w in part_ways(result, "spool1", shot) if w.entrance == "a")
    into, _ = port_power(result, ("spool1", "a"), shot)
    _, out = port_power(result, ("spool1", "b"), shot)
    drop = 10 * np.log10(into.energy_j[1] / out.energy_j[1])
    assert drop == pytest.approx(way.loss_db[1], abs=0.05)


def test_first_pulse_is_only_ase(result: Any) -> None:
    energy = result.build_up("boa1", "b")
    assert energy[-1, 1] > 5 * energy[0, 1]


def test_scan_finds_the_resonances() -> None:
    b = template("linear", P)
    low, high = scan_range(b)
    scan = frequency_scan(b, "photodiode1", np.linspace(low, high, 31), rounds=20)
    best = scan.frequency_hz[np.argmax(scan.power_w[:, 1])]
    loop = next(x for x in Network(b).loops if x.wavelength_nm == 1550.0)
    assert abs(best - 1e9 / loop.round_trip_ns) < 0.15 * (high - low)


def test_scan_can_be_stopped() -> None:
    b = template("linear", P)
    scan = frequency_scan(b, "photodiode1", np.linspace(9000, 9001, 9), 2, lambda n: n < 3)
    assert scan.frequency_hz.size < 9


def test_temperature_moves_gratings_and_resonance() -> None:
    b = template("linear", P)
    cold = Network(b).loops
    b.generator["room_c"] = 30.0
    warm = Network(b).loops
    shift = warm[0].wavelength_nm - cold[0].wavelength_nm
    assert shift == pytest.approx(0.1, abs=0.01)
    longer = warm[0].round_trip_ns / cold[0].round_trip_ns - 1
    assert longer == pytest.approx(7e-5, rel=0.05)
    b.generator["room_c"] = 20.0
    b.parts["array1"].values["extra_k"] = 10.0
    only = Network(b).loops[0]
    assert only.wavelength_nm == warm[0].wavelength_nm
    assert only.round_trip_ns / cold[0].round_trip_ns - 1 < 2e-6


def test_old_files_have_room_temperature() -> None:
    data = template("linear", P).to_dict()
    del data["generator"]["room_c"]
    for d in data["parts"]:
        d["values"].pop("extra_k", None)
    assert Bench.from_dict(data).generator["room_c"] == 20.0


def test_boa_reacts_after_the_edge(result: Any) -> None:
    seen = reaction(result, "boa1")
    assert seen is not None
    when = {s.name: s.after_ns for s in seen.steps}
    assert -0.1 < when["Gain begins (0 dB)"] < when["Gain 10 dB"] < when["Light (ASE) at 50 %"] < 15


def test_own_part(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    array = view.bench.parts["array1"]
    array.values["reflectivity"] = 33.0
    assert view.keep_part(array, "My array")
    qtbot.waitUntil(lambda: "My array" in view.own_buttons)
    view.own_buttons["My array"].click()
    new = view.canvas.selected_part()
    assert new.id != array.id and new["reflectivity"] == 33.0 and new.title == "My array"
    view.forget_part("My array")
    qtbot.waitUntil(lambda: not view.own_buttons)
    assert new.id in view.bench.parts


def test_slow_motion_runs_through_the_pulses(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    view.restart()
    assert view.shot.value() == 1 and view.slider.value() == 0
    view.speed.setCurrentIndex(view.speed.findData(0.1))
    first = view._time()
    view._advance()
    assert view.slider.value() == 0 and view._time() > first
    view.slider.setValue(view.slider.maximum())
    for _ in range(11):
        view._advance()
    assert view.shot.value() == 2 and view.slider.value() == 0


def test_tooltip_table_and_tabs(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    text = view._describe("spool1", "b")
    assert "1550 nm" in text and "dBm" in text and "together" in text
    assert "dB</td>" in view._describe("spool1", None)
    second = view.canvas.add("photodiode")
    view.bench.connect(("array1", "b"), (second.id, "a"))
    view._edited()
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    assert view.pd_choice.count() == 2
    view.pd_choice.setCurrentIndex(view.pd_choice.find(second.id))
    assert view.pd_choice.value() == second.id


def test_scan_page(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    page = view.measure
    page.points.setValue(9)
    page.rounds.setValue(4)
    page.run()
    qtbot.waitUntil(lambda: not page.running, timeout=30000)
    assert page.scan is not None and page.scan.frequency_hz.size == 9
    page.use.click()
    assert view.bench.generator["mode"] == "fixed"
    assert view.bench.generator["frequency_hz"] == pytest.approx(page.line.value(), abs=1e-3)


def test_several_pulses_at_the_photodiode(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    view.restart()
    view.pd_count.setCurrentIndex(view.pd_count.findData(7))
    assert len(view._pd_pieces) >= 7 and view.pd_all.isHidden()
    curve = view.pd_now.listDataItems()[0]
    assert np.nanmax(curve.xData) < 7 * 1000
    assert "(pulse 1)" in view.pd_info.text() and "(pulse 7)" in view.pd_info.text()
    view.pd_gaps.setChecked(False)
    curve = view.pd_now.listDataItems()[0]
    assert np.nanmax(curve.xData) == pytest.approx(6 * view.result.period_ns / 1e3, rel=0.01)
    view.shot.setValue(view.shot.maximum())
    assert f"(pulse {view.result.shots})" in view.pd_info.text()
    view.pd_count.setCurrentIndex(0)
    assert not view.pd_all.isHidden()


def test_drag_the_background(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    view = make_view(qtbot, tmp_path, monkeypatch)
    canvas, area = view.canvas, view.canvas.viewport()
    places = {k: (p.x, p.y) for k, p in view.bench.parts.items()}
    start = QPoint(30, 20)
    assert canvas.itemAt(start) is None

    def drag(way: QPoint, key: Qt.KeyboardModifier) -> None:
        QTest.mousePress(area, Qt.MouseButton.LeftButton, key, start)
        for i in range(1, 5):
            event = QMouseEvent(
                QMouseEvent.Type.MouseMove,
                QPointF(start + way * i / 4),
                area.mapToGlobal(QPointF(start + way * i / 4)),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                key,
            )
            QApplication.sendEvent(area, event)
        QTest.mouseRelease(area, Qt.MouseButton.LeftButton, key, start + way)

    before = canvas.mapToScene(start)
    drag(QPoint(120, 60), Qt.KeyboardModifier.NoModifier)
    after = canvas.mapToScene(start + QPoint(120, 60))
    assert (after - before).manhattanLength() < 5
    assert places == {k: (p.x, p.y) for k, p in view.bench.parts.items()}
    canvas.fit()
    drag(QPoint(area.width() - 40, area.height() - 30), Qt.KeyboardModifier.ShiftModifier)
    assert len(canvas.scene().selectedItems()) > 5


def test_steady_state(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pulssim.bench import run_until_steady

    b = template("linear", P)
    b.generator["rounds"] = 3
    assert run_bench(b).steady_from() is None
    r = run_until_steady(b)
    n = r.steady_from()
    assert n is not None and 2 < n < r.shots
    energy = r.build_up("boa1", "b")
    assert abs(energy[n - 1, 1] / energy[-1, 1] - 1) < 0.021
    assert abs(energy[1, 1] / energy[-1, 1] - 1) > 0.021

    view = make_view(qtbot, tmp_path, monkeypatch)
    view.until.click()
    qtbot.waitUntil(lambda: view.play.isChecked(), timeout=30000)
    qtbot.waitUntil(lambda: not view.play.isChecked(), timeout=30000)
    assert view.shot.value() == view._steady
    assert f"Steady from pulse {view._steady}" in view.moment.text()


def test_way_of_a_wavelength(result: Any) -> None:
    """Every wavelength turns at its own grating and needs the time of its round trip."""
    for k, lam in enumerate(result.lines):
        way = find_route(result, k)
        loop = result.net.best_loop(float(lam))
        assert way is not None and way.closed and loop is not None
        assert way.total_ns == pytest.approx(loop.round_trip_ns, abs=1e-6)
        assert [h.turn for h in way.hops if h.turn is not None] == [k]
        assert sum(h.part_id == "boa1" for h in way.hops) == 2
    assert destinations(result, 1) == ["photodiode1", "osa1"]
    to = find_route(result, 1, "photodiode1")
    assert to is not None and to.hops[-1].part_id == "photodiode1"
    power = peak_after(result, to.hops[-1], 1, result.shots - 1, 1.0)
    into, _out = port_power(result, ("photodiode1", "a"), result.shots - 1)
    assert into is not None
    assert power == pytest.approx(into.peak_w[1], rel=0.05)


def test_follow_a_wavelength(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    view.track.choose(1)
    marker, f = view.canvas.marker, view.follower
    assert marker.isVisible() and f.active
    places, first = set(), f.lap
    view.shot.setValue(1)
    for _ in range(2000):
        view._advance()
        places |= {x.part_id for x in f.places()}
        if f.lap > 1:
            break
    assert first == view.result.shots - 1 and f.lap == 2
    assert places == {h.part_id for h in f.trees[0].route.hops}
    wires = {w.strength for w in view.canvas.wire_items}
    assert wires == {1.0, 0.45}
    view.slider.setValue(view.slider.maximum() // 2)  # another moment moves the dot
    moment = view._time() + (view.shot.value() - 1) * view.result.period_ns
    assert f.absolute() == pytest.approx(moment, abs=0.5)
    view.track.clear()
    assert not marker.isVisible() and not f.active
    assert {w.strength for w in view.canvas.wire_items} == {1.0}


def test_generator_and_colors(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pulssim.kit import BOA_OFF, BOA_ON, REST_COLOR

    view = make_view(qtbot, tmp_path, monkeypatch)
    generator = view.canvas.generator
    assert [part for part, _cable in generator.cables] == ["boa1"]
    view.left_tabs.setCurrentIndex(1)
    generator.setSelected(True)
    assert view.left_tabs.currentIndex() == 0
    boa = view.canvas.items_of["boa1"]
    view.go_to(20.0)
    assert boa.color.name() == BOA_ON
    view.go_to(view.result.period_ns / 2)
    assert boa.color.name() == BOA_OFF
    lane = view.canvas.colors[int(np.argmax(view.result.build_up("boa1", "b")[-1][:-1]))]
    colors = {w.color for w in view.canvas.wire_items}
    assert colors <= {lane, REST_COLOR} and lane in colors
    generator.setPos(300, 400)
    assert Bench.from_dict(view.bench.to_dict()).generator_at == (300.0, 400.0)


def test_devices_length_and_osa(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    view.add_device("Alphalas UPD-15-IR2-FC")
    added = view.bench.parts["photodiode2"]
    assert added.title == "Alphalas UPD-15-IR2-FC" and added["bandwidth_mhz"] == 25000
    view.add_device("Keysight 33500B")
    assert view.bench.generator["name"] == "Keysight 33500B"
    line = view.bench.parts["spool1"]
    add_reel(line, 5.0)
    view.set_length(line, 30.0)
    assert [x.km for x in reels_of(line)] == pytest.approx([20.0, 10.0])
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    view.plots.setCurrentWidget(view.osa_box)
    assert view.osa_mean.viewRange()[1][0] == pytest.approx(-120, abs=8)
    assert view.osa_mean.viewRange()[0][0] > 1500


def test_old_file_with_resistor() -> None:
    data = template("linear", P).to_dict()
    for part in data["parts"]:
        if part["kind"] == "boa":
            part["values"]["resistor_ohm"] = 22.0
    data.pop("generator_at", None)
    assert "resistor_ohm" not in Bench.from_dict(data).parts["boa1"].values


def test_place_along_the_fiber(result: Any) -> None:
    shot = result.shots - 1
    start, end = (result.at_place("spool1", "a", shot, x)[2] for x in (0.0, 10000.0))
    np.testing.assert_allclose(start, result.energies(("spool1", "a"), shot), rtol=1e-9)
    loss = part_ways(result, "spool1", shot)[0].loss_db[1]
    assert 10 * np.log10(start[1] / end[1]) == pytest.approx(loss, abs=0.01)


def test_side_light_follows_the_shares(result: Any) -> None:
    main = find_route(result, 1)
    assert main is not None
    shot = result.shots - 1
    ways = side_ways(result, main, 1, shot)
    ends = {w.hops[-1].part_id: w.hops[-1].gain_in for w in ways}
    assert {"photodiode1", "osa1", "array1", "coupler1"} <= ends.keys()
    into, _out = port_power(result, ("osa1", "a"), shot)
    assert into is not None
    last = next(w.hops[-1] for w in ways if w.hops[-1].part_id == "osa1")
    assert peak_after(result, last, 1, shot, 0.0) == pytest.approx(into.peak_w[1], rel=0.05)
    assert len(side_ways(result, main, 1, shot, 1e-3)) < len(ways)


def test_return_loss() -> None:
    """A reflecting connector sends light back but is not a mirror of the laser."""
    b = template("linear", P)
    before = run_bench(b)
    b.parts["loss3"].values["return_db"] = 40.0
    r = run_bench(b)
    assert r.period_ns == before.period_ns
    assert len(r.net.loops) == len(before.net.loops)
    assert any(w.stray for w in r.net.arrivals)
    shot = r.shots - 1
    back = part_ways(r, "loss3", shot)
    assert any(x.entrance == x.exit == "a" and x.loss_db[1] == pytest.approx(40) for x in back)
    main = find_route(r, 1)
    assert main is not None
    thrown = [
        w.hops[0].entrance == w.hops[0].exit and w.hops[0].part_id == "loss3"
        for w in side_ways(r, main, 1, shot, 1e-5)
    ]
    assert any(thrown)


def test_pulse_between_its_half_values(result: Any) -> None:
    pulse = pulse_of(result, ("boa1", "b"), 1, result.shots - 1)
    e = result.emitters["boa1", "b"]
    y = e.data[-1, 1]
    for t in (pulse.start, pulse.end):
        assert np.interp(t, e.t, y) == pytest.approx(y.max() / 2, rel=1e-3)
    assert pulse.start < pulse.middle < pulse.end


def test_two_wavelengths_marks_and_second_osa(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    view.track.boxes[0].click()
    view.track.boxes[2].click()
    f = view.follower
    assert [t.channel for t in f.trees] == [0, 2]
    assert view.track.text() == "1545 nm, 1555 nm"
    assert len(f.places()) == 2
    # the time at every dot counts from the drive pulse to the marked place
    texts = [
        d.text.rsplit("\n", 1)[0] for d in view.canvas.marker.dots if d.main and d.at is not None
    ]
    assert texts == [f"{x} nm\n{time_text(f.start_ns())}" for x in (1545, 1555)]
    view.track.boxes[1].click()
    assert len(f.places()) == 3
    assert {d.place for d in view.canvas.marker.dots if d.main} == {0, 1, 2}
    view.track.boxes[1].click()
    starts = []
    for i in range(3):
        view.track_mark.setCurrentIndex(i)
        starts.append(f.start_ns())
    assert starts == sorted(starts) and starts[2] - starts[0] > 1
    view.track_side.setCurrentIndex(0)
    assert all(len(t.trails) == 1 for t in f.trees)
    added = view.canvas.add("osa")
    view.canvas.connect_ports(("array1", "b"), (added.id, "a"))
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    view.plots.setCurrentWidget(view.osa_box)
    assert view.osa_choice.isVisible() and view.osa_choice.count() == 2
    view.osa_choice.setCurrentIndex(1)
    assert view.osa_choice.value() == added.id and view.osa_mean.listDataItems()


def test_resonances_of_the_gratings(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    box = view.resonances
    assert box.count() == 4 and box.currentText().startswith("1550 nm")
    box.setCurrentIndex(3)
    box.activated.emit(3)
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    assert 1e9 / view.result.period_ns == pytest.approx(
        1e9 / view.result.net.best_loop(1555.0).round_trip_ns
    )
    assert view.resonances.currentText().startswith("1555 nm")
    view._set_knob("frequency_hz", 9000.0)
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    assert view.resonances.currentIndex() == 0


def test_oscilloscope_shows_the_real_times(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    scope = view.scope
    view.plots.setCurrentWidget(scope)
    diode = next(iter(scope.titles))
    pulse = scope.pulse(diode)
    assert scope.pulse("").start_ns == pytest.approx(5.05, abs=0.2)  # 1 m of cable
    # same peak and time as the signal of the photodiode
    t, power = view.result.signal(diode, scope.shot)
    y = power.sum(axis=0)
    assert pulse.height == pytest.approx(1e3 * np.nanmax(y))
    assert pulse.peak_ns == pytest.approx(t[np.nanargmax(y)])
    # the next drive pulse is one period later
    period = view.result.period_ns
    x, y = scope.trace("", period - 50, period + 100)
    rising = x[np.argmax(y >= y.max() / 2)]
    assert rising == pytest.approx(period + 5.05, abs=0.3)
    assert np.all(np.diff(x) >= 0)
    # go to the pulse, change the scale, move by one division
    scope.jump.setCurrentIndex(scope.jump.findData(diode))
    scope._jumped(scope.jump.currentIndex())
    first, length = scope.window()
    assert first < pulse.start_ns < first + length
    scope.shift(1)
    assert scope.window()[0] == pytest.approx(first + length / 10)
    scope.scale.setCurrentIndex(scope.scale.findData(100.0))
    scope._scaled(scope.scale.currentIndex())
    assert scope.window()[1] == pytest.approx(1000.0)
    # zoomed out as far as possible, in every layout
    scope.scale.setCurrentIndex(scope.scale.count() - 1)
    scope._scaled(scope.scale.currentIndex())
    for i in range(scope.layout_choice.count()):
        scope.layout_choice.setCurrentIndex(i)
        assert len(scope.plot.listDataItems()) == 1 + len(scope.titles)
    scope.align.setChecked(True)
    scope.cursors.setChecked(True)
    assert "Δt" in scope.info.text()


def test_every_fiber_has_its_own_speed(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    canvas = view.canvas
    spool = next(p for p in view.bench.parts.values() if p.kind == "spool")
    before = view.result
    item = canvas.items_of[spool.id]
    menu = canvas.menu_for(item)
    sub = next(a.menu() for a in menu.actions() if a.text() == "Playback speed here")

    def pictures() -> int:
        """Pictures until the followed light has left the spool."""
        f = view.follower
        f.begin(0)
        count = 0
        trail = f.trees[0].trails[0]
        for _ in range(20000):
            leg, _share = trail.leg_at(trail.place_of(f.since))
            count += trail.route.hops[trail.legs[leg].hop].part_id == spool.id
            old = f.since
            f.step(1.0)
            if f.since < old:
                break
        return count

    view.track.choose(0)
    view.track_side.setCurrentIndex(0)
    usual = pictures()
    next(a for a in sub.actions() if a.text() == "1/4×").trigger()
    assert spool.tempo == 0.25
    assert pictures() == pytest.approx(4 * usual, rel=0.1)
    canvas.set_tempo([spool], 4.0)
    assert pictures() == pytest.approx(usual / 4, rel=0.25)
    assert view.result is before  # nothing is calculated again
    # without following: only while light is in the spool
    view.track.clear()
    period = view.result.period_ns
    middle = float(np.argmin(np.abs(view.times - period / 4)))
    assert view._next_place(middle, 1.0) == pytest.approx(middle + 4)
    canvas.set_tempo([spool], 0.1)
    assert view._next_place(middle, 1.0) == pytest.approx(middle + 0.1)
    assert view._next_place(0.0, 1.0) == pytest.approx(1.0)
    # it is saved, and a split line passes it on
    copy = Bench.from_dict(view.bench.to_dict())
    assert copy.parts[spool.id].tempo == 0.1
    add_reel(copy.parts[spool.id])
    reels = [p for p in split(copy, spool.id) if p.kind == "spool"]
    assert {p.tempo for p in reels} == {0.1}
    reels[0].tempo = 2.0
    assert join(copy, [p.id for p in reels]).tempo == 1.0


def test_followed_light_at_a_coupler_and_a_detector(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    canvas = view.canvas
    half, diode, osa = canvas.add("coupler"), canvas.add("photodiode"), canvas.add("osa")
    canvas.connect_ports(("array1", "b"), (half.id, "1"))
    canvas.connect_ports((half.id, "3"), (diode.id, "a"))
    canvas.connect_ports((half.id, "4"), (osa.id, "a"))
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    view.track.choose(1)
    f = view.follower
    first, second = (
        next(t for t in f.trees[0].trails if t.route.hops[-1].part_id == x)
        for x in (diode.id, osa.id)
    )
    # the light parts at the coupler: no dot behind it before the first one has arrived there
    whole, branch = sorted((first, second), key=lambda t: -len(t.legs))
    hop = next(i for i, h in enumerate(whole.route.hops) if h.part_id == half.id)
    leg = next(i for i, x in enumerate(whole.legs) if x.hop == hop and x.share_b > 0)
    assert branch.times[0] == pytest.approx(whole.times[leg], abs=1e-9)
    assert branch.point(0).x() == pytest.approx(whole.legs[leg].a.x())
    # the front of the pulse also moves in small steps, first to the coupler and then behind it
    f.begin(0)
    fronts = []
    for _ in range(20000):
        fronts.append(whole.place_of(f._front(f.trees[0], whole, f.since)))
        if fronts[-1] >= whole.length:
            break
        f.step(1.0)
    assert np.diff(fronts).max() < 1.05 * TRACK_PX
    # the pulse runs slowly over every photodiode, also while the followed dot is in the spool
    start, end = f._passing(f.trees[0], first)
    f.begin(0)
    inside = 0
    for _ in range(20000):
        old = f.since
        f.step(1.0)
        inside += start <= f.since <= end
        if f.since < old or f.since > end:
            break
    assert inside > 60
    # on the way to a detector the pulse is seen until its end
    view.track_to.setCurrentIndex(view.track_to.findData(diode.id))
    tree = f.trees[0]
    assert not tree.route.closed
    assert f._length() > tree.trails[0].times[-1] + tree.pulses[tree.route.start].width / 2
    f.since = f._length() - 0.1
    assert [x.part_id for x in f.places()] == [diode.id]


def test_connector_into_a_connection(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = make_view(qtbot, tmp_path, monkeypatch).canvas
    canvas.bench.connect(("coupler1", "3"), ("spool1", "a"))
    canvas.set_bench(canvas.bench)
    wire = next(w for w in canvas.wire_items if {w.a[0], w.b[0]} == {"coupler1", "spool1"})
    action = next(a for a in canvas.menu_for(wire).actions() if a.text() == "Insert a connector")
    action.trigger()
    plug = canvas.selected_part()
    assert plug.kind == "loss" and plug["loss_db"] == CONNECTOR_DB
    partner = canvas.bench.partner
    assert {partner[(plug.id, "a")], partner[(plug.id, "b")]} == {
        ("coupler1", "3"),
        ("spool1", "a"),
    }


def test_oscilloscope_on_the_bench(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    canvas = view.canvas
    diode = next(p for p in view.bench.parts.values() if p.kind == "photodiode")
    assert canvas.scope.isVisible()
    assert [x for x, _cable in canvas.scope.cables] == ["", diode.id]
    # a longer cable only delays the signal on the scope, not the pulse at the photodiode
    start, drive = view.scope.pulse(diode.id).start_ns, view.scope.pulse("").start_ns
    before = canvas.items_of[diode.id].trace[2]
    view._set_value(diode, "coax_m", float(diode["coax_m"]) + 10)
    view._set_knob("cable_m", 2.0)
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    assert view.scope.pulse(diode.id).start_ns - start == pytest.approx(50.54, abs=0.2)
    assert view.scope.pulse("").start_ns - drive == pytest.approx(5.05, abs=0.2)
    assert canvas.items_of[diode.id].trace[2] == pytest.approx(before, rel=1e-3)
    assert "50." in canvas.scope.cables[1][1].text or "55." in canvas.scope.cables[1][1].text
    # the signal is in the cable between both
    view.go_to(view.scope.pulse(diode.id).start_ns - 45)
    signal = canvas.scope.cables[1][1].signal
    assert signal[0] > 0.5 > signal[-1]
    canvas.scope.setPos(300, 500)
    assert Bench.from_dict(view.bench.to_dict()).scope_at == (300.0, 500.0)
    canvas._scene.clearSelection()
    canvas.scope.setSelected(True)
    assert view.plots.currentWidget() is view.scope
    # the marked way ends at the edge of a detector
    view.track.choose(0)
    item = canvas.items_of[diode.id]
    trail = next(t for t in view.follower.trees[0].trails if t.route.hops[-1].part_id == diode.id)
    assert abs(trail.legs[-1].b.x() - item.scenePos().x()) < 2


def test_models_and_osa_choice(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for (kind, name), d in DEVICES.items():  # every device fits its type
        part = Bench().add(kind, name=name, **d.values)
        assert {k: part.values[k] for k in d.values} == d.values
        assert d.link.startswith("https://") or not d.link
    view = make_view(qtbot, tmp_path, monkeypatch)
    coupler = next(p for p in view.bench.parts.values() if p.kind == "coupler")
    view.canvas.select(coupler.id)
    combo = view.model_choice
    index = combo.findData("Thorlabs TW1550R5A2 (50:50)")
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    assert coupler["ratio"] == 50 and coupler["loss_db"] == 0.15
    assert coupler.title == "Thorlabs TW1550R5A2 (50:50)"
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    assert "Data</a>" in view.model_info.text() and "by hand" not in view.model_info.text()
    view._set_value(coupler, "loss_db", 0.5)
    assert "by hand" in view.model_info.text()
    menu = view.canvas.menu_for(view.canvas.items_of[coupler.id])
    assert "Model" in [a.text() for a in menu.actions()]
    # the list, sorted by type and by maker
    tree = view.device_tree
    tops = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
    assert tops[0] == "BOA" and "Circulator" in tops
    view.device_order.setCurrentIndex(1)
    tops = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
    assert "Thorlabs" in tops and "BOA" not in tops
    count = len(view.bench.parts)
    view._device_clicked(tree.topLevelItem(tops.index("Thorlabs")).child(0))
    assert len(view.bench.parts) == count + 1
    # a fiber keeps its length
    line = view.bench.parts["spool1"]
    view.use_model(line, "Corning SMF-28 Ultra")
    assert line.length_m == pytest.approx(10000) and line["n_g"] == 1.4682
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    # an OSA shows the light of now or the average
    osa = next(p for p in view.bench.parts.values() if p.kind == "osa")
    item = view.canvas.items_of[osa.id]
    view.go_to(view.result.period_ns / 2)
    assert item.level_text == "now no light" and not item.picture
    menu = view.canvas.menu_for(item)
    next(a for a in menu.actions() if a.text().startswith("Show the average")).trigger()
    assert item.level_text.startswith("average") and item.picture
    assert Bench.from_dict(view.bench.to_dict()).parts[osa.id].average


def test_visits_and_fast_clock(result: Any) -> None:
    shot = result.shots - 1
    for kind in ("photodiode", "osa", "boa", "array", "spool", "mirror", "coupler", "fiber"):
        part = next(p for p in result.net.bench.parts.values() if p.kind == kind)
        found = visits(result, part.id, shot, -20.0)
        assert found, kind
        for v in found:
            assert -20 <= v.start_ns <= v.peak_ns <= v.end_ns <= -20 + result.period_ns
        slow = sum(v.end_ns - v.start_ns for v in found)
        assert slow < 0.05 * result.period_ns
        t, pictures = -20.0, 0
        while t < -20 + result.period_ns - 1e-6:
            t, _stop = next_moment(found, t, result.period_ns, 1.0, False)
            pictures += 1
        assert SLOW_PICTURES * len(found) <= pictures
        assert pictures < (SLOW_PICTURES + 2) * len(found) + 2 * FAST_PICTURES
        # with a pause at every peak
        t, stops = -20.0, []
        while t < -20 + result.period_ns - 1e-6:
            t, stop = next_moment(found, t, result.period_ns, 1.0, True)
            stops += [t] if stop else []
        assert stops == [v.peak_ns for v in found]


def test_focus_in_the_window(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    osa = next(p for p in view.bench.parts.values() if p.kind == "osa")
    item = view.canvas.items_of[osa.id]
    assert "Focus" in [a.text() for a in view.canvas.menu_for(item).actions()]
    view.restart()
    view.canvas.focus_chosen.emit(osa.id, "pause")
    assert view.focus.currentData() == osa.id and view.focus_mode.isVisible()
    view._stop_at = 2
    seen = []
    for _ in range(400):
        view.play.blockSignals(True)
        view.play.setChecked(True)
        view.play.blockSignals(False)
        view._advance()
        if not view.play.isChecked():
            seen.append((view.shot.value(), item.level_text))
            if len(seen) == 3:
                break
    assert [x[0] for x in seen] == [1, 2, 2]
    assert seen[0][1].endswith("dBm") and seen[1][1].endswith("dBm")
    # with a followed wavelength the dot has the same clock
    view.track.choose(1)
    view._advance()
    assert view.follower.active
    shot, t = view.shot.value() - 1, view._time()
    assert view.follower.exact[1:] == (shot, t)
    view.set_focus("", "")
    assert not view.canvas.focus and not view.focus_mode.isVisible()


def test_channels_cables_and_osa_beside(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    diode = next(p for p in view.bench.parts.values() if p.kind == "photodiode")
    osa = next(p for p in view.bench.parts.values() if p.kind == "osa")
    assert view.bench.generator["cable_m"] == diode["coax_m"] == 1.0
    view.plots.setCurrentWidget(view.scope)
    assert len(view.scope.plot.listDataItems()) == 2
    menu = view.canvas.scope_menu()
    next(a for a in menu.actions() if a.text() == "Drive pulse").trigger()
    assert view.scope.hidden == view.canvas.hidden_channels == {""}
    assert len(view.scope.plot.listDataItems()) == 1
    assert not view.scope.switches[""].isChecked()
    view.scope.switches[""].click()
    assert not view.scope.hidden and len(view.scope.plot.listDataItems()) == 2
    view.scope.beside.click()
    assert view.side_box.isVisible() and view.side_osa.currentData() == osa.id
    view.canvas.set_average(osa, True)
    assert view.side_mode.currentData() is True and view.side_plot.listDataItems()
    view.set_cables(3.0)
    assert view.bench.generator["cable_m"] == diode["coax_m"] == 3.0
    assert "3 m" in view.canvas.scope.cables[0][1].text
    qtbot.waitUntil(lambda: ready(view), timeout=20000)


def test_dot_follows_the_fibers_in_a_coupler(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    canvas, r = view.canvas, view.result
    osa = next(p for p in view.bench.parts.values() if p.kind == "osa")
    route = find_route(r, 1, osa.id)
    couplers = [i for i, h in enumerate(route.hops) if h.part_id.startswith("coupler")]
    assert len(couplers) >= 2
    legs = canvas.legs(route, 1)
    crossed = 0
    for i in couplers:
        inside = [x for x in legs if x.hop == i and x.share_b > 0]
        a, b = inside[0].a, inside[-1].b
        assert inside[0].share_a == 0 and inside[-1].share_b == pytest.approx(1)
        # first and last piece leave the ports straight
        assert inside[0].a.y() == pytest.approx(inside[0].b.y())
        assert inside[-1].a.y() == pytest.approx(inside[-1].b.y())
        assert all(p.a == q.b for q, p in pairwise(inside))
        crossed += abs(a.y() - b.y()) > 5
    assert crossed


def test_time_window_plays_both_ways(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    row, r = view.window_row, view.result
    row.on.setChecked(True)
    names = [row.start.itemText(i) for i in range(row.start.count())]
    row.start.setCurrentIndex(names.index("light back at BOA, port b"))
    row.place()
    back = return_time(r, "boa1", "b", view.shot.value() - 1)
    assert back is not None
    late = (row.begin + 0.05 * 50 - back) % r.period_ns
    assert min(late, r.period_ns - late) == pytest.approx(0, abs=1e-6)

    def now() -> float:
        return float((view.shot.value() - 1) * r.period_ns + view._time())

    assert now() == pytest.approx(row.begin)
    row.way = 1
    for _ in range(10):
        view._advance()
    assert now() == pytest.approx(row.begin + 10 * 50 / PICTURES)
    row.way = -1
    for _ in range(4):
        view._advance()
    assert now() == pytest.approx(row.begin + 6 * 50 / PICTURES)
    row.go(1.0)
    row.way = 1
    assert not row.step(1.0)
    row.rewind()
    assert now() == pytest.approx(row.begin)


def test_reflections_meet_the_main_pulse() -> None:
    b = template("linear", P)
    b.generator.update(harmonic=4, rounds=40)
    loss = next(
        p
        for p in b.parts.values()
        if p.kind == "loss" and ("spool1", "b") in (b.partner.get((p.id, x)) for x in "ab")
    )
    loss.values["return_db"] = 30.0
    r = run_bench(b, dt=0.2)
    route = find_route(r, 1)
    assert route is not None
    found = [x for x in meetings(r, 1, r.shots - 1, 1e-12) if x.origin == loss.id and x.part_id]
    assert found and found[0].thrown_back and found[0].part_id == "spool1"
    # it enters the spool when the outgoing pulse leaves it, the main pulse a little later
    hop = next(h for h in route.hops if h.part_id == "spool1")
    back = [h for h in route.hops if h.part_id == "spool1"][1]
    expected = (hop.end_ns - back.start_ns + r.period_ns / 2) % r.period_ns - r.period_ns / 2
    assert found[0].delay_ns == pytest.approx(expected, abs=0.5)
    assert found[0].overlap


def test_reflect_mode_shows_all_pulses(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    for p in view.bench.parts.values():
        if p.kind == "loss":
            p.values["return_db"] = 30.0
    view.bench.generator.update(harmonic=5)
    view._edited()
    qtbot.waitUntil(lambda: ready(view), timeout=20000)
    view.every.setChecked(True)
    f = view.follower
    assert f.active and f.every
    view._show_moment(view.shot.value() - 1, view.result.period_ns / 2)
    assert sum(d.main and d.at is not None for d in f.dots()) == 5
    assert f.overlaps and all(x.weak_w <= x.strong_w for x in f.overlaps)
    assert "Overlap" in view.moment.text() and "whole pulse" in view.moment.text()
    before = f.places()[0]
    assert before.whole_w >= before.peak_w
    view.shown.setCurrentIndex(1)
    assert any(d.text.split("\n")[1].endswith(("m", "km")) for d in f.dots() if d.main)
    view.plots.setCurrentWidget(view.reflections)
    assert view.reflections.rowCount() == len(view._meetings[1]) > 3
    for _ in range(5):
        view._advance()


def test_layers_snapshots_and_centres(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    view.plots.setCurrentWidget(view.pd_box)
    for i in range(view.pd_layers.count()):
        view.pd_layers.setCurrentIndex(i)
    view.pd_count.setCurrentIndex(2)
    t, power = view.result.signal("photodiode1", 0)
    assert lasing(view.result, ("photodiode1", "a"), 0) == [False] * 3
    assert wanted("lasing", [True, False]) == [True, False, False]
    assert t.size == power.shape[1]
    # snapshots stay after a restart
    view.plots.setCurrentWidget(view.osa_box)
    view._keep_osa()
    view._keep_osa()
    shots = view.snapshots
    assert len(shots.shots) == 2 and shots.shots[0].name != shots.shots[1].name
    shots.list.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert not shots.shots[0].shown
    stored = read_snapshots(tmp_path / "osa_snapshots.json")
    assert [x.shown for x in stored] == [False, True]
    shots.remove_selected()
    assert len(read_snapshots(tmp_path / "osa_snapshots.json")) == 1
    # a click on the fiber marks the centre of every pulse
    view.canvas.select("spool1")
    view.plots.setCurrentIndex(0)
    view._show_moment(view.shot.value() - 1, 5000.0)
    assert "first to last" in view.zoom_info.text()
    assert len(view._centres) == 6
    assert view.place_page.fiber.currentData() == "spool1"


def test_pulse_power_page_and_magnifier(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    r, shot = view.result, view.shot.value() - 1
    x = pulse_numbers(r, ("photodiode1", "a"), shot)
    _t, power = r.signal("photodiode1", shot)
    assert x is not None and x.peak_w == pytest.approx(np.nan_to_num(power).sum(axis=0).max())
    assert x.mean_w == pytest.approx(x.energy_j / (r.period_ns * 1e-9))
    assert 0 < x.width_ns < 60 and x.line_w <= x.peak_w
    items = view.canvas.items_of
    assert power_text(x.peak_w) in items["photodiode1"].level_text
    # behind the BOA towards the line there is more light than in front of it
    out = pulse_numbers(r, r.net.partner[inner_port(r, ("boa1", "b"))], shot)
    assert out is not None and items["boa1"].level_text == (
        f"b: {power_text(out.peak_w)}, {out.width_ns:.1f} ns, {energy_text(out.energy_j)}"
    )
    view.plots.setCurrentWidget(view.power_page)
    assert view.power_page.table.rowCount() > 15
    view.canvas.select("photodiode1")
    # the mouse rests on a part
    for part_id in ("photodiode1", "osa1", "spool1", "array1", "scope"):
        view.canvas._hover(view.canvas.place_of(part_id).center())
        qtbot.waitUntil(view.magnifier.isVisible, timeout=3000)
        assert view.magnifier.geometry().intersected(view.canvas.viewport().rect()).isValid()
        view._draw_moment()
    view.canvas._hover(None)
    assert not view.magnifier.isVisible()
    view.magnify.setChecked(False)
    view.canvas._hover(view.canvas.place_of("osa1").center())
    qtbot.wait(500)
    assert not view.magnifier.isVisible()


def test_flat_filter() -> None:
    b = template("ring_filter", P)
    f = next(p for p in b.parts.values() if p.kind == "filter")
    f.values.update(shape="flat", width_nm=0.5, wavelength_nm=1550.0, loss_db=0.0)
    net = Network(b)
    band = net.scatter(f, "a")[0][1]
    inside = np.abs(net.lam - 1550.0) <= 0.25
    lines = np.arange(net.lam.size) < net.n_lines
    assert np.all(band[lines & inside] == 1.0)
    # the bins together let 0.5 nm pass
    assert float((band * net.width)[~lines].sum()) == pytest.approx(0.5, abs=0.02)
    assert band.min() == pytest.approx(1e-5)


def test_scope_draws_live(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    scope = view.scope
    view.plots.setCurrentWidget(scope)
    pulse = scope.pulse("photodiode1")
    assert pulse is not None
    whole = [curve.xData.size for curve, _x, _y in scope._curves]
    scope.live.setChecked(True)
    view._show_moment(view.shot.value() - 1, pulse.start_ns)
    curve = scope._curves[1][0]
    assert curve.xData[-1] <= pulse.start_ns * 1e-9 and curve.yData.max() < 0.6
    view._show_moment(view.shot.value() - 1, pulse.peak_ns + 1.0)
    assert curve.yData.max() == pytest.approx(1.0, abs=0.01)
    scope.live.setChecked(False)
    assert [curve.xData.size for curve, _x, _y in scope._curves] == whole


def one_pulse(**line: Any) -> Bench:
    """One pulse from a source with a 1-nm line through a long fiber."""
    b = template("pulse", P)
    b.generator.update(pulse_ns=2.0, rise_ns=0.3, fall_ns=0.3)
    b.parts["source1"].values.update(width_nm=1.0)
    b.parts["spool1"].values.update(length=50.0, glass="own", dispersion=17.0, slope=0.0, **line)
    return b


def rms_ns(t: Any, power: Any) -> float:
    ok = np.isfinite(power)
    t, power = t[ok], power[ok]
    centre = (t * power).sum() / power.sum()
    return float(np.sqrt(((t - centre) ** 2 * power).sum() / power.sum()))


def test_dispersion_smears_a_line_like_a_gaussian() -> None:
    wide = run_bench(one_pulse(), dt=0.02)
    b = one_pulse()
    b.parts["spool1"].values["dispersion"] = 0.0
    narrow = run_bench(b, dt=0.02)
    before, after = (
        rms_ns(t, x[0]) for t, x in (r.signal("photodiode1", 0) for r in (narrow, wide))
    )
    # FWHM of the smearing = D·L·Δλ = 0.85 ns
    assert np.sqrt(after**2 - before**2) == pytest.approx(0.85 / 2.3548, rel=0.03)
    # the page "Along the fiber" shows the same width at the end of the fiber
    t, power, _energy = wide.at_place("spool1", "a", 0, 50e3)
    assert rms_ns(t, power[0]) == pytest.approx(after, rel=0.03)


def test_negative_dispersion_takes_the_smearing_back() -> None:
    b = one_pulse()
    back = b.add("spool", 700, 100, length=8.5, glass="own", dispersion=-100.0, slope=0.0)
    other = b.partner[("photodiode1", "a")]
    b.disconnect(("photodiode1", "a"))
    b.connect(other, (back.id, "a"))
    b.connect((back.id, "b"), ("photodiode1", "a"))
    way = next(w for w in Network(b).arrivals if w.target[0] == "photodiode1")
    assert abs(way.smear[0]) < 0.01


def test_kerr_warning_counts_the_power_in_the_fiber() -> None:
    def text(mw: float, **line: Any) -> str:
        b = one_pulse(**line)
        b.parts["source1"].values["power_mw"] = mw
        return kerr_warning(run_bench(b))

    assert text(9.5) == ""
    assert "20 mW" in text(20.0)
    b = one_pulse()
    b.parts["source1"].values["power_mw"] = 200.0
    b.parts["spool1"].values["length"] = 0.5  # too short for the Kerr effect
    assert kerr_warning(run_bench(b)) == ""


def test_kerr_warning_behind_a_grating_counts_only_the_reflected_light() -> None:
    b = Bench()
    b.generator.update(template("pulse", P).generator)
    source = b.add("source", 0, 0, power_mw=40.0)
    turn = b.add("circulator", 100, 0, loss_db=0.0)
    fbg = b.add("fbg", 200, 0, reflectivity=20.0)
    line = b.add("spool", 300, 0, length=25.0)
    diode = b.add("photodiode", 400, 0)
    b.connect((source.id, "b"), (turn.id, "1"))
    b.connect((turn.id, "2"), (fbg.id, "a"))
    b.connect((turn.id, "3"), (line.id, "a"))
    b.connect((line.id, "b"), (diode.id, "a"))
    assert kerr_warning(run_bench(b)) == ""  # 8 of 40 mW
    fbg.values["reflectivity"] = 50.0
    assert "20 mW" in kerr_warning(run_bench(b))


def test_kerr_warning_is_shown(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    assert kerr_warning(view.result)
    assert "Kerr effect" in view.notes.text()


def test_reflection_gives_a_second_resonance() -> None:
    b = template("linear", P)
    names = dict(reflectors(b))
    assert "BOA" in names["loss1"] and "Mirror" in names["loss1"]
    assert with_reflection(b, "loss1", 0.0).parts["loss1"].values["return_db"] == 0.0
    found = echoes(b, "loss1", 0.034)
    # the connector is 1 m in front of the mirror: there and back 9.8 ns
    way = 2 * float(b.parts["mirror1"]["length"]) * 1.468 / 0.299792458
    assert found[0].later_ns == pytest.approx(-way, abs=0.1)
    mirror = 10 * np.log10(P.mirror_reflectivity) - 2 * P.connector_db
    assert found[0].weaker_db == pytest.approx(14.7 + mirror, abs=0.3)
    loop = Network(b).best_loop(1550.0)
    assert loop is not None
    assert found[0].frequency_hz[1] == pytest.approx(1e9 / (loop.round_trip_ns - way), rel=1e-6)


def test_reflection_takes_light_from_the_way() -> None:
    net = Network(with_reflection(template("linear", P), "loss1", 0.5))
    part = net.bench.parts["loss1"]
    assert net._passed(part, "a")[0][1][0] == pytest.approx(0.5)
    part.values["return_db"] = 45.0  # already contained in the loss
    assert net._passed(part, "a")[0][1][0] == pytest.approx(10**-0.03)


def test_reflection_behind_the_line_lets_all_light_circulate() -> None:
    b = template("linear", P)
    assert not Network(b).broad
    assert Network(with_reflection(b, "loss5", 0.1)).broad
    assert not Network(with_reflection(b, "loss1", 0.1)).broad  # no partner on the other side


def test_changes_between_two_scans() -> None:
    f = np.arange(5.0)

    def scan(best: list[int]) -> Scan:
        power = np.full((5, 3), 1e-9)
        power[np.arange(5), best] = 1e-5
        zero = np.zeros((5, 1))
        return Scan("osa1", f, np.array([1545.0, 1550.0]), power, f, f[:1], zero, [], [])

    assert changes(scan([0] * 5), scan([0] * 5)) == []
    found = changes(scan([0, 0, 0, 1, 1]), scan([0, 1, 1, 1, 1]))
    assert len(found) == 1 and (found[0].first_hz, found[0].last_hz) == (1.0, 2.0)
    assert (found[0].before_nm, found[0].after_nm) == (1545.0, 1550.0)
    assert found[0].stronger_db == pytest.approx(40.0)


def test_reflection_test_on_the_page(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = make_view(qtbot, tmp_path, monkeypatch)
    page = view.measure
    menu = view.canvas.menu_for(view.canvas.items_of["loss1"])
    next(a for a in menu.actions() if a.text().startswith("Test its")).trigger()
    assert view.plots.currentWidget() is page and page.mirror.currentData() == "loss1"
    assert page.share_db.text() == "= 14.7 dB return loss"
    page.points.setValue(7)
    page.rounds.setValue(3)
    page.run()
    qtbot.waitUntil(lambda: not page.running, timeout=30000)
    assert page.without is not None and page.scan.frequency_hz.size == 7
    assert "9.8 ns earlier" in page.verdict.text() and page.verdict.isVisible()
    assert view.bench.parts["loss1"].values["return_db"] == 0.0
    page.mirror.setCurrentIndex(0)
    page.run()
    qtbot.waitUntil(lambda: not page.running, timeout=30000)
    assert page.without is None and not page.verdict.isVisible()
