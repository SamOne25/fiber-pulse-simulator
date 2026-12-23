"""Reading of OTDR measurements (made-up traces only)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from pulssim.bench import Network, Part, sections_text, template
from pulssim.model import C0, SimParams
from pulssim.otdr import read_otdr

N_G = 1.4682
STEP = 0.005  # km
PIECES = ((10.0, 0.19, 0.4), (15.0, 0.20, 0.9), (12.0, 0.18, 0.0))
LENGTH = sum(p[0] for p in PIECES)
LOSS = sum(a * b + c for a, b, c in PIECES)


def trace() -> tuple[np.ndarray, np.ndarray]:
    """Three reels with joints, a reflection at the end and noise behind it."""
    rng = np.random.default_rng(1)
    km = np.arange(12000) * STEP
    level = np.full(km.size, -20.0)
    start = 0.0
    for length, slope, end in PIECES:
        level -= slope * np.clip(km - start, 0, length)
        start += length
        level -= end * (km >= start)
    level[km < 0.3] += 3.0  # dead zone
    level += rng.normal(0, 0.01, km.size)
    behind = km > LENGTH
    level[behind] = -55 + rng.normal(0, 2, int(behind.sum()))
    level[(km > LENGTH) & (km < LENGTH + 0.1)] = -10.0
    return km, level


def sor(version: int, table: bool = True) -> bytes:
    """A small Telcordia file."""
    km, level = trace()
    unit = 1e-10 * C0 / N_G * 1e-3
    fixed = struct.pack("<I2sHi", 0, b"mt", 15500, 0) + (b"\0" * 4 if version == 2 else b"")
    spacing = round(STEP / unit * 1e4)
    fixed += struct.pack("<HHIII", 1, 1000, spacing, km.size, round(N_G * 1e5)) + b"\0" * 30
    raw = np.round(-level * 1000).astype("<u2").tobytes()
    points = struct.pack("<IHIH", km.size, 1, km.size, 1000) + raw
    blocks = {"FxdParams": fixed, "DataPts": points}
    if table:
        events, place = struct.pack("<H", len(PIECES)), 0.0
        for i, (length, slope, end) in enumerate(PIECES):
            place += length
            code = b"1E9999LS" if i == len(PIECES) - 1 else b"0F9999LS"
            values = (i + 1, round(place / unit), round(slope * 1e3), round(end * 1e3), 0)
            events += struct.pack("<HIhhi", *values) + code
            events += (b"\0" * 20 if version == 2 else b"") + b" \0"
        blocks["KeyEvents"] = events
    if version == 2:
        blocks = {k: k.encode() + b"\0" + v for k, v in blocks.items()}
    entries = b"".join(
        k.encode() + b"\0" + struct.pack("<HI", 200, len(v)) for k, v in blocks.items()
    )
    head = b"Map\0" if version == 2 else b""
    size = len(head) + 8 + len(entries)
    return (
        head + struct.pack("<HIH", 200, size, len(blocks) + 1) + entries + b"".join(blocks.values())
    )


@pytest.mark.parametrize("version", [1, 2])
def test_event_table(tmp_path: Path, version: int) -> None:
    path = tmp_path / "x.SOR"
    path.write_bytes(sor(version))
    r = read_otdr(path)
    assert r.from_table and r.wavelength_nm == 1550 and r.n_g == pytest.approx(N_G)
    assert [s.km for s in r.sections] == pytest.approx([p[0] for p in PIECES], abs=1e-3)
    assert r.loss_db == pytest.approx(LOSS, abs=1e-2)
    assert r.km[-1] == pytest.approx(60, abs=0.01)


def test_steps_from_the_trace(tmp_path: Path) -> None:
    path = tmp_path / "x.sor"
    path.write_bytes(sor(2, table=False))
    r = read_otdr(path)
    assert not r.from_table
    check(r.sections)


def check(sections: tuple) -> None:
    assert [s.km for s in sections] == pytest.approx([p[0] for p in PIECES], abs=0.15)
    assert [s.db_km for s in sections] == pytest.approx([p[1] for p in PIECES], abs=0.003)
    assert [s.end_db for s in sections] == pytest.approx([p[2] for p in PIECES], abs=0.05)


@pytest.mark.parametrize("style", ["german", "english", "metres", "loss"])
def test_text_files(tmp_path: Path, style: str) -> None:
    km, level = trace()
    rows = [f"{a:.4f};{b:.3f}".replace(".", ",") for a, b in zip(km, level, strict=True)]
    text = "Entfernung [km];Pegel [dB]\n" + "\n".join(rows)
    if style == "english":
        text = "No,Distance (km),Level (dB)\n" + "\n".join(
            f"{i},{a:.4f},{b:.3f}" for i, (a, b) in enumerate(zip(km, level, strict=True))
        )
    if style == "metres":
        text = "\n".join(f"{a * 1000:.1f}\t{b:.3f}" for a, b in zip(km, level, strict=True))
    if style == "loss":
        text = "\n".join(f"{a:.4f} {-b:.3f}" for a, b in zip(km, level, strict=True))
    path = tmp_path / "x.csv"
    path.write_text(text, encoding="utf-8")
    check(read_otdr(path).sections)


def test_wrong_files(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("hello\n1;2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="two columns"):
        read_otdr(path)
    path = tmp_path / "x.sor"
    for data in (b"", b"nothing", sor(2)[:200]):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            read_otdr(path)


def test_spool_with_measured_sections(tmp_path: Path) -> None:
    """The travel time stays, and the loss counts in the round trip."""
    path = tmp_path / "x.sor"
    path.write_bytes(sor(2))
    r = read_otdr(path)
    b = template("linear", SimParams(line_km=LENGTH, segments=1, splice_db=0.0))
    before = Network(b).best_loop(1550.0)
    spool: Part = b.parts["spool1"]
    spool.values["sections"] = sections_text(r, spool["n_g"])
    after = Network(b).best_loop(1550.0)
    assert spool.length_m * spool["n_g"] == pytest.approx(LENGTH * 1e3 * N_G, rel=1e-4)
    assert before is not None and after is not None
    extra = 2 * (LOSS - LENGTH * 0.2)
    assert after.loss_db - before.loss_db == pytest.approx(extra, abs=0.03)
    spool.values["sections"] = "nonsense"
    with pytest.raises(ValueError, match="sections"):
        Network(b)
