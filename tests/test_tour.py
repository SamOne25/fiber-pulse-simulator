"""Guide through the window."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pulssim.tour import is_wanted


@pytest.fixture
def window(qtbot: Any, tmp_path: Path) -> Any:
    from pulssim.window import MainWindow

    w = MainWindow(tmp_path / "simulation.json")
    qtbot.addWidget(w)
    w.resize(1400, 850)
    w.show()
    qtbot.waitUntil(lambda: w.tour is not None, timeout=20000)
    return w


def test_every_page_frames_something(window: Any) -> None:
    tour, pages = window.tour, len(window.tour.steps)
    for i in range(pages):
        assert tour.index == i and tour._hole.isValid(), tour.title.text()
        assert tour.rect().contains(tour.card.geometry())
        tour.next.click()
    assert window.tour is None
    assert window.centralWidget() is window.kit


def test_skip_and_do_not_show_again(window: Any, tmp_path: Path) -> None:
    file = tmp_path / "guide.json"
    assert is_wanted(file)
    window.tour.never.setChecked(False)
    window.tour.skip.click()
    assert window.tour is None and is_wanted(file)
    window.start_tour()
    window.tour.never.setChecked(True)
    window.tour.skip.click()
    assert not is_wanted(file)


def test_help_is_away_from_play(window: Any) -> None:
    window.tour.skip.click()
    corner = window.help
    assert corner.isVisible() and window.help_menu.actions()[0].text() == "Guide"
    play = window.kit.play
    away = corner.mapTo(window, corner.rect().center()) - play.mapTo(window, play.rect().center())
    assert away.manhattanLength() > 400
    window.help_menu.actions()[0].trigger()
    assert window.tour is not None
