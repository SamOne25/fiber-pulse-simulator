"""The main window with the construction kit and the guide."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices, QShowEvent
from PySide6.QtWidgets import (
    QMainWindow,
    QMenu,
    QTabWidget,
    QToolButton,
    QWidget,
)

from pulssim.kit import KitView
from pulssim.tour import Step, Tour, is_wanted, remember
from pulssim.widgets import (
    set_tip,
)

__all__ = ["MainWindow"]

log = logging.getLogger(__name__)

WEBSITE = "https://github.com/SamOne25/fiber-pulse-simulator"
LAB_VIEW = Path(__file__).with_name("lab_view.py")
"""Optional older page, only on the computer of the author."""


def _lab_view(path: Path | None) -> Any:
    """Page with a fixed setup, if this computer has one (``lab_view.py`` is not published)."""
    try:
        from pulssim.lab_view import SimulationView
    except ModuleNotFoundError:
        log.warning("There is no lab_view.py, only the construction kit is shown")
        return None
    return SimulationView(path)


class MainWindow(QMainWindow):
    """Window of the program; stores the parameters when it is closed.

    Args:
        path: File in the folder for the settings; the bench is stored as ``kit.json`` beside it.
        lab: Show the page of the optional module ``lab_view`` beside the construction kit.
    """

    def __init__(self, path: Path | None = None, lab: bool = False) -> None:
        """Create the window with the setup stored beside ``path``."""
        super().__init__()
        self.setWindowTitle("Fiber Pulse Simulator (beta)")
        self.view = _lab_view(path) if lab else None
        self.kit = KitView(
            path.with_name("kit.json") if path else None, self.view.params if self.view else None
        )
        self._path = path
        self.pages: QTabWidget | None = None
        self.help = help_ = QToolButton()
        help_.setText("Help")
        help_.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        set_tip(help_, "help")
        self.help_menu = QMenu(help_)
        self.help_menu.addAction("Guide", self.start_tour)
        if LAB_VIEW.exists():
            self.help_menu.addAction("Fixed setup (older page)", self.show_lab)
        self.help_menu.addSeparator()
        self.help_menu.addAction(
            "Report a problem", lambda: QDesktopServices.openUrl(QUrl(f"{WEBSITE}/issues"))
        )
        self.help_menu.addAction("Website", lambda: QDesktopServices.openUrl(QUrl(WEBSITE)))
        help_.setMenu(self.help_menu)
        # far away from Play, so that it is not hit by accident
        self.kit.plots.setCornerWidget(help_)
        self.setCentralWidget(self.kit)
        if self.view is not None:
            self._add_lab()
        self.tour: Tour | None = None
        self._tour_file = path.with_name("guide.json") if path else None
        self._first = True

    def show_lab(self) -> None:
        """Open the older page with a fixed setup beside the construction kit."""
        if self.view is None:
            self.view = _lab_view(self._path)
            if self.view is None:
                return
            self._add_lab()
        assert self.pages is not None
        self.pages.setCurrentWidget(self.view)

    def _add_lab(self) -> None:
        self.takeCentralWidget()
        self.pages = QTabWidget()
        self.pages.addTab(self.kit, "Construction kit")
        self.pages.addTab(self.view, "Fixed setup")
        self.setCentralWidget(self.pages)
        self.kit.show()

    def showEvent(self, event: QShowEvent) -> None:  # Qt API
        """Open the guide at the first start."""
        super().showEvent(event)
        if self._first and self._tour_file is not None and is_wanted(self._tour_file):
            QTimer.singleShot(300, self.start_tour)
        self._first = False

    def start_tour(self) -> None:
        """Show the guide through the window."""
        if self.pages is not None:
            self.pages.setCurrentWidget(self.kit)
        if self.tour is not None or not self.kit.isVisible():
            return
        kit = self.kit
        before = (kit.left_tabs, kit.plots)
        self._opened = [(tabs, tabs.currentIndex()) for tabs in before]
        self.tour = Tour(self, self._tour_steps())
        self.tour.closed.connect(self._tour_closed)

    def _tour_closed(self, again: bool) -> None:
        """Go back to the pages from before the guide."""
        self.tour = None
        for tabs, index in self._opened:
            tabs.setCurrentIndex(index)
        if self._tour_file is not None:
            remember(self._tour_file, again)

    def _tour_steps(self) -> list[Step]:
        kit = self.kit

        def in_kit(left: int = 1, page: QWidget | None = None) -> None:
            kit.left_tabs.setCurrentIndex(left)
            if page is not None:
                kit.plots.setCurrentWidget(page)

        return [
            Step(
                "Start from a template",
                "Open a finished setup here. Setups that you save with Save as ... appear in the "
                "same list.",
                in_kit,
                lambda: [kit.templates],
            ),
            Step(
                "Add parts",
                "A click puts a part on the bench. Known devices and the parts that you saved are below.",
                in_kit,
                lambda: [kit.palette_box, kit.own_box],
            ),
            Step(
                "The bench",
                "Drag from port to port to connect parts. Drag the background to move the view, "
                "zoom with the mouse wheel, and select several parts by dragging with Shift. Rest "
                "the mouse on a port to see the power there, or on a part to see its loss.",
                in_kit,
                lambda: [kit.canvas],
            ),
            Step(
                "Values of a part",
                "Click a part on the bench to change its length, loss, temperature and more here.",
                in_kit,
                lambda: [kit.values_area],
            ),
            Step(
                "Function generator",
                "Click the generator on the bench, or this tab, to set the pulse, the BOA current, the "
                "frequency and the room temperature.",
                lambda: in_kit(0),
                lambda: [kit.left_tabs],
            ),
            Step(
                "Watch the pulses",
                "Play runs from pulse to pulse, below 1× in slow motion. Reset goes back to the "
                "first pulse, which is only ASE. Until steady runs until the spectrum no longer changes.",
                in_kit,
                lambda: [kit.play, kit.speed, kit.reset, kit.until, kit.slider, kit.shot],
            ),
            Step(
                "Follow one wavelength",
                "Choose a wavelength here and press Play. A dot then runs its way through the whole "
                "setup, and the line beside it says where it is and how strong.",
                in_kit,
                lambda: [kit.track, kit.track_to],
            ),
            Step(
                "Look closer",
                "Reflect mode shows all pulses and reflections that are on the way at the same time. "
                "Time window plays a few nanoseconds slowly, forwards and backwards. Magnifier shows the "
                "part under the mouse large and with axes.",
                in_kit,
                lambda: [kit.every, kit.shown, kit.magnify, kit.window_row],
            ),
            Step(
                "Results",
                "Every page shows something else: the selected part, photodiodes with one or "
                "several pulses, all of them on one oscilloscope, OSA, any place along a fiber, fiber "
                "loss, build-up and round trips. Pulse power lists peak power, duration and energy "
                "of the pulse at every connection.",
                lambda: in_kit(1, kit.pd_box),
                lambda: [kit.plots],
            ),
            Step(
                "Frequency scan",
                "Simulate measurement sweeps the drive frequency and shows the resonance of every "
                "grating. Press Start scan.",
                lambda: in_kit(1, kit.measure),
                lambda: [kit.plots],
            ),
            Step(
                "That is all",
                "Rest the mouse on a field to see what it means. The menu Help opens the guide again. "
                "This is a beta version without nonlinear effects in the fiber: please report "
                "errors with Help, Report a problem.",
                in_kit,
                lambda: [self.help],
            ),
        ]

    def closeEvent(self, event: QCloseEvent) -> None:  # Qt API
        """Store the parameters."""
        if self.view is not None:
            self.view.save()
        self.kit.save()
        super().closeEvent(event)
