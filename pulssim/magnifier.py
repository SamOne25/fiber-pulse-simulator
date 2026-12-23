"""Magnifier: a large picture of the part under the mouse, with axes, that keeps running."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from pulssim.widgets import Lanes, make_plot

__all__ = ["Magnifier"]

SIZE = QSize(500, 300)
GAP = 14


class Magnifier(QFrame):
    """Frame over the bench; the mouse goes through it.

    Args:
        parent: Widget over which it lies.
    """

    def __init__(self, parent: QWidget) -> None:
        """Create the hidden frame with a normal plot and one with a lane per wavelength."""
        super().__init__(parent)
        self.setObjectName("magnifier")
        self.setStyleSheet("#magnifier { background: palette(window); border: 2px solid #d55e00; }")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.title = QLabel("")
        self.title.setStyleSheet("font-weight: bold;")
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.plot: Any = make_plot("", "")
        self.plot.addLegend(offset=(-5, 5))
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.lanes = Lanes("", "Distance from port a [m]")
        self.lanes.plot.getAxis("bottom").enableAutoSIPrefix(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        for w in (self.title, self.plot, self.lanes.plot, self.info):
            lay.addWidget(w, 1 if w in (self.plot, self.lanes.plot) else 0)
        self.hide()

    def open(self, title: str, lanes: bool, beside: QRect) -> None:
        """Show the frame beside a part, inside the parent.

        Args:
            title: Name of the part.
            lanes: Use the plot with lanes.
            beside: Place of the part in the parent.
        """
        self.title.setText(title)
        self.plot.setVisible(not lanes)
        self.lanes.plot.setVisible(lanes)
        area = self.parentWidget().rect()
        size = SIZE.boundedTo(area.size() - QSize(8, 8))
        self.resize(size)
        x = beside.center().x() - size.width() // 2
        x = min(max(x, 4), area.width() - size.width() - 4)
        y = beside.bottom() + GAP
        if y + size.height() > area.height():
            y = beside.top() - GAP - size.height()
        if y < 0:  # no room above or below: to the side with more room
            left = beside.left() > area.width() - beside.right()
            x = beside.left() - GAP - size.width() if left else beside.right() + GAP
            x = min(max(x, 4), area.width() - size.width() - 4)
            y = max((area.height() - size.height()) // 2, 4)
        self.move(QPoint(x, y))
        self.show()
        self.raise_()
