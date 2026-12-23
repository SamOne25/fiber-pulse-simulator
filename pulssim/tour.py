"""Guide that points at the parts of the window, shown at the first start."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

__all__ = ["Step", "Tour", "is_wanted", "remember"]

log = logging.getLogger(__name__)


class Step(NamedTuple):
    """One page of the guide."""

    title: str
    text: str
    show: Callable[[], object]
    """Opens the tabs in which the widgets are visible."""
    targets: Callable[[], Sequence[QWidget]]
    """Widgets that are framed together."""


def is_wanted(path: Path) -> bool:
    """Whether the guide shall open at the start (yes until it was switched off)."""
    try:
        return bool(json.loads(path.read_text(encoding="utf-8")).get("show", True))
    except FileNotFoundError:
        return True
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("%s cannot be read: %s", path.name, exc)
        return True


def remember(path: Path, show: bool) -> None:
    """Store whether the guide opens at the next start."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"show": show}), encoding="utf-8")
    except OSError as exc:
        log.warning("%s cannot be written: %s", path.name, exc)


class Tour(QWidget):
    """Dark layer over the window with a light place for the explained widgets.

    Args:
        window: Window that is covered.
        steps: Pages of the guide.
    """

    closed = Signal(bool)
    """The guide was closed; ``True`` = show it again at the next start."""

    def __init__(self, window: QWidget, steps: Sequence[Step]) -> None:
        """Create the guide and show its first page."""
        super().__init__(window)
        self.steps, self.index = list(steps), 0
        self._hole = QRect()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.card = QFrame(self)
        self.card.setObjectName("card")
        self.card.setStyleSheet(
            "#card { background: palette(window); border: 1px solid #888888; border-radius: 6px; }"
        )
        self.card.setFixedWidth(400)
        self.title, self.text, self.count = QLabel(), QLabel(), QLabel()
        self.title.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.text.setWordWrap(True)
        self.never = QCheckBox("Do not show again at the start")
        self.never.setChecked(True)
        self.skip = QPushButton("Skip")
        self.back = QPushButton("Back")
        self.next = QPushButton("Next")
        self.next.setDefault(True)
        self.skip.clicked.connect(self.finish)
        self.back.clicked.connect(lambda: self.go(self.index - 1))
        self.next.clicked.connect(lambda: self.go(self.index + 1))
        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        head.addWidget(self.count)
        row = QHBoxLayout()
        row.addWidget(self.skip)
        row.addStretch(1)
        row.addWidget(self.back)
        row.addWidget(self.next)
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(10)
        lay.addLayout(head)
        lay.addWidget(self.text)
        lay.addWidget(self.never)
        lay.addLayout(row)
        window.installEventFilter(self)
        self.setGeometry(window.rect())
        self.show()
        self.raise_()
        self.setFocus()
        self.go(0)

    def go(self, index: int) -> None:
        """Show a page; behind the last one the guide ends."""
        if index >= len(self.steps):
            self.finish()
            return
        self.index = max(index, 0)
        step = self.steps[self.index]
        step.show()
        self.title.setText(step.title)
        self.text.setText(step.text)
        self.count.setText(f"{self.index + 1} / {len(self.steps)}")
        self.back.setEnabled(self.index > 0)
        self.next.setText("Done" if self.index == len(self.steps) - 1 else "Next")
        self._place()

    def finish(self) -> None:
        """Close the guide."""
        self.parentWidget().removeEventFilter(self)
        self.hide()
        self.closed.emit(not self.never.isChecked())
        self.deleteLater()

    def _place(self) -> None:
        """Find the widgets of the page and put the card where it covers them least."""
        window = self.parentWidget()
        hole = QRect()
        for w in self.steps[self.index].targets():
            if w.isVisible():
                hole = hole.united(QRect(w.mapTo(window, QPoint(0, 0)), w.size()))
        self._hole = hole.adjusted(-5, -5, 5, 5).intersected(self.rect()) if hole else hole
        self.card.adjustSize()
        width = self.card.width()
        height = max(self.card.heightForWidth(width), self.card.sizeHint().height())
        self.card.resize(width, height)
        h, gap = self._hole, 14
        middle = self.rect().center() - QPoint(width // 2, height // 2)
        spots = [middle]
        if h:
            spots = [
                QPoint(h.left(), h.bottom() + gap),
                QPoint(h.right() + gap, h.top()),
                QPoint(h.left(), h.top() - gap - height),
                QPoint(h.left() - gap - width, h.top()),
                middle,
            ]
        best, least = middle, None
        for spot in spots:
            x = max(min(spot.x(), self.width() - width - 8), 8)
            y = max(min(spot.y(), self.height() - height - 8), 8)
            over = QRect(x, y, width, height).intersected(h)
            size = over.width() * over.height() if over.isValid() else 0
            if least is None or size < least:
                best, least = QPoint(x, y), size
        self.card.move(best)
        self.update()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # Qt API
        """Follow the size of the window."""
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(self.parentWidget().rect())
            self._place()
        return super().eventFilter(watched, event)

    def paintEvent(self, _event: QPaintEvent) -> None:  # Qt API
        """Darken everything except the explained widgets."""
        q = QPainter(self)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = QPainterPath()
        dark.addRect(QRectF(self.rect()))
        if self._hole:
            hole = QPainterPath()
            hole.addRoundedRect(QRectF(self._hole), 6, 6)
            dark = dark.subtracted(hole)
        q.fillPath(dark, QColor(0, 0, 0, 130))
        if self._hole:
            q.setPen(QPen(QColor("#ff9d3c"), 2.5))
            q.drawRoundedRect(QRectF(self._hole), 6, 6)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # Qt API
        """Arrow keys and Enter turn the pages, Escape skips."""
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.finish()
        elif key in (Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.go(self.index + 1)
        elif key == Qt.Key.Key_Left:
            self.go(self.index - 1)
        else:
            super().keyPressEvent(event)
