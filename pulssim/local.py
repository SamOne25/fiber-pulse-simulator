"""Values of the own lab, kept out of the program code.

``local_setup.json`` in the program folder is read if it exists; it is listed in ``.gitignore``.
Without it the program starts with general values. Example::

    {
      "params": {"wavelengths_nm": [1545, 1550, 1555], "line_km": 25.0},
      "lines": [["25 km", 25.0, 1, 0.0, "one reel"]]
    }

``params`` are fields of :class:`pulssim.model.SimParams`. ``lines`` are the buttons for the long
fiber: name, length [km], parts, loss between the parts [dB], where the length comes from.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from pulssim.model import SimParams

__all__ = [
    "PATH",
    "SETUPS",
    "LocalSetup",
    "local_setup",
    "own_parts",
    "own_setups",
    "read_setup",
    "write_parts",
]

log = logging.getLogger(__name__)

PATH = Path(__file__).resolve().parent.parent / "local_setup.json"
SETUPS = PATH.with_name("my_setups")
"""Own setups of the construction kit; every file is offered as a template (not published)."""
PARTS = PATH.with_name("my_parts.json")
"""Own parts of the construction kit: name → kind, values, flipped, size (not published)."""
Line = tuple[str, float, int, float, str]
LINES: tuple[Line, ...] = (
    ("1 km", 1.0, 1, 0.0, "example"),
    ("10 km", 10.0, 1, 0.0, "example"),
    ("25 km", 25.0, 1, 0.0, "example"),
    ("50 km", 50.0, 2, 0.3, "example"),
)


@dataclass(frozen=True)
class LocalSetup:
    """Start values of the setup and buttons for the long fiber."""

    params: SimParams
    lines: tuple[Line, ...] = LINES


def read_setup(path: Path) -> LocalSetup:
    """Read the file; general values if it is missing or not valid."""
    if not path.exists():
        return LocalSetup(SimParams())
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        params = SimParams.from_dict(dict(data.get("params") or {}))
        lines = tuple(
            (str(n), float(km), int(parts), float(loss), str(source))
            for n, km, parts, loss, source in data.get("lines") or LINES
        )
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        log.warning("%s cannot be read, general values are used: %s", path.name, exc)
        return LocalSetup(SimParams())
    return LocalSetup(params, lines)


def own_setups() -> list[Path]:
    """Files with own setups, sorted by name."""
    return sorted(SETUPS.glob("*.json")) if SETUPS.is_dir() else []


def own_parts() -> dict[str, dict[str, Any]]:
    """Saved parts that fit to this version of the program."""
    from pulssim.bench import KINDS, checked

    try:
        data = json.loads(PARTS.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("%s cannot be read: %s", PARTS.name, exc)
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name, d in data.items() if isinstance(data, dict) else ():
        try:
            width, height = d.get("size") or (0, 0)
            out[str(name)] = {
                "kind": str(d["kind"]),
                "values": checked(KINDS[d["kind"]].params, dict(d["values"])),
                "flipped": bool(d.get("flipped", False)),
                "size": (float(width), float(height)),
            }
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            log.warning("Own part %s is left out: %s", name, exc)
    return out


def write_parts(parts: dict[str, dict[str, Any]]) -> None:
    """Save the own parts.

    Raises:
        OSError: If the file cannot be written.
    """
    text = json.dumps(parts, indent=1, ensure_ascii=False)
    new = PARTS.with_suffix(".tmp")
    new.write_text(text, encoding="utf-8")
    new.replace(PARTS)


@lru_cache(maxsize=1)
def local_setup() -> LocalSetup:
    """The setup of this computer (read once)."""
    return read_setup(PATH)
