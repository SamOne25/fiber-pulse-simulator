"""Long fibers from several reels: one part on the bench with connectors between the reels.

A spool with measured sections *is* such a group: every section is a reel, the loss at its end is
the connector to the next one. The functions here build these sections from single parts and back.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Sequence
from dataclasses import replace

from pulssim.bench import GLASS_KEYS, Bench, Part, Port, Section

__all__ = ["CONNECTOR_DB", "add_reel", "join", "reels_of", "reels_text", "split"]

CONNECTOR_DB = 0.3
"""Assumed loss of a connector that is added automatically."""
_OTHER = {"a": "b", "b": "a"}


def reels_text(reels: Sequence[Section]) -> str:
    """Text for the value ``sections`` of a spool."""
    texts = []
    for r in reels:
        end = f" + {r.end_db:.6g}" if r.end_db else ""
        texts.append(f"{r.km:.8g} x {r.db_km:.6g}{end}")
    return "; ".join(texts)


def reels_of(part: Part) -> list[Section]:
    """Reels of a spool, also if it is described by its length and number of parts."""
    if part.sections:
        return list(part.sections)
    n = int(part["parts"]) if part.kind == "spool" else 1
    joint = float(part["splice_db"]) if n > 1 else 0.0
    km = part.length_m * 1e-3 / n
    return [
        Section(km, float(part["attenuation_db_km"]), joint if i < n - 1 else 0.0) for i in range(n)
    ]


def add_reel(part: Part, km: float = 12.5) -> None:
    """Put another reel at the end of a spool, with a connector in front of it."""
    reels = reels_of(part)
    reels[-1] = replace(reels[-1], end_db=reels[-1].end_db or CONNECTOR_DB)
    reels.append(Section(km, float(part["attenuation_db_km"]), 0.0))
    part.values["sections"] = reels_text(reels)


def join(bench: Bench, ids: Collection[str]) -> Part:
    """Replace connected fibers (and the connectors between them) by one spool.

    Fibers that are plugged together without a connector get one.

    Raises:
        ValueError: If the parts are not one line of fibers.
    """
    chosen = {i: bench.parts[i] for i in ids}
    fibers = [p for p in chosen.values() if p.kind in ("spool", "fiber")]
    if len(fibers) < 2 or any(p.kind not in ("spool", "fiber", "loss") for p in chosen.values()):
        raise ValueError("Select two or more fibers in a line, with or without their connectors")
    if (
        len(
            {
                tuple(p[k] for k in (*GLASS_KEYS, "extra_k") if k != "attenuation_db_km")
                for p in fibers
            }
        )
        > 1
    ):
        raise ValueError("Only fibers of the same type and temperature can become one line")
    partner = bench.partner
    # connectors between two chosen fibers belong to the line, even if they were not selected
    for p in bench.parts.values():
        ends = [partner.get((p.id, side)) for side in "ab"]
        if p.kind == "loss" and all(e is not None and e[0] in chosen for e in ends):
            chosen[p.id] = p
    start = _first(chosen, partner)
    order: list[tuple[Part, str]] = []
    port: Port | None = start
    while port is not None and port[0] in chosen and len(order) < len(chosen):
        order.append((chosen[port[0]], port[1]))
        port = partner.get((port[0], _OTHER[port[1]]))
    if len(order) != len(chosen):
        raise ValueError("These fibers are not connected one after another")
    if order[0][0].kind == "loss" or order[-1][0].kind == "loss":
        raise ValueError("The line must start and end with a fiber, not with a connector")
    reels: list[Section] = []
    between: float | None = None
    for part, entrance in order:
        if part.kind == "loss":
            between = (between or 0.0) + float(part["loss_db"])
            continue
        pieces = reels_of(part)
        if entrance == "b":
            ends_db = [r.end_db for r in pieces[:-1]][::-1] + [0.0]
            pieces = [replace(r, end_db=e) for r, e in zip(pieces[::-1], ends_db, strict=True)]
        if reels:
            joint = CONNECTOR_DB if between is None else between
            reels[-1] = replace(reels[-1], end_db=reels[-1].end_db + joint)
        between = None
        reels += pieces
    before = partner.get(start)
    last, entrance = order[-1]
    after = partner.get((last.id, _OTHER[entrance]))
    first = order[0][0]
    x = min(p.x for p, _side in order)
    glass = {k: first.values[k] for k in ("glass", *GLASS_KEYS, "extra_k")}
    for part, _side in order:
        bench.remove(part.id)
    line = bench.add(
        "spool", x, first.y, length=sum(r.km for r in reels), sections=reels_text(reels), **glass
    )
    line.name = f"{len(reels)} reels"
    tempos = {p.tempo for p, _side in order if p.kind != "loss"}
    line.tempo = tempos.pop() if len(tempos) == 1 else 1.0
    line.flipped = first.flipped != (order[0][1] == "b")
    if before is not None:
        bench.connect(before, (line.id, "a"))
    if after is not None:
        bench.connect((line.id, "b"), after)
    return line


def _first(chosen: dict[str, Part], partner: dict[Port, Port]) -> Port:
    """End of the line, the left one if there are two."""
    ends = []
    for p in chosen.values():
        for side in "ab":
            outside = partner.get((p.id, side))
            if outside is None or outside[0] not in chosen:
                ends.append((p.x, p.id, side))
    if not ends:
        raise ValueError("These fibers form a ring")
    _x, name, side = min(ends)
    return name, side


def split(bench: Bench, part_id: str) -> list[Part]:
    """Replace a spool by its reels as single parts with connectors between them.

    Raises:
        ValueError: If there is only one reel.
    """
    part = bench.parts[part_id]
    reels = reels_of(part)
    if len(reels) < 2:
        raise ValueError("This fiber has only one reel")
    partner = bench.partner
    before, after = partner.get((part_id, "a")), partner.get((part_id, "b"))
    glass = {k: part[k] for k in (*GLASS_KEYS, "extra_k")}
    bench.remove(part_id)
    step = -190 if part.flipped else 190
    x = part.x if step > 0 else part.x + 190 * (len(reels) - 1)
    out: list[Part] = []
    for i, r in enumerate(reels):
        values = {**glass, "glass": "own", "attenuation_db_km": r.db_km}
        reel = bench.add("spool", x + i * step, part.y, length=r.km, **values)
        reel.flipped, reel.name = part.flipped, f"Reel {i + 1}"
        reel.tempo = part.tempo
        out.append(reel)
        if r.end_db or i < len(reels) - 1:
            plug = bench.add("loss", x + i * step + 140, part.y, loss_db=r.end_db)
            out.append(plug)
    for one, two in itertools.pairwise(out):
        bench.connect((one.id, "b"), (two.id, "a"))
    if before is not None and before[0] != part_id:
        bench.connect(before, (out[0].id, "a"))
    if after is not None and after[0] != part_id:
        bench.connect((out[-1].id, "b"), after)
    return out
