"""Does the camera read this deck? Thirteen cards on the mat answer it in a minute.

Lay the ace to the seven in one row and the eight to the king in a row below,
left to right as the camera sees them. What should be in each place is known,
so every rank is checked without anyone typing what was dealt.
"""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from ..count import HI_LO, RANKS
from .capture import open_source
from .layout import Layout, Zone
from .markers import TableFinder
from .pipeline import shrink
from .reader import TableReader
from .tracking import ZoneTracker

ROWS = RANKS[:7], RANKS[7:]
NAMES = {"A": "ace", "T": "ten", "J": "jack", "Q": "queen", "K": "king"}
PICTURES = 12


def name(rank: str) -> str:
    return NAMES.get(rank, rank)


def pictures(source, seconds: float):
    """A photo, or a dozen moments of a film."""
    still = cv2.imread(str(source))
    if still is not None:
        yield still
        return
    due = 0.0
    for t, frame in open_source(source):
        if t > seconds:
            return
        if t >= due:
            due += seconds / PICTURES
            yield frame


def one_each(cards) -> list:
    """Cards lie apart here, so two in one place are one card seen twice. During play the tracking deals with that."""
    kept: list = []
    for c in sorted(cards, key=lambda c: (-c.corners, -c.score)):
        if all(np.hypot(c.x - k.x, c.y - k.y) > 45 for k in kept):
            kept.append(c)
    return kept


def in_order(cards) -> list | None:
    """The cards in the two rows, or None if they do not lie that way."""
    if len(cards) != 13:
        return None
    by_y = sorted(cards, key=lambda c: c.y)
    rows = sorted(by_y[:7], key=lambda c: c.x), sorted(by_y[7:], key=lambda c: c.x)
    if max(c.y for c in rows[0]) + 30 > min(c.y for c in rows[1]):
        return None
    return rows[0] + rows[1]


def deck_test(source, layout: Layout, finder=None, reader=None, seconds: float = 6.0) -> dict:
    """What each card was read as, over all pictures where thirteen cards were found."""
    finder, reader = finder or TableFinder(layout), reader or TableReader()
    whole = ZoneTracker(Zone(0, 0, layout.width, layout.height))
    read = [Counter() for _ in RANKS]
    found, tables = Counter(), 0
    for frame in pictures(source, seconds):
        h = finder.update(frame)
        if h is None:
            continue
        tables += 1
        cards = one_each(reader.read_cards(whole.picture(*shrink(frame, h, layout))))
        found[len(cards)] += 1
        for seen, card in zip(read, in_order(cards) or ()):
            seen[card.rank] += 1
    if not tables:
        raise ValueError("no table marker was found. Are all four in view, flat and in focus?")
    if not read[0]:
        n = found.most_common(1)[0][0]
        raise ValueError(f"{n} cards were found, not 13 in two rows. Lay A 2 3 4 5 6 7 in one row and 8 9 10 J Q K below it, "
                         "a finger apart, and keep hands out of the picture. If all 13 are there, check light, focus and distance")
    return {"pictures": tables, "used": read[0].total(), "read": dict(zip(RANKS, read))}


def report(result: dict) -> tuple[bool, list[str]]:
    """Whether the deck can be used, and why, in plain words."""
    out, wrong, shaky = [], 0, 0
    tag = dict(zip(RANKS, HI_LO))
    for rank, seen in result["read"].items():
        right = seen[rank] / seen.total()
        if right > 0.9:
            continue
        other = next(r for r, _ in seen.most_common() if r != rank)
        harm = "This moves the count." if tag[other] != tag[rank] else "The count is the same for both, but plays may be misjudged."
        wrong, shaky = wrong + (right < 0.5), shaky + (right >= 0.5)
        out.append(f"The {name(rank)} was read as a {name(other)} in {seen.total() - seen[rank]} of {seen.total()} pictures. {harm}")
    if result["used"] < result["pictures"] / 2:
        out.append(f"All 13 cards were seen in only {result['used']} of {result['pictures']} pictures. Check glare, focus and distance.")
    if not out:
        return True, ["All 13 ranks were read correctly. Do it once with a red suit and once with a black one."]
    out.append("Use another deck, or more light and a sharper picture." if wrong else "Try more light or a sharper picture, then test again.")
    return False, out
