"""Reads a card from the spots on its face, as a second look beside its corner.

In a small or soft picture the corner of an 8 looks like that of a 10, but the
spots still lie in different places, and nearly every deck puts them in the same ones.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..count import RANKS
from .layout import CARD_H, CARD_W

L, R = .29, .71
_FOUR = [(L, .18), (R, .18), (L, .82), (R, .82)]
_EIGHT = [*_FOUR, (L, .39), (R, .39), (L, .61), (R, .61)]
SPOTS = {
    "A": [(.5, .5)], "2": [(.5, .18), (.5, .82)], "3": [(.5, .18), (.5, .5), (.5, .82)], "4": _FOUR, "5": [*_FOUR, (.5, .5)],
    "6": [*_FOUR, (L, .5), (R, .5)], "7": [*_FOUR, (L, .5), (R, .5), (.5, .34)], "8": [*_FOUR, (L, .5), (R, .5), (.5, .34), (.5, .66)],
    "9": [*_EIGHT, (.5, .5)], "T": [*_EIGHT, (.5, .29), (.5, .71)]}
OTHER = {"8": _EIGHT, "9": [*_EIGHT, (.5, .29)]}        # some decks
GRID = 2.0                                  # mm between samples
SPOT = 4.0                                  # mm, half the width of a spot, blurred
U = np.arange(.2 * CARD_W, .8 * CARD_W + .1, GRID)
V = np.arange(.08 * CARD_H, .92 * CARD_H + .1, GRID)
FACE = np.array([(u - CARD_W / 2, v - CARD_H / 2) for v in V for u in U])      # mm from the middle of the card
CLEAR = .65                                 # how well the spots must fit before they count at all
SHOWS = .7                                  # least part of the face that no other card may cover
WEIGHT = 60.0                               # how much a better fit outweighs the corner


def _templates() -> tuple[np.ndarray, np.ndarray]:
    maps, ranks = [], []
    for r, spots in [*SPOTS.items(), *OTHER.items()]:
        for way in (1, -1) if r in "79" else (1,):          # these look different upside down
            maps.append(sum(np.exp(-((FACE[:, 0] - way * (x - .5) * CARD_W) ** 2 + (FACE[:, 1] - way * (y - .5) * CARD_H) ** 2)
                                   / (2 * SPOT ** 2)) for x, y in spots))
            ranks.append(RANKS.index(r))
    return np.array(maps), np.array(ranks)


MAPS, OF = _templates()


def fit(ink: np.ndarray, card, others, px_mm: float) -> np.ndarray | None:
    """How well the spots of each rank fit, from -1 to 1. None when too little of the card shows."""
    a = np.deg2rad(card.up)
    c, s = np.cos(a), np.sin(a)
    at = FACE @ np.array([[c, s], [-s, c]]) + (card.x, card.y)
    free = np.ones(len(at), bool)
    for o in others:
        b = np.deg2rad(o.up)
        d = (at - (o.x, o.y)) @ np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]])
        free &= (abs(d[:, 0]) > CARD_W / 2 + 1) | (abs(d[:, 1]) > CARD_H / 2 + 1)
    x, y = (at * px_mm).round().astype(int).T
    free &= (x >= 0) & (y >= 0) & (x < ink.shape[1]) & (y < ink.shape[0])
    if free.mean() < SHOWS:
        return None
    seen = ink[y[free], x[free]].astype(np.float32)
    seen -= seen.mean()
    maps = MAPS[:, free] - MAPS[:, free].mean(1, keepdims=True)
    r = maps @ seen / (np.linalg.norm(maps, axis=1) * np.linalg.norm(seen) + 1e-6)
    out = np.full(13, -1.0)
    np.maximum.at(out, OF, r)
    return out


def darkest(picture: np.ndarray) -> np.ndarray:
    """`picture.min(2)`, twelve times faster. This runs for every reading with a card in it."""
    b, g, r = cv2.split(picture)
    return cv2.min(cv2.min(b, g), r)


def second_look(picture: np.ndarray, cards: list, px_mm: float) -> None:
    """Changes the probabilities of cards whose spots are plain to see."""
    if not cards:
        return
    ink = 255 - cv2.blur(darkest(picture), (5, 5))
    for k in cards:
        if k.corners < 2:
            continue
        r = fit(ink, k, [], px_mm)                              # as if it lies on top
        if r is None or r.max() < CLEAR:
            r = fit(ink, k, [o for o in cards if o is not k], px_mm)
        if r is None or r.max() < CLEAR:
            continue
        r[[RANKS.index(q) for q in "JQK"]] = r.max() - .3
        p = np.log(np.maximum(k.probs, 1e-3)) + WEIGHT * (r - r.max())
        p = np.exp(p - p.max())
        k.probs = p / p.sum()
