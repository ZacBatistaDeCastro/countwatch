"""The colour of the light on the table, measured on things known to be white: marker paper and cards.

Chips are told apart by colour, and under a yellow evening lamp a grey chip has the
colours of a yellow one in daylight. Cards and paper show what the lamp does to white,
so a picture can be put back to plain light before the chips in it are read.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .layout import CARD_H, CARD_W
from .markers import project

GAMMA = 2.2
PLAIN = 1.25            # below this a cast is no more than the difference between two white papers
TINTS = ((1, 1, 1), (1, .89, .84), (1, .79, .7), (.7, .86, 1), (.42, .71, 1))    # light that setup photos are taken in: white, two bluish, two yellowish
ODD = 0, 1, 2, 1, 2.5   # what speaks against each beforehand, in the units of table.difference
SHARES = (1, 0), (.5, .5), (0, 1.5)     # how much of the measured cast to take out, and what speaks against that. Shiny or deep colours take less of it on
ENOUGH = 40             # chips after which more of the same prove nothing new
SETTLED = 400           # chips after which the question is closed
MOST = 8.0              # a stronger cast than this can't be undone, so little is left of that colour
QUIET = .5 + 20 / 240   # middle of a marker's white edge, in marker sizes from its centre
BURNT = 250             # white this bright in every channel shows only that there is too much light
MIN_DARK = 45           # and white darker than this shows mostly noise


def white_of(pixels: np.ndarray) -> np.ndarray | None:
    """The usual colour of the brighter half, which on a card or paper is the white part."""
    p = pixels.reshape(-1, 3)
    if len(p) < 8:
        return None
    v = p.max(1)
    w = np.median(p[v >= np.median(v)], 0)
    return None if w.min() >= BURNT or w.max() < MIN_DARK else w


def balance(picture: np.ndarray, gains) -> np.ndarray:
    """The picture with its blue, green and red light multiplied by `gains`."""
    if np.allclose(gains, 1):
        return picture
    levels = (np.arange(256) / 255)[:, None] ** GAMMA * np.asarray(gains)
    return cv2.LUT(picture, (np.minimum(levels, 1) ** (1 / GAMMA) * 255).round().astype(np.uint8)[None].transpose(1, 0, 2))


class Lamp:
    def __init__(self):
        self.seen: deque = deque(maxlen=60)

    def see_markers(self, frame, h, layout, ids) -> None:
        side = np.linspace(-1, 1, 9)
        for i in ids:
            m = QUIET * layout.marker_size
            edge = [(a, b) for a in (-1, 1) for b in side] + [(b, a) for a in (-1, 1) for b in side]
            self._add(frame, project(h, np.add(layout.markers[i], np.multiply(edge, m))))

    def see_card(self, picture, x: float, y: float, up: float, px_mm: float) -> None:
        """A card whose centre is at (x, y) mm in this picture."""
        u, v = np.meshgrid(np.linspace(-.4, .4, 13) * CARD_W, np.linspace(-.4, .4, 17) * CARD_H)
        t = np.radians(up)
        self._add(picture, np.c_[(x + u * np.cos(t) - v * np.sin(t)).ravel(), (y + u * np.sin(t) + v * np.cos(t)).ravel()] * px_mm)

    def _add(self, picture, at) -> None:
        at = np.asarray(at).round().astype(int)
        at = at[((at >= 0) & (at < picture.shape[1::-1])).all(1)]
        w = white_of(picture[at[:, 1], at[:, 0]])
        if w is not None:
            self.seen.append(w)

    @property
    def gains(self) -> tuple[float, float, float] | None:
        """What to multiply blue, green and red by, in linear light, to see plain light. None until some white was seen."""
        if len(self.seen) < 3:
            return None
        w = (np.maximum(np.median(self.seen, 0), 1) / 255) ** GAMMA
        g = np.minimum(w.max() / w, MOST)
        return tuple(float(v) for v in g) if g.max() > PLAIN else (1.0, 1.0, 1.0)


class PhotoLight:
    """How to make a picture look like the setup photos. Nobody wrote down their light, but it shows in which one the chips match them best."""

    ODDS = np.array([o + p for _, p in SHARES for o in ODD])

    def __init__(self):
        self.off, self.chips = np.zeros(len(self.ODDS)), 0

    @staticmethod
    def ways(gains) -> list[np.ndarray]:
        """All the gains to try, given those that make white look white."""
        return [np.power(gains, share) * tint for share, _ in SHARES for tint in TINTS]

    def learn(self, off) -> None:
        """`off`: for one chip, how badly it matches the photos in each way."""
        self.chips += 1
        self.off += (np.asarray(off) - self.off) / min(self.chips, ENOUGH)

    @property
    def best(self) -> int:
        return int((self.off * min(self.chips, ENOUGH) + self.ODDS).argmin())
