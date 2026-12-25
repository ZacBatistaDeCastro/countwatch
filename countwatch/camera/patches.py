"""Runs a model again only on the part of a picture that changed.

Most of a table lies still from one frame to the next. The models look at a corner
of a card and what is near it, never at the whole picture, so an unchanged part
keeps its old answer.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

CELL = 8                # px, the picture is compared in squares of this size
CHANGED = 8             # least change of a square's mean colour, 0 to 255, that counts on a well lit table
WHITE = 200             # the brightest square there. On a darker table less change counts, in proportion
LEAST = 3               # but never less than this, which is noise
HALO = 32               # px around a change in which the answer is renewed too
EDGE = 32               # px more that the model is shown, because near an edge it reads less well
MOST = .85              # a larger part than this is not worth cutting out
FRESH = 10              # frames after which everything is read again, so that no chance misreading stays


class Patchwork:
    """`patchwork(picture)` gives what `model(picture)` would, for one place on the table.

    `model` turns an HxWx3 picture into a CxH/4xW/4 map. Both sides must be multiples of `step`.
    The map is renewed in place, so use it before the next call.
    """

    def __init__(self, model: Callable[[np.ndarray], np.ndarray], step: int):
        self.model, self.step = model, max(step, CELL)
        self.small = self.map = None
        self.age = 0
        self.brightest = 0

    def __call__(self, picture: np.ndarray) -> np.ndarray:
        h, w = picture.shape[:2]
        small = cv2.resize(picture, (w // CELL, h // CELL), interpolation=cv2.INTER_AREA).astype(np.int16)
        self.age += 1
        self.brightest = max(self.brightest, small.max())
        enough = max(CHANGED * min(self.brightest / WHITE, 1), LEAST)
        if self.map is not None and self.small.shape == small.shape and self.age < FRESH:
            # Compared with what the model last saw there, so slow changes add up until they count.
            parts = self._parts(np.abs(small - self.small).max(2) > enough, h, w)
            if sum((b - t) * (r - l) for _, (t, b, l, r) in parts) <= MOST * h * w:
                for (a, b, c, d), (top, bottom, left, right) in parts:
                    found = self.model(picture[top:bottom, left:right])
                    self.map[:, a // 4:b // 4, c // 4:d // 4] = found[:, (a - top) // 4:(b - top) // 4, (c - left) // 4:(d - left) // 4]
                    inside = np.s_[a // CELL:b // CELL, c // CELL:d // CELL]
                    self.small[inside] = small[inside]
                return self.map
        self.small, self.map, self.age = small, self.model(picture), 0
        return self.map

    def _parts(self, changed: np.ndarray, h: int, w: int) -> list[tuple]:
        """For every separate change, what to renew and the wider piece to show the model: top, bottom, left, right."""
        if not changed.any():
            return []
        near = cv2.dilate(changed.astype(np.uint8), np.ones((2 * HALO // CELL + 1,) * 2, np.uint8))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(near)
        out = []
        for x, y, across, down, _ in boxes[1:] * CELL:
            part = (*self._snap(y, y + down, h), *self._snap(x, x + across, w))
            out.append((part, (*self._snap(part[0] - EDGE, part[1] + EDGE, h), *self._snap(part[2] - EDGE, part[3] + EDGE, w))))
        return out

    def _snap(self, low, high, size: int) -> tuple[int, int]:
        """Out to the model's own steps, but within the picture."""
        return int(max(low, 0)) // self.step * self.step, min(int(-(-high // self.step)) * self.step, size)
