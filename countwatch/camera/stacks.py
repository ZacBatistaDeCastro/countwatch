"""Reads chips from the side: how many lie in each stack and what they are worth.

Needs a picture from low down, about the height of the chips. The model finds the
edge of every chip. Its size in the picture is worked out, not asked for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .table import SIDE_CHIP, UNKNOWN, Table, cut

MODEL = Path(__file__).with_name("stacks.onnx")
COLOURS = ("white", "blue", "red", "green", "black", "purple", "yellow", "other")
LINE = .4                           # least score for a chip
ALONE = .55                         # the same when no other lies on it, as clutter seldom comes in stacks
SIZES = tuple(.05 * 1.3 ** i for i in range(12))   # chip widths tried, as a share of the photo's longer side
LONGEST = 1600


@dataclass
class Edge:
    """The edge of one chip, in px of the photo."""
    x: float
    y: float
    w: float
    h: float
    score: float
    guess: np.ndarray
    foot: tuple[float, float]       # where its stack stands
    patch: np.ndarray
    value: str = UNKNOWN


class StackReader:
    def __init__(self, model=MODEL, threads: int = 2):
        import onnxruntime as ort
        if not Path(model).is_file():
            raise FileNotFoundError(f"the model file {model} is missing. Model files are kept out of the repository: "
                                    "see docs/PHOTO_SETUP.md for where to put them")
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])

    def _run(self, picture):
        h, w = picture.shape[:2]
        pad = cv2.copyMakeBorder(picture, 0, -h % 16, 0, -w % 16, cv2.BORDER_REPLICATE)
        return self.net.run(None, {"image": pad.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0].astype(np.float32)

    def edges_at(self, photo, width: float) -> list[Edge]:
        """The chips that are about `width` px wide in the photo."""
        k = SIDE_CHIP / width
        im = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        out = self._run(im)
        s = 1 / (1 + np.exp(-out[0]))
        found = []
        for j, i in zip(*np.where((s >= cv2.dilate(s, np.ones((3, 5), np.uint8))) & (s >= LINE))):
            v = out[:, j, i]
            g = np.exp(v[1:9] - v[1:9].max())
            x, y = (i + .5 + v[14]) * 4, (j + .5 + v[15]) * 4
            found.append(Edge(x / k, y / k, float(np.exp(v[16])) * 96 / k, float(np.exp(v[17])) * 8 / k, float(s[j, i]), g / g.sum(),
                              ((x + v[20] * 64) / k, (y + v[21] * 64) / k), cut(im, x, y, "side")))
        return found

    def stacks(self, photo, table: Table | None = None) -> list[list[Edge]]:
        """Every stack in the photo, bottom chip first, left to right."""
        small = min(1.0, LONGEST / max(photo.shape[:2]))
        im = cv2.resize(photo, None, fx=small, fy=small, interpolation=cv2.INTER_AREA) if small < 1 else photo
        tries = []
        for width in (share * max(im.shape[:2]) for share in SIZES):
            # A chip read at the wrong scale also says so: its width comes out different from the one tried.
            fits = [e for e in self.edges_at(im, width) if abs(np.log(e.w / width)) < .2]
            tries += [(pile, float(np.mean([e.score * (1 - 2 * abs(np.log(e.w / width))) for e in pile]))) for pile in pile_up(fits)
                      if len(pile) > 1 or pile[0].score > ALONE]
        kept: list[list[Edge]] = []
        for pile, _ in sorted(tries, key=lambda t: -len(t[0]) ** .5 * t[1]):
            if not any(_overlap(pile, q) for q in kept):
                kept.append(pile)
        for pile in kept:
            for e in pile:
                e.x, e.y, e.w, e.h, e.foot = e.x / small, e.y / small, e.w / small, e.h / small, (e.foot[0] / small, e.foot[1] / small)
                if table is not None:
                    e.value = table.name(e.patch, e.guess, "side")
        return sorted(kept, key=lambda p: p[0].x)


def pile_up(edges: list[Edge]) -> list[list[Edge]]:
    """Joins edges that lie on each other into stacks."""
    piles: list[list[Edge]] = []
    for e in sorted(edges, key=lambda e: -e.y):
        best = None
        for p in piles:
            t = p[-1]
            if (abs(t.x - e.x) < .22 * e.w and t.y - e.y < 2.6 * np.median([q.h for q in p])
                    and np.hypot(p[0].foot[0] - e.foot[0], p[0].foot[1] - e.foot[1]) < .45 * e.w
                    and (best is None or abs(t.x - e.x) < abs(best[-1].x - e.x))):
                best = p
        if best is None:
            piles.append([e])
        elif best[-1].y - e.y < .45 * np.median([q.h for q in best]):       # one edge marked twice
            if e.score > best[-1].score:
                best[-1] = e
        else:
            best.append(e)
    return piles


def _overlap(a: list[Edge], b: list[Edge]) -> bool:
    def box(p):
        return min(e.x - e.w / 2 for e in p), min(e.y - e.h for e in p), max(e.x + e.w / 2 for e in p), max(e.y + e.h for e in p)
    p, q = box(a), box(b)
    w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    return w > 0 and h > 0 and w * h > .3 * min((r[2] - r[0]) * (r[3] - r[1]) for r in (p, q))


def total(piles: list[list[Edge]]) -> tuple[float, int]:
    """What the known chips are worth, and how many are unknown."""
    values = [e.value for p in piles for e in p]
    return sum(float(v) for v in values if v != UNKNOWN), values.count(UNKNOWN)
