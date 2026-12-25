"""Finds card corners and chips in one top-down picture of a table zone.

The model is small and runs on a CPU. It marks every visible corner index with a
probability for each of the 13 ranks and the way the index points. That gives the
centre of the card, so the corners of one card are merged and fanned cards
still count separately. Suits are not read.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..count import RANKS
from .patches import Patchwork
from .spots import second_look
from .layout import CARD_H, CARD_W, CHIP_D

PX_MM = 1.6                     # scale of the pictures given to the model
STRIDE = 4
CHIP_COLOURS = ("white", "red", "green", "black", "blue", "purple")
INDEX_X, INDEX_Y = 6.0, 8.3     # usual place of the rank on a card, mm from its corner
MODEL = Path(__file__).with_name("reader.onnx")        # cards and chips, small
CARDS = Path(__file__).with_name("cards.onnx")         # cards only, larger and better on real photos
THREADS = min(os.cpu_count() or 2, 4)         # a model gains little from more


@dataclass
class Card:
    x: float                    # centre, mm within the picture
    y: float
    up: float                   # degrees clockwise from the top of the picture, 0 to 180
    probs: np.ndarray           # over RANKS
    score: float
    corners: int = 1
    points: tuple = ()          # where the visible corners are

    @property
    def rank(self) -> str:
        return RANKS[int(self.probs.argmax())]


@dataclass
class Chip:
    x: float
    y: float
    colour: str
    score: float
    probs: np.ndarray | None = None     # over CHIP_COLOURS


def _turn(p, degrees):
    t = np.radians(degrees)
    return p[0] * np.cos(t) - p[1] * np.sin(t), p[0] * np.sin(t) + p[1] * np.cos(t)


def _again(x, y, probs, corners) -> bool:
    """A second mark on one corner, such as its rank and its suit. Fanned cards of one rank lie further apart."""
    return any(np.hypot(x - c[0], y - c[1]) < (9 if c[5].argmax() == probs.argmax() else 5) for c in corners)


def _same_card(a, b, arm, slack=6.0, sided=False) -> list[tuple]:
    """Ways in which two corners could belong to one card, each (misfit, place of a, place of b, direction).

    Places are relative to the card's centre, in mm, for the card turned the way a
    says. Two corners fix the direction far better than either alone. With `sided`,
    a left-hand corner must also sit on the left.
    """
    turn = (b[4] - a[4] + 180) % 360 - 180
    if 25 < abs(turn) < 155:
        return []
    ax, ay = arm
    ways = [((-ax, -ay), (ax, -ay)), ((ax, -ay), (-ax, -ay))] if abs(turn) <= 25 else [
        ((-ax, -ay), (ax, ay)), ((ax, -ay), (-ax, ay)), ((-ax, -ay), (-ax, ay)), ((ax, -ay), (ax, ay))]
    agree = a[5].argmax() == b[5].argmax()
    vx, vy = b[0] - a[0], b[1] - a[1]
    out = []
    for p, q in ways:
        if sided and ((p[0] < 0) != a[7] or (q[0] < 0) != (b[7] if abs(turn) <= 25 else not b[7])):
            continue
        ex, ey = q[0] - p[0], q[1] - p[1]
        stretch = abs(np.hypot(vx, vy) - np.hypot(ex, ey))
        up = np.degrees(np.arctan2(vy, vx) - np.arctan2(ey, ex))
        off = abs((up - a[4] + 180) % 360 - 180)
        if stretch <= (slack if agree else 3) and off <= (20 if agree else 8):
            out.append((stretch + off / 4 + 5 * (not agree), p, q, float(up)))
    return out


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _peaks(heat, line):
    p = 1 / (1 + np.exp(-heat))
    top = cv2.dilate(p, np.ones((3, 3), np.uint8))
    ys, xs = np.where((p >= top) & (p > line))
    order = np.argsort(-p[ys, xs])
    return [(int(xs[i]), int(ys[i]), float(p[ys[i], xs[i]])) for i in order]


class TableReader:
    """`read(picture)` returns (cards, chips). The picture is BGR at PX_MM pixels per mm.

    With `card_model=None` the small model reads the cards too: faster, less accurate.
    """

    def __init__(self, model=MODEL, threads: int | None = None, card_line: float = .45, chip_line: float = .4, card_model=CARDS):
        import onnxruntime as ort
        for f in filter(None, (model, card_model)):
            if not Path(f).is_file():
                raise FileNotFoundError(f"the model file {f} is missing. Model files are kept out of the repository: "
                                        "see docs/LIVE_VIDEO.md for where to put them")
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads or THREADS
        # Waiting threads would otherwise keep a core busy that the piles and the tracking could use.
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])
        self.card_line, self.chip_line = card_line, chip_line
        self.arm = CARD_W / 2 - INDEX_X, CARD_H / 2 - INDEX_Y       # from a corner to the card's centre, mm
        self.arms: deque = deque(maxlen=300)
        self.guesses: deque = deque(maxlen=200)     # the same as the card model guesses it, good on average
        self.by_rank: list[deque] = [deque(maxlen=60) for _ in RANKS]
        self.card_net = ort.InferenceSession(str(card_model), o, providers=["CPUExecutionProvider"]) if card_model else None
        if self.card_net:               # it marks the middle of rank and suit together
            self.arm = 25.0, 31.0
        self.places: dict = {}          # (model, place on the table) -> Patchwork

    def read(self, picture: np.ndarray) -> tuple[list[Card], list[Chip]]:
        out = self._run(self.net, "bgr", picture, 8)
        return self.read_cards(picture, out), self._chips(out)

    def read_cards(self, picture: np.ndarray, out=None, place=None) -> list[Card]:
        """`place` names the part of the table shown. When the same one is read frame after frame, only what changed there is read again."""
        if self.card_net is not None:
            corners = self._corners2(self._run(self.card_net, "image", picture, 16, 1 / 255, place))
        else:
            corners = self._corners(self._run(self.net, "bgr", picture, 8, place=place) if out is None else out)
        self._measure(corners)
        cards = merge(corners, self._arm, 6.0 if len(self.arms) >= 8 else 12.0)
        second_look(picture, cards, PX_MM)
        return cards

    def _arm(self, probs) -> tuple[float, float]:
        """Court cards and tens may be printed differently from the rest of the deck."""
        own = self.by_rank[int(probs.argmax())]
        if len(own) < 20:
            return self.arm
        x, y = np.median(own, 0)
        return (x, y) if abs(x - self.arm[0]) + abs(y - self.arm[1]) < 12 else self.arm

    def _measure(self, corners) -> None:
        """Learns this deck's `arm`. Decks print the corner in different places. Opposite corners of one card show where."""
        for i, a in enumerate(corners):
            for b in corners[i + 1:]:
                turn = (a[4] - b[4]) % 360 - 180
                if a[5].argmax() != b[5].argmax() or abs(turn) > 20 or a[7] != b[7]:
                    continue
                x, y = _turn((b[0] - a[0], b[1] - a[1]), -(a[4] - turn / 2))
                # Casino decks can print the corner far down the card, so any height is possible.
                if 34 < abs(x) < 57 and 28 < y < 78:
                    self.arms.append((abs(x) / 2, y / 2))
                    self.by_rank[int(a[5].argmax())].append(self.arms[-1])
        if len(self.arms) >= 4:             # soon enough for the first card dealt, or its two ends count as two cards
            self.arm = tuple(np.median(self.arms, 0))
        elif len(self.guesses) >= 4:
            self.arm = tuple(np.median(self.guesses, 0))

    def read_chips(self, picture: np.ndarray, place=None) -> list[Chip]:
        return self._chips(self._run(self.net, "bgr", picture, 8, place=place))

    def _run(self, net, name, picture, step, scale=1.0, place=None):
        def model(part):
            x = part.transpose(2, 0, 1)[None].astype(np.float32)
            return net.run(None, {name: x * np.float32(scale) if scale != 1 else x})[0][0]

        h, w = picture.shape[:2]
        pad = cv2.copyMakeBorder(picture, 0, -h % step, 0, -w % step, cv2.BORDER_REPLICATE)
        if place is None:
            return model(pad)
        return self.places.setdefault((name, place), Patchwork(model, step))(pad)

    def _corners2(self, out) -> list[tuple]:
        """The larger card-only model, which also says how big the index is and where the card's centre lies."""
        k = STRIDE / PX_MM
        corners = []
        for i, j, p in _peaks(out[0], self.card_line):
            v = out[:, j, i].astype(np.float32)
            probs = _softmax(v[1:14])
            x, y = (i + .5 + v[14]) * k, (j + .5 + v[15]) * k
            n = float(np.hypot(v[18], v[19]))
            if n < .3 or p * probs.max() < self.card_line * .8 or _again(x, y, probs, corners):
                continue
            s, c = v[18] / n, -v[19] / n
            gx, gy = v[20] * c + v[21] * s, v[21] * c - v[20] * s
            left = gx > 0                               # the centre lies to the right of a left-hand corner
            self.guesses.append((abs(gx) * 64 / PX_MM, gy * 64 / PX_MM))
            ax, dy = self._arm(probs)
            dx = ax if left else -ax
            corners.append((x, y, x + dx * c - dy * s, y + dx * s + dy * c, float(np.degrees(np.arctan2(s, c))), probs, p, left))
        return corners

    def _corners(self, out) -> list[tuple]:
        k = STRIDE / PX_MM
        corners = []
        for i, j, p in _peaks(out[0], self.card_line):
            v = out[:18, j, i]
            x, y = (i + .5 + v[16]) * k, (j + .5 + v[17]) * k
            n = float(np.hypot(v[14], v[15]))
            probs = _softmax(v[1:14])
            if n < .3 or _again(x, y, probs, corners):
                continue
            s, c = v[14] / n, -v[15] / n                # up = (sin, -cos)
            dx, dy = self._arm(probs)
            if out[27, j, i] < 0:                       # a right-hand corner, on cards with four
                dx = -dx
            corners.append((x, y, x + dx * c - dy * s, y + dx * s + dy * c, float(np.degrees(np.arctan2(s, c))),
                            probs, p, dx > 0))
        return corners

    def _chips(self, out) -> list[Chip]:
        k = STRIDE / PX_MM
        chips: list[Chip] = []
        for i, j, p in _peaks(out[18], self.chip_line):
            v = out[18:27, j, i]
            x, y = (i + .5 + v[7]) * k, (j + .5 + v[8]) * k
            if all(np.hypot(x - c.x, y - c.y) > CHIP_D * .6 for c in chips):
                chips.append(Chip(x, y, CHIP_COLOURS[int(v[1:7].argmax())], p, _softmax(v[1:7].astype(np.float32))))
        return chips


def merge(corners, arm=(CARD_W / 2 - INDEX_X, CARD_H / 2 - INDEX_Y), slack=6.0) -> list[Card]:
    """Corners of the same card become one card. `slack` is how far off, in mm, their distance may be.

    `arm` is the way from a corner to the card's centre, or a function that gives it for a rank.
    """
    if not callable(arm):
        same = arm
        arm = lambda probs: same  # noqa: E731
    cards, alone = _group(corners, arm, slack, True)
    loose, alone = _group(alone, arm, 16.0, True)       # two lone corners facing each other: the deck's measure may be off
    alone = [c for c in alone if not any(_belongs(c, k, arm(c[5])) for k in cards + loose)]
    more, alone = _group(alone, arm, slack, False)      # the side is a guess, so it does not rule out a pair
    known: list[Card] = []
    for c in sorted(cards + loose + more, key=lambda c: (-c.corners, -c.score)):
        if not any(c.probs.argmax() == k.probs.argmax() and np.hypot(c.x - k.x, c.y - k.y) < 12
                   and abs((c.up - k.up + 90) % 180 - 90) < 15 and not two_cards(c.points, k.points) for k in known):
            known.append(c)
    return known + [Card(a[2], a[3], a[4] % 180, a[5], a[6], 1, (a[:2],)) for a in alone]


def two_cards(some, others) -> bool:
    """Two corners seen at once lie closer together than any two on one card, and are not the same one."""
    return any(6 < np.hypot(a - c, b - d) < 35 for a, b in some for c, d in others)


def _belongs(corner, card: Card, arm, reach: float = 12.0) -> bool:
    """A third or fourth corner of a card that is known already. Some decks print four on the aces only."""
    if card.probs.argmax() != corner[5].argmax():
        return False
    turn = (corner[4] - card.up + 180) % 360 - 180
    if 25 < abs(turn) < 155:
        return False
    left = corner[7] if abs(turn) <= 25 else not corner[7]
    top = abs(turn) <= 25
    dx, dy = _turn((-arm[0] if left else arm[0], -arm[1] if top else arm[1]), card.up)
    x, y = card.x + dx, card.y + dy
    return (np.hypot(x - corner[0], y - corner[1]) < reach
            and all(np.hypot(corner[0] - p[0], corner[1] - p[1]) > reach for p in card.points))


def _group(corners, arm, slack, sided) -> tuple[list[Card], list]:
    corners = sorted(corners, key=lambda c: -c[6])
    cards: list[Card] = []
    alone = []
    while corners:
        # The best fit goes first, or the upper corner of one card is taken with the lower one of an equal card on top.
        fits = [sorted((*w, i) for i, b in enumerate(corners) if i != j for w in _same_card(a, b, arm(a[5]), slack, sided)) for j, a in enumerate(corners)]
        first = min(range(len(corners)), key=lambda j: fits[j][0][0] if fits[j] else np.inf)
        a, ways = corners[first], fits[first]
        if not ways:
            alone.append(a)
            corners = corners[1:]
            continue
        # Each corner of a card can be seen once. A second one belongs to a card just beside it.
        at, up = ways[0][1], ways[0][3]
        places, members = {at}, [(at, first)]
        for _, p, q, _, i in ways:
            if p == at and q not in places and all(i != j for _, j in members):
                places.add(q)
                members.append((q, i))
        same = [(q, corners[i]) for q, i in members]
        corners = [c for i, c in enumerate(corners) if all(i != j for _, j in members)]
        q = np.exp(np.mean([np.log(c[5] + 1e-6) for _, c in same], 0))
        x, y = np.mean([np.subtract(c[:2], _turn(p, up)) for p, c in same], 0)
        cards.append(Card(float(x), float(y), up % 180, q / q.sum(), max(c[6] for _, c in same), len(same), tuple(c[:2] for _, c in same)))
    return cards, alone
