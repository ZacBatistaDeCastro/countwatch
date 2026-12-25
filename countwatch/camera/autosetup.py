"""Works out how to read a table film from the film itself: table map, seats, bet circles, camera moves and shoes.

    guess = find("table.mp4")
    guess.save("table.setup.json")

A playing card is always 63 by 88 mm, so the cards that lie alone on the felt give
the camera's angle and scale. Where cards keep landing gives the seats, and the
circles or boxes printed beyond them the betting places. The cards were shuffled in
a long stretch without rounds, or where the pile of played cards is suddenly gone.
No model is needed, and nothing is trained.

What can't be told from the picture is put to a person as a question, with the best
guess filled in. See `review`.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import recording_id
from .filmsetup import LONG, FilmSetup, Place, Question, View
from .layout import CARD_H, CARD_W

EVERY = 2.0                         # seconds between the pictures that are looked at
WIDTH = 960                         # px, and their width
CELL = 5.0                          # mm, for the map of where cards have lain
REACH, BEHIND, AHEAD = 900.0, 250.0, 650.0      # mm around the dealer's first card that are mapped
CARD = CARD_W * CARD_H
MOVED = 1.2                         # px at WIDTH that the table must shift to count as a camera move
SETTLES = 5                         # pictures that a new position must hold
ROW = 48.0                          # mm above and below the dealer's cards that belong to the dealer
SIDEWAYS = 40.0                     # mm that a betting place may lie beside the line from the dealer through its cards
CLEAR = .8                          # of its edge shows, so that a circle is no chance find
SMALL = 36.0                        # mm. A printed circle with a smaller radius may be for a side bet
FEW = 3                             # rounds. A shorter stretch of play may be none, so a person is asked
SURE_BREAK, MAYBE_BREAK = 75.0, 35.0    # seconds without a round: a shuffle, or perhaps one
PILE = 16.0                         # grey levels by which a pile of played cards must change the picture where it lies
STRAY = .25                         # of its growth that such a place may lose again by chance
LEAD, TAIL = 10.0, 1.5              # seconds kept before the first card of a shoe and after the last


class NotFound(ValueError):
    """The film does not show enough to make a guess. The text says what is missing."""


# -- looking at the film ------------------------------------------------------

@dataclass
class Shots:
    """Small pictures of the film, one every few seconds."""
    times: np.ndarray
    jpegs: list
    size: tuple[int, int]           # of the small pictures
    scale: float                    # film px per small px
    length: float

    def __len__(self):
        return len(self.times)

    def picture(self, i: int) -> np.ndarray:
        return cv2.imdecode(self.jpegs[int(i)], cv2.IMREAD_COLOR)

    def spread(self, n: int) -> list[int]:
        return sorted({int(i) for i in np.linspace(0, len(self) - 1, n)})


def _threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _each(fn, items) -> list:
    with ThreadPoolExecutor(_threads()) as pool:
        return list(pool.map(fn, items))


def _open(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"no video file at {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot read {path} as video")
    return cap


def _length(path) -> float:
    cap = _open(path)
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not (1 <= fps <= 240 and n > 0):
        raise ValueError(f"cannot tell how long {path} is. Is it a complete video file?")
    return n / fps


def _pictures(path, start: float, end: float, every: float):
    """(seconds on the film's own clock, picture)"""
    cap = _open(path)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * start)
    due = start
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t >= end:
                break
            if t + .01 < due:
                continue
            ok, im = cap.retrieve()
            if ok:
                yield t, im
                due = max(due + every, t)
    finally:
        cap.release()


def _small(im):
    f = WIDTH / im.shape[1]
    return im if f >= 1 else cv2.resize(im, (WIDTH, round(im.shape[0] * f)), interpolation=cv2.INTER_AREA)


def look(path, every: float = EVERY) -> Shots:
    length = _length(path)
    cuts = np.linspace(0, length + 1, _threads() + 1)
    wide = []

    def part(k):
        out = []
        for t, im in _pictures(path, cuts[k], cuts[k + 1], every):
            wide.append(im.shape[1])
            small = _small(im)
            out.append((t, small.shape[1::-1], cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]))
        return out
    shots = sum(_each(part, range(len(cuts) - 1)), [])
    if len(shots) < 10:
        raise NotFound("the film is too short to learn the table from. It must show at least a few rounds")
    size = shots[0][1]
    return Shots(np.array([s[0] for s in shots]), [s[2] for s in shots], size, wide[0] / size[0], length)


def after_fade(path, start: float, end: float) -> float:
    """`start`, or the first moment after it when the film has faded in from black. The reader learns the table from its first pictures."""
    seen = [(t, float(_small(im).mean())) for t, im in _pictures(path, start, min(start + 5, end), .1)]
    if len(seen) < 20:
        return start
    full = float(np.median([v for _, v in seen[len(seen) // 2:]]))
    if seen[0][1] > .5 * full:                      # an arm in front of the camera is no fade
        return start
    return round(next(t for t, v in seen if v > .95 * full), 1)


# -- the camera ---------------------------------------------------------------

@dataclass
class Period:
    """A stretch in which the camera stood still."""
    start: float
    end: float
    move: np.ndarray                # 2x3, from the reference picture to these pictures


class Steady:
    """Measures how far the table has shifted since the reference picture, by its print and edges.

    Hands and cards hide some of it at any moment, and captions do not move with the
    table. So many small points are followed, and the shift that most agree on counts.
    """

    def __init__(self, reference: np.ndarray):
        self.grey = reference if reference.ndim == 2 else cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        self.points = cv2.goodFeaturesToTrack(self.grey, 500, .01, 10)
        h, w = self.grey.shape
        self.anchors = np.array([[.2, .25], [.8, .25], [.8, .75], [.2, .75]]) * (w, h)

    def move(self, picture) -> np.ndarray | None:
        """2x3 from reference to picture, or None when too little of the table shows."""
        if self.points is None:
            return None
        grey = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        how = dict(winSize=(21, 21), maxLevel=3)
        there, a, _ = cv2.calcOpticalFlowPyrLK(self.grey, grey, self.points, None, **how)
        back, b, _ = cv2.calcOpticalFlowPyrLK(grey, self.grey, there, None, **how)
        good = (a & b).ravel().astype(bool) & (np.linalg.norm(back - self.points, axis=2).ravel() < .5)
        if good.sum() < 25:
            return None
        m, inside = cv2.estimateAffinePartial2D(self.points[good], there[good], ransacReprojThreshold=1.0)
        free, more = cv2.estimateAffine2D(self.points[good], there[good], ransacReprojThreshold=1.0)
        if free is not None and (m is None or inside.sum() < .85 * more.sum()):     # tilted, not only shifted and turned
            m, inside = free, more
        return m if m is not None and inside.sum() >= max(20, .3 * good.sum()) else None

    def shift(self, m) -> np.ndarray:
        """How far four places on the table have gone, in px, as one row of 8 numbers."""
        return (self.anchors @ m[:, :2].T + m[:, 2] - self.anchors).ravel()


def _reference(shots: Shots) -> np.ndarray:
    return np.median(_each(shots.picture, shots.spread(61)), 0).astype(np.uint8)


def periods(shots: Shots, steady: Steady) -> list[Period]:
    moves = _each(lambda i: steady.move(shots.picture(i)), range(len(shots)))
    seen = [i for i, m in enumerate(moves) if m is not None]
    if len(seen) < max(5, .3 * len(shots)):
        raise NotFound("the camera moves all the time or the picture keeps changing. A camera that stands still is needed")
    d = np.array([steady.shift(moves[i]) for i in seen])
    cuts, first = [], 0
    for k in range(1, len(seen) - SETTLES + 1):
        if k - first < SETTLES:
            continue
        now, new = np.median(d[max(first, k - 30):k], 0), np.median(d[k:k + SETTLES], 0)
        # The table must be off its old place in most pictures from here on, not in one with an arm across it.
        far = np.abs(d[k:k + SETTLES] - now).max(1) > MOVED
        if np.abs(new - now).max() > MOVED and far[0] and far.mean() >= .8:
            cuts.append(k)
            first = k
    out = []
    for a, b in zip([0, *cuts], [*cuts, len(seen)]):
        middle = np.median(d[a:b], 0).reshape(4, 2)
        m, _ = cv2.estimateAffine2D(steady.anchors, steady.anchors + middle)
        out.append(Period(float(shots.times[seen[a]]), float(shots.times[seen[b - 1]]), m))
    out[0].start, out[-1].end = 0.0, shots.length
    return out


def _at(found: list[Period], t: float) -> Period:
    return next((p for p in reversed(found) if t >= p.start), found[0])


# -- cards and the camera's angle ---------------------------------------------

def _dark(shots: Shots, moved: list[Period]) -> list[np.ndarray]:
    """The brightness of the empty table in each period: cards are lighter than any felt, so the darkest pictures show it."""
    def still(i):
        p = _at(moved, shots.times[i])
        return cv2.warpAffine(shots.picture(i), p.move, shots.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).max(2)
    dark = np.percentile(_each(still, shots.spread(91)), 10, axis=0).astype(np.uint8)
    dark = cv2.dilate(dark, np.ones((3, 3), np.uint8))      # print that is half a pixel off is no card
    return [cv2.warpAffine(dark, p.move, shots.size, borderMode=cv2.BORDER_REPLICATE) for p in moved]


def _white(im, dark) -> np.ndarray:
    v, low = im.max(2), im.min(2)
    line = .6 * np.percentile(v[::4, ::4], 99.5)
    grey = v.astype(np.int16) - low < .3 * v
    m = ((v > line) & grey & (v.astype(np.int16) - dark > 45)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    whole = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) < .02 * m.size]
    return cv2.drawContours(m, whole, -1, 1, -1)    # pips and faces are part of the card


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _four_sides(c) -> np.ndarray | None:
    """The corners of a shape with four straight sides, as one card lying alone has. Clockwise."""
    area, hull = cv2.contourArea(c), cv2.convexHull(c)
    if area < 120 or area < .93 * cv2.contourArea(hull):
        return None
    p = cv2.approxPolyDP(hull, .04 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
    if len(p) != 4:
        return None
    on, sides = c.reshape(-1, 2).astype(float), []
    for a, b in zip(p, np.roll(p, -1, 0)):          # the corners of a card are round, so its sides are what is measured
        n = np.hypot(*(b - a))
        if n < 8:
            return None
        d = (b - a) / n
        along, off = (on - a) @ d, np.abs((on - a) @ (-d[1], d[0]))
        q = on[(along > .18 * n) & (along < .82 * n) & (off < 2.5)]
        if len(q) < 5:
            return None
        vx, vy, x, y = cv2.fitLine(q.astype(np.float32), cv2.DIST_L2, 0, .01, .01).ravel()
        sides.append(_cross((x, y, 1), (x + vx, y + vy, 1)))
    out = [_cross(sides[i - 1], sides[i]) for i in range(4)]
    if min(abs(z[2]) for z in out) < 1e-9:
        return None
    out = np.array([z[:2] / z[2] for z in out])
    if abs(cv2.contourArea(out.astype(np.float32)) / area - 1) > .12:
        return None
    turn = np.sum(out[:, 0] * np.roll(out[:, 1], -1) - np.roll(out[:, 0], -1) * out[:, 1])
    return out if turn > 0 else out[::-1]


def _homography(p, size) -> np.ndarray:
    """From px to mm, for (scale, stretch, slant, tilt across, tilt along). The middle of the picture is 0, 0."""
    s, stretch, slant, across, along = p
    w, h = size
    return np.array([[s, s * slant, 0], [0, s * stretch, 0], [across, along, 1]]) @ np.array([[1 / w, 0, -.5], [0, 1 / w, -h / 2 / w], [0, 0, 1]])


def _map(h, pts) -> np.ndarray:
    p = np.asarray(pts, float) @ h[:, :2].T + h[:, 2]
    return p[..., :2] / p[..., 2:]


def _misfit(p) -> np.ndarray:
    """mm between the corners of each shape (n, 4, 2) and those of a real card laid over it as well as possible."""
    z = (p - p.mean(1, keepdims=True)) @ np.array([1, 1j])
    ways = []
    for w, h in ((CARD_W, CARD_H), (CARD_H, CARD_W)):
        card = np.array([-w - 1j * h, w - 1j * h, w + 1j * h, -w + 1j * h]) / 2
        turn = (z * card.conj()).sum(1)
        ways.append(np.abs(z - (turn / (np.abs(turn) + 1e-9))[:, None] * card))
    ways = np.stack(ways)
    return ways[(ways ** 2).sum(2).argmin(0), np.arange(len(p))]


def _rms(d):
    return np.sqrt((d ** 2).mean(1))


def camera_angle(shapes: np.ndarray, size) -> tuple[np.ndarray, np.ndarray]:
    """The view in which the most shapes are 63 by 88 mm: (homography px to mm, misfit of each in mm)."""
    def off(p):
        return _misfit(_map(_homography(p, size), shapes))

    def loss(d):
        r2 = (d ** 2).mean(1)
        return float((r2 / (4 + r2)).sum()), 1 / (1 + r2 / 4) ** 2      # shapes that are no card hardly pull

    starts = []
    for stretch in np.arange(1, 2.6, .12):
        for along in (-.6, -.3, 0, .3, .6, .9):
            q = _map(_homography((1, stretch, 0, 0, along), size), shapes)
            area = np.abs(np.sum(q[..., 0] * np.roll(q[..., 1], -1, 1) - np.roll(q[..., 0], -1, 1) * q[..., 1], 1)) / 2
            for a in np.percentile(area, (20, 35, 50, 65)):
                if np.isfinite(a) and a > 0:
                    p = np.array([np.sqrt(CARD / a), stretch, 0, 0, along])
                    starts.append((loss(off(p))[0], p))
    starts.sort(key=lambda s: s[0])
    best, step = (np.inf, None), np.array([.5, 1e-4, 1e-4, 1e-4, 1e-4])
    for _, p in starts[:6]:
        damp, d = 1e-2, off(p)
        cost, weight = loss(d)
        for _ in range(60):
            root = np.sqrt(weight)[:, None]
            j = np.stack([((off(p + step * (np.arange(5) == i)) - d) / step[i] * root).ravel() for i in range(5)], 1)
            a = j.T @ j
            q = p - np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-9), j.T @ (d * root).ravel())
            d2 = off(q)
            c2, w2 = loss(d2)
            if np.isfinite(c2) and c2 < cost:
                done = cost - c2 < 1e-6 * cost
                p, d, cost, weight, damp = q, d2, c2, w2, max(damp / 4, 1e-7)
                if done:
                    break
            else:
                damp *= 5
                if damp > 1e6:
                    break
        if cost < best[0]:
            best = cost, p
    h = _homography(best[1], size)
    return h, _rms(_misfit(_map(h, shapes)))


# -- where cards lie ----------------------------------------------------------

@dataclass
class Table:
    """The film seen from straight above. In mm from the dealer's first card, with the players below."""
    times: np.ndarray
    to_mm: np.ndarray               # 3x3, from px in the reference picture
    white: np.ndarray               # (pictures, rows, columns) of cells: a card lies there and stays for a moment
    x: np.ndarray                   # mm, the middle of each cell
    y: np.ndarray
    print: np.ndarray               # the felt without cards, 1 px per mm, from x = -REACH, y = -BEHIND
    misfit: float                   # mm, by which the usual lone card differs from a real one
    alone: int                      # different lone cards that the camera's angle rests on
    lopsided: float                 # cards on the players' side for each one behind the dealer. Near 1, the sides may be swapped

    def area(self, where) -> np.ndarray:
        """Cards' worth of white in these cells, per picture."""
        return self.white[:, where].sum(1) * CELL ** 2 / CARD


def _turn(p) -> np.ndarray:
    """Which way the long side of each card points, in degrees from 0 to 180. 90 is up the picture."""
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1]
    long = np.where((np.hypot(*a.T) > np.hypot(*b.T))[:, None], a, b)
    return np.degrees(np.arctan2(long[:, 1], long[:, 0])) % 180


def _comes_and_goes(at: np.ndarray, when: np.ndarray, white: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Which of these lone cards, seen in the pictures `when`, lie where one lies most often, but not when the table is bare.

    The top card of the pile of played cards lies in one place too, but it stays between the rounds.
    `white` says for each picture which cells, at `cells` in mm, are covered by cards."""
    near = np.hypot(*(at[:, None] - at[None]).transpose(2, 0, 1)) < 30
    left = near.sum(1)
    each = CARD * len(cells) / np.prod(np.ptp(cells, 0))
    while left.max() >= 5:
        here = near[left.argmax()]
        middle, seen = at[here].mean(0), np.zeros(len(white), bool)
        seen[when[here]] = True
        # A round has two cards somewhere else. The pile and one card is less than that.
        round_on = white[:, np.hypot(*(cells - middle).T) > 70].sum(1) > 1.8 * each
        if (~round_on).sum() < 5 or seen[~round_on].mean() < .5 * seen[round_on].mean():
            return here
        left = np.where(np.hypot(*(at - middle).T) < 60, 0, left)
    return near[near.sum(1).argmax()]


def flatten(shots: Shots, moved: list[Period]) -> Table:
    shape, which = shots.size[::-1], [next(k for k, p in enumerate(moved) if p is _at(moved, t)) for t in shots.times]
    undo = [cv2.invertAffineTransform(p.move) for p in moved]
    dark, back = _dark(shots, moved), [undo[k] for k in which]

    def shapes(i):
        m = _white(shots.picture(i), dark[which[i]])
        found = map(_four_sides, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
        return np.packbits(m), [q @ back[i][:, :2].T + back[i][:, 2] for q in found if q is not None]
    masks, per = zip(*_each(shapes, range(len(shots))))
    once = []                       # a card that lies there for a minute counts once
    for some in per:
        once += [q for q in some if not any(np.abs(q - k).max() < 1.5 for k in once[-60:])]
    if len(once) < 12:
        raise NotFound("hardly any card lies alone on the table long enough to measure. Is this a table film, seen from above or at a slant?")
    to_mm, misfit = camera_angle(np.array(once), shots.size)
    good = misfit < 4
    if good.sum() < 10 or good.mean() < .25:
        raise NotFound("the white shapes in this film do not look like playing cards from any angle")

    # The dealer's first card lies alone, on one and the same place, through nearly every round.
    p, when = _map(to_mm, np.array([q for some in per for q in some])), np.repeat(np.arange(len(per)), [len(some) for some in per])
    real = _rms(_misfit(p)) < 5
    p, when = p[real], when[real]
    at, turn = p.mean(1), _turn(p)
    side = np.arange(-REACH, REACH, 2 * CELL) + CELL
    cells = np.stack(np.meshgrid(side, side), -1).reshape(-1, 2) + np.median(at, 0)
    px = _map(np.linalg.inv(to_mm), cells)

    def covered(i):
        a, b = np.round(px @ moved[which[i]].move[:, :2].T + moved[which[i]].move[:, 2]).astype(int).T
        inside = (a >= 0) & (a < shape[1]) & (b >= 0) & (b < shape[0])
        m = np.unpackbits(masks[i])[:shape[0] * shape[1]].reshape(shape)
        return m[b.clip(0, shape[0] - 1), a.clip(0, shape[1] - 1)].astype(bool) & inside
    here = _comes_and_goes(at, when, np.stack(_each(covered, range(len(shots)))), cells)
    x, y = np.median(at[here], 0)
    a = np.radians(2 * turn[here])                  # doubled, so that 1 and 179 degrees average to 0
    a = np.pi / 2 - np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / 2 % np.pi
    to_mm = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ to_mm

    n = int(2 * REACH / CELL)
    grid = np.array([[1 / CELL, 0, n / 2], [0, 1 / CELL, n / 2], [0, 0, 1]])

    def whites(i):
        m = np.unpackbits(masks[i])[:shape[0] * shape[1]].reshape(shape) * 255
        return cv2.warpPerspective(m, grid @ to_mm @ np.vstack([back[i], [0, 0, 1]]), (n, n), flags=cv2.INTER_AREA) > 127
    raw = np.stack(_each(whites, range(len(shots))))
    core = np.ones((7, 7), np.uint8)                # 35 mm each way, which neither print nor a round chip fills

    def lying(i):
        stays = raw[i] & (raw[max(i - 1, 0)] | raw[min(i + 1, len(raw) - 1)])
        whole = cv2.morphologyEx(stays.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))       # the pips are no holes
        return cv2.morphologyEx(whole, cv2.MORPH_OPEN, core).astype(bool)
    white = np.stack(_each(lying, range(len(raw))))
    side = (np.arange(n) + .5) * CELL - REACH
    x, y = np.meshgrid(side, side)
    up = white[:, (np.abs(x) < 35) & (np.abs(y) < 45)].mean(1) > .5
    if up.sum() < 5 or up.all():
        raise NotFound("no place was found where the dealer's cards come and go")
    more = np.clip(white[up].mean(0) - white[~up].mean(0), 0, None) ** 2 * (np.abs(x) < 450)
    below, above = more[(y > 60) & (y < 400)].sum(), more[(y < -60) & (y > -400)].sum()
    if above > below:                               # the dealer sits at the bottom of the picture
        to_mm, white, below, above = np.diag([-1., -1., 1.]) @ to_mm, white[:, ::-1, ::-1], above, below

    bare = np.argsort(white[:, (np.abs(x) < 450) & (y > -60) & (y < 450)].sum(1), kind="stable")[:max(9, len(shots) // 3)]
    bare = bare[np.linspace(0, len(bare) - 1, min(45, len(bare))).astype(int)]

    def felt(i):
        h = np.array([[1, 0, REACH], [0, 1, BEHIND], [0, 0, 1.]]) @ to_mm @ np.vstack([back[i], [0, 0, 1]])
        return cv2.warpPerspective(shots.picture(i), h, (int(2 * REACH), int(BEHIND + AHEAD)))
    felt = np.median(_each(felt, bare), 0).astype(np.uint8)
    return Table(shots.times, to_mm, white, x, y, felt, float(np.median(misfit[good])), int(good.sum()), float(below / max(above, 1e-6)))


# -- printed circles and boxes ------------------------------------------------

@dataclass
class Ring:
    """A printed betting place. For a box, the circle in its middle that chips are put in."""
    x: float
    y: float
    r: float
    seen: float                     # how much of its edge shows, 0 to 1
    sides: tuple[float, float] | None = None        # mm, of a box


def _edges(felt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Which way the picture changes, how strongly, and from where on that is an edge."""
    f = cv2.GaussianBlur(felt, (0, 0), 1.2).astype(np.float32)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1)
    k = (gx ** 2 + gy ** 2).argmax(2)[..., None]    # the colour channel with the strongest edge
    gx, gy = (np.take_along_axis(g, k, 2)[..., 0] for g in (gx, gy))
    shown = cv2.erode((felt.max(2) > 0).astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0)
    m = np.hypot(gx, gy) * shown
    return gx, gy, m, max(20.0, float(np.percentile(m[shown > 0], 80))) if shown.any() else np.inf


def rings(felt: np.ndarray) -> list[list[Ring]]:
    """The circles on the felt (1 px per mm), one list for each size that there is, clearest first. Chips are smaller than those looked for."""
    gx, gy, m, line = _edges(felt)
    if not np.isfinite(line):
        return []
    h, w = m.shape
    ys, xs = np.nonzero(m > line)
    ux, uy = gx[ys, xs] / m[ys, xs], gy[ys, xs] / m[ys, xs]
    around = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    c, s = np.cos(around), np.sin(around)

    def edge(x, y, r):
        hit = np.zeros(72, bool)
        for d in range(-3, 4):
            a, b = np.round(x + (r + d) * c).astype(int), np.round(y + (r + d) * s).astype(int)
            inside = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            a, b = a.clip(0, w - 1), b.clip(0, h - 1)
            hit |= inside & (m[b, a] > line) & (np.abs(gx[b, a] * c + gy[b, a] * s) > .9 * m[b, a])
        return float(hit.mean())

    def at(r):
        votes = np.zeros((h, w), np.float32)
        for q in (r, -r):
            a, b = np.round(xs + q * ux).astype(int), np.round(ys + q * uy).astype(int)
            inside = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            votes += np.bincount(b[inside] * w + a[inside], minlength=h * w).reshape(h, w)
        votes = cv2.GaussianBlur(votes, (0, 0), 1.5)
        y, x = np.nonzero((votes >= cv2.dilate(votes, np.ones((21, 21), np.uint8))) & (votes > 0))
        best = np.argsort(-votes[y, x])[:40]
        return [Ring(float(a), float(b), float(r), edge(a, b, r)) for a, b in zip(x[best], y[best])]
    found = [q for some in _each(at, range(28, 112, 2)) for q in some if q.seen >= .4]

    def alike(r, left):
        out = []
        for q in sorted((q for q in left if abs(q.r - r) <= 3), key=lambda q: -q.seen):
            if all(np.hypot(q.x - o.x, q.y - o.y) > 1.6 * r for o in out):
                out.append(q)
        return out
    # Betting places are of one size, and so are the places for side bets. First comes the size of which there are the most and the clearest.
    sizes = []
    while len(sizes) < 4:
        best = max((alike(r, found) for r in range(30, 110, 2)), key=lambda some: sum(max(0, q.seen - .7) for q in some), default=[])
        if not any(q.seen > CLEAR for q in best):
            break
        sizes.append([Ring(q.x - REACH, q.y - BEHIND, q.r, q.seen) for q in best if q.seen >= .5])
        r = float(np.median([q.r for q in best]))
        found = [q for q in found if abs(q.r - r) > 8]
    return sizes


def boxes(felt: np.ndarray) -> list[Ring]:
    """The four-sided betting places on the felt (1 px per mm), if there are at least two of one size."""
    gx, gy, m, line = _edges(felt)
    if not np.isfinite(line):
        return []
    high, wide = m.shape
    top, cell = int(BEHIND + 30), 3                 # the players' side only, and first in steps of 3 mm

    def along(n, a=None):
        """Edges that run across the direction n."""
        at = slice(None) if a is None else a
        return (m[at] > line) & (np.abs(gx[at] * n[0] + gy[at] * n[1]) > .93 * m[at])

    def sides(q):
        """How much of each side shows, for a box (x, y, width, height, turn in degrees)."""
        x, y, w, h, turn = q
        c, s, out = np.cos(np.radians(turn)), np.sin(np.radians(turn)), []
        deep = np.arange(-3, 4)[:, None]
        for n, length, half in (((c, s), h, w / 2), ((-s, c), w, h / 2)):
            u = np.linspace(3 - length / 2, length / 2 - 3, 24)
            for d in (half + deep, -half + deep):
                a, b = np.round(x + n[0] * d - n[1] * u).astype(int), np.round(y + n[1] * d + n[0] * u).astype(int)
                inside = (a >= 0) & (a < wide) & (b >= 0) & (b < high)
                out.append(float((inside & along(n, (b.clip(0, high - 1), a.clip(0, wide - 1)))).any(0).mean()))
        return out

    def good(q):
        each = sides(q)
        return sum(each) / 4 + min(each)

    def at(turn):
        """Rough places of boxes that are turned this far, by how much of their sides shows."""
        c, s, found = np.cos(np.radians(turn)), np.sin(np.radians(turn)), []
        size = int((wide + 200) / cell), int((high - top + 500) / cell)
        upright = np.array([[c, s, 0], [-s, c, 0]]) / cell
        upright[:, 2] = np.array(size) / 2 - upright[:, :2] @ (wide / 2, (high + top) / 2)
        back = cv2.invertAffineTransform(upright)

        def lines(n):
            near = cv2.dilate(along(n).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
            return (cv2.warpAffine(near, upright, size, flags=cv2.INTER_AREA) > 100).astype(np.float32)
        up, across, lengths = lines((c, s)), lines((-s, c)), range(60, 175, 9)
        up = {n: cv2.blur(up, (1, n // cell | 1)) for n in lengths}
        across = {n: cv2.blur(across, (n // cell | 1, 1)) for n in lengths}

        def shifted(im, dx, dy):
            return cv2.warpAffine(im, np.float32([[1, 0, -dx], [0, 1, -dy]]), size, flags=cv2.INTER_NEAREST)
        for w in lengths:
            for h in lengths:
                dx, dy = round(w / 2 / cell), round(h / 2 / cell)
                four = np.stack([shifted(up[h], dx, 0), shifted(up[h], -dx, 0), shifted(across[w], 0, dy), shifted(across[w], 0, -dy)])
                score = four.mean(0) + four.min(0)
                for _ in range(8):
                    j, i = np.unravel_index(score.argmax(), score.shape)
                    if score[j, i] < 1.1:
                        break
                    found.append((float(score[j, i]), *(back @ (i, j, 1)).tolist(), w, h, turn))
                    score[max(0, j - 10):j + 11, max(0, i - 10):i + 11] = 0
        return found
    rough = []
    for _, *q in sorted(sum(_each(at, range(0, 90, 5)), []), reverse=True):
        # Behind the dealer's cards lie the chip rack and more that has straight sides.
        if q[1] > BEHIND + 60 and len(rough) < 60 and all(np.hypot(q[0] - o[0], q[1] - o[1]) > 20 or abs(q[2] - o[2]) + abs(q[3] - o[3]) > 30 for o in rough):
            rough.append(q)

    def fitted(q):
        q, best = np.array(q, float), good(q)
        for step in (4, 2, 1):
            for _ in range(4):
                before = best
                for change in np.vstack([np.eye(5), -np.eye(5)]) * step:
                    now = good(q + change)
                    if now > best:
                        q, best = q + change, now
                if best == before:
                    break
        return q, sides(q)
    found = [(q, sorted(q[2:4]), float(np.mean(each)), min(each)) for q, each in map(fitted, rough)]

    def alike(size):
        """Boxes of this size, clearest first. A line has two edges, so the same box may come out a little larger or smaller."""
        out = []
        for q, own, seen, least in sorted(found, key=lambda f: -f[2] - f[3]):
            if np.abs(np.subtract(own, size)).max() <= 14 and seen >= .7 and least >= .4 and all(np.hypot(*(q[:2] - o[0][:2])) > 60 for o in out):
                out.append((q, own, seen, least))
        return out

    def whole(some):
        return [f for f in some if f[2] >= .93 and f[3] >= .8]
    best = max((alike(own) for _, own, _, _ in whole(found)), key=lambda some: sum(f[2] + f[3] for f in whole(some)), default=[])
    # Letters and pictures make a box now and then, but not the same one twice. Chips may lie on a side of the second.
    if sum(f[2] >= .85 and f[3] >= .5 for f in best) < 2:
        return []
    short, long = np.median([own for _, own, _, _ in whole(best)], 0)
    return [Ring(float(q[0] - REACH), float(q[1] - BEHIND), float(short / 2 + 8), seen, (float(short), float(long))) for q, _, seen, _ in best]


# -- rounds, seats and shoes --------------------------------------------------

@dataclass
class Seat:
    hand: tuple[float, float]       # mm, where its cards lie
    bet: tuple[float, float, float] # mm, the betting place: middle and radius
    printed: bool                   # a printed circle or box, not a guess
    share: float                    # of the rounds in which it had cards


@dataclass
class Shoe:
    start: float
    end: float
    rounds: int


def _groups(on: np.ndarray, hole: int = 0) -> list[tuple[int, int]]:
    """First and last index of each run of True, joined over gaps of up to `hole`."""
    k = np.nonzero(on)[0]
    if not len(k):
        return []
    cut = np.nonzero(np.diff(k) > hole + 1)[0]
    return list(zip(k[np.r_[0, cut + 1]].tolist(), k[np.r_[cut, len(k) - 1]].tolist()))


@dataclass
class Play:
    row: tuple[float, float]        # mm, how far the dealer's cards reach left and right
    hands: np.ndarray               # cells where players' cards come and go with the dealer's
    dealt: np.ndarray               # per picture: a round is on
    active: np.ndarray              # per picture: cards lie where they do in a round
    spread: np.ndarray              # per picture: far more cards than a round has


def play(table: Table) -> Play:
    """Finds the pictures in which a round is on. `without_spreads` then takes out the decks that are laid out in between."""
    y, w, near = table.y, table.white, np.abs(table.x[0]) < 480
    line = w[:, :, near][:, np.abs(y[:, 0]) < 25].mean(1) > .6      # which part of the dealer's row is covered
    xs = table.x[0][near]
    up = line[:, np.abs(xs) < 30].mean(1) > .5
    come = line[up].mean(0) - line[~up].mean(0)
    middle = int(np.abs(xs).argmin())
    a, b = next((g for g in _groups(come > .02, 3) if g[0] <= middle <= g[1]), (middle - 7, middle + 7))
    left, right = float(min(xs[a], -60.) - 15), float(max(xs[b], 60.) + 15)
    row = (np.abs(y) < ROW) & (table.x > left) & (table.x < right)
    dealer = table.area(row)
    up = dealer > .6
    hands = (w[up].mean(0) - w[~up].mean(0) > .04) & ~row & (y > -ROW) & (y < 480) & (np.abs(table.x) < 640)
    players = table.area(hands)
    dealt = up & (players >= .6)
    if dealt.sum() < 5:
        raise NotFound("no rounds were found: cards for the dealer and for a player at the same time")
    return Play((left, right), hands, dealt, up | (players >= .6), np.zeros(len(w), bool))


def without_spreads(table: Table, found: Play, at: list[Seat]) -> Play:
    """The same, now that the seats are known, and without what is no round.

    After a shoe the cards are often laid out face up: a ribbon that is wider than any hand and lies between the seats too.
    A few hands that were split again and again look just like that, but then the dealer has a card and the other seats have theirs."""
    home, card, each = _home(table, at), _first_card_down(table), _held(table, at)
    between = (table.y > ROW) & (table.y < 400) & (np.abs(table.x) < 500)
    t, row = table.times, (np.abs(table.y) < ROW) & (table.x > found.row[0]) & (table.x < found.row[1])
    dealer, players = table.area(row) > .6, table.area(home & found.hands) > .6
    # On a full table there is little between the seats. But cards for everyone and none for the dealer is no round either.
    many = (table.area(between & ~home) > 3) | (table.area(between) > 7) & ~dealer
    spread = np.zeros(len(many), bool)
    for i in np.nonzero(many)[0]:
        _, _, stats, _ = cv2.connectedComponentsWithStats((table.white[i] & between).astype(np.uint8))
        spread[i] = (stats[1:, cv2.CC_STAT_WIDTH] * CELL > 420).any()
    seen = _groups(spread, 1)
    spread[:] = False
    for a, b in seen:
        # It lies there for a while; two hands that touch do not. A picture shown over the film covers everything.
        hands = card[a:b + 1].mean() >= .5 and each[a:b + 1].mean() >= .8 and np.median(table.area(between)[a:b + 1]) < 25
        if b - a >= 2 and not hands:
            spread[a:b + 1] = True
    for a, b in _groups(dealer | players | spread, 2):
        k = np.nonzero(spread[a:b + 1])[0]
        if len(k):                  # laid out bit by bit, and handled until the table is clear again
            spread[a:b + 1] = t[a:b + 1] >= t[a + k[0]] - 40
    return Play(found.row, found.hands, dealer & players & ~spread, (dealer | players) & ~spread, spread)


def _arc_middle(places) -> np.ndarray | None:
    """The middle of the arc that three or more betting places lie on, if they do lie on one."""
    if len(places) < 3:
        return None
    p = np.array(places, float)
    a = np.column_stack([2 * p, np.ones(len(p))])
    (x, y, _), _, rank, _ = np.linalg.lstsq(a, (p ** 2).sum(1), rcond=None)
    r = np.hypot(*(p - (x, y)).T)
    return np.array([x, y]) if rank == 3 and y < p[:, 1].min() and 250 < r.mean() < 3000 and r.std() < 25 else None


def _first_cards(table: Table, found: Play) -> list[np.ndarray]:
    """For each round, the players' cells that were covered while it was being dealt."""
    out = []
    for a, b in _rounds(table, found):
        out.append(table.white[a:min(b, a + 4) + 1].any(0) & found.hands)
    return out


def _rounds(table: Table, found: Play) -> list[tuple[int, int]]:
    """First and last picture of each round, as far as rounds can be told apart in pictures seconds apart."""
    return [g for g in _groups(found.active) if found.dealt[g[0]:g[1] + 1].any()]


def _inward(middle, x: float, y: float) -> np.ndarray:
    """From a place at the table towards the middle of the arc that the places lie on."""
    d = (middle if middle is not None else np.array([x, y - 1000.])) - (x, y)
    return d / np.hypot(*d)


def _beside(q: Ring, x: float, y: float, r: float) -> bool:
    """A clear circle of another size right next to the one at (x, y), and not around the same middle."""
    return q.seen > CLEAR and abs(q.r - r) > 8 and .6 * r < np.hypot(q.x - x, q.y - y) < 130


def _main_bets(sizes: list[list[Ring]], peaks) -> list[Ring]:
    """The size of circle that the main bets go in: straight behind the cards. Those for side bets lie beside a larger one."""
    for some in sizes:
        clear = [q for q in some if q.seen > CLEAR]
        if sum(any(o.r > 1.25 * q.r and _beside(o, q.x, q.y, q.r) for size in sizes for o in size) for q in clear) > .5 * len(clear):
            continue
        places = [q for q in some if q.y > 60 and abs(q.x) < 800]
        # A set that is nowhere clear is made of letters, chips and other things that are round by chance.
        sure = [q for q in places if q.seen > CLEAR]
        if len(sure) < len(places) / 3:
            continue
        middle, side = _arc_middle([(q.x, q.y) for q in sure]), []
        for q in sure:
            u = _inward(middle, q.x, q.y)
            near = [(np.hypot(*d), abs(d[0] * u[1] - d[1] * u[0])) for d in (np.array([x - q.x, y - q.y]) - 130 * u for _, x, y in peaks)]
            off, sideways = min(near, default=(np.inf, 0))
            if off < 115:
                side.append(sideways)
        if side and np.median(side) < SIDEWAYS:
            if middle is None:
                return places
            # One that is half hidden and lies off the line of the others is a player's own chips.
            far = np.median([np.hypot(q.x - middle[0], q.y - middle[1]) for q in sure])
            return [q for q in places if q.seen > CLEAR or abs(np.hypot(q.x - middle[0], q.y - middle[1]) - far) < 30]
    return []


def _betting_places(sizes: list[list[Ring]], boxed: list[Ring], peaks) -> list[Ring]:
    """Circles or boxes. If the felt has both, the main bets go in the circles that lie inside the boxes, or else in the larger of the two."""
    round_, square = _main_bets(sizes, peaks), _main_bets([boxed], peaks)
    if not round_ or not square:
        return round_ or square
    if sum(q.seen > CLEAR for q in round_) < len(square) / 2:
        return square
    apart = np.median([min(np.hypot(q.x - o.x, q.y - o.y) for o in square) for q in round_])
    inside = apart < square[0].sides[0] / 3
    return round_ if inside or np.pi * round_[0].r ** 2 > np.prod(square[0].sides) else square


def seats(table: Table, found: Play, sizes: list[list[Ring]], boxed: list[Ring] = ()) -> list[Seat]:
    firsts = _first_cards(table, found)
    n = len(firsts)
    heat = cv2.GaussianBlur(np.sum(firsts, 0).astype(np.float32), (0, 0), 20 / CELL) / n
    top = (heat >= cv2.dilate(heat, np.ones((23, 23), np.uint8))) & (heat > .04) & (table.y > 30)
    peaks = sorted(((float(heat[k]), float(table.x[k]), float(table.y[k])) for k in zip(*np.nonzero(top))), reverse=True)
    places = _betting_places(sizes, list(boxed), peaks)
    middle = _arc_middle([(q.x, q.y) for q in places] if places else [(x, y) for _, x, y in peaks])

    def inward(x, y):
        return _inward(middle, x, y)

    def first_card(x, y):
        """Hands grow towards the dealer, so the first card is the one furthest out."""
        i, j = int((y + REACH) / CELL), int((x + REACH) / CELL)
        dx, dy = inward(x, y)
        far = 0.0
        while often[int(np.clip(i - (far + CELL) * dy / CELL, 0, len(often) - 1)), int(np.clip(j - (far + CELL) * dx / CELL, 0, len(often) - 1))] > .5 * often[i, j]:
            far += CELL
            if far > 100:
                return x, y
        far -= CARD_H / 2 - CELL / 2
        return (float(x - far * dx), float(y - far * dy)) if far > -CARD_H / 2 else (x, y)
    often = np.mean(firsts, 0)
    out, used = [], set()
    for h, x, y in peaks:
        reach = [(float(np.hypot(*(np.array([q.x, q.y]) + 130 * inward(q.x, q.y) - (x, y)))), k) for k, q in enumerate(places)]
        off, k = min(reach, default=(np.inf, -1))
        if off < 115:
            if k in used:           # a second hand, or cards that have slid
                continue
            used.add(k)
            q = places[k]
            out.append(Seat(first_card(x, y), (q.x, q.y, q.r), True, 0))
        elif all(np.hypot(x - s.hand[0], y - s.hand[1]) > 130 for s in out) and not any(np.hypot(q.x - x, q.y - y) < 130 for q in places):
            (a, b), (dx, dy) = first_card(x, y), inward(x, y)
            out.append(Seat((a, b), (float(a - 118 * dx), float(b - 118 * dy), 45.0), False, 0))
    for s in out:
        near = np.hypot(table.x - s.hand[0], table.y - s.hand[1]) < 65
        s.share = float(np.mean([f[near].sum() * CELL ** 2 > .5 * CARD for f in firsts]))
    # Seats with hardly any cards are hands that were split into the space between two others.
    out = [s for s in out if s.share >= (.08 if s.printed else .2)]
    if not out:
        raise NotFound("cards were found, but no place where a player's cards lie round after round")
    return sorted(out, key=lambda s: -s.hand[0])        # spot 1 is on the dealer's left, so on the right of the picture


def _home(table: Table, at: list[Seat], reach: float = 100) -> np.ndarray:
    return np.min([np.hypot(table.x - s.hand[0], table.y - s.hand[1]) for s in at], 0) < reach


def _first_card_down(table: Table) -> np.ndarray:
    """Per picture: how much of the place of the dealer's first card is covered."""
    return table.white[:, (np.abs(table.x) < 30) & (np.abs(table.y) < 40)].mean(1)


def _held(table: Table, at: list[Seat]) -> np.ndarray:
    """Per picture and seat: it has at least half a card."""
    return np.stack([table.white[:, np.hypot(table.x - s.hand[0], table.y - s.hand[1]) < 65].sum(1) * CELL ** 2 > .5 * CARD for s in at], 1)


@dataclass
class Break:
    """A stretch between two rounds that may have been a shuffle."""
    start: float
    end: float
    spread: bool                    # the cards were laid out in between, as after a shoe
    sure: bool
    emptied: bool = False           # the pile of played cards was gone after it


def _fell(v: np.ndarray) -> tuple[list[int], float]:
    """Where a row of numbers that keeps rising falls back at once to where it began, and how much else it falls, against all its rises."""
    out, begin = [], 0
    for k in range(1, len(v)):
        if k - begin >= 3:
            top = np.sort(v[begin:k])[-2]           # one round with an arm across it says nothing
            if top >= PILE and v[k] < .3 * top:
                out.append(k)
                begin = k
    step = np.diff(v)
    down = np.where(step < 0, -step, 0)
    down[[k - 1 for k in out]] = 0
    return out, float(down.sum() / (step.clip(0).sum() + 1e-9))


def emptied(shots: Shots, moved: list[Period], table: Table, found: Play, at: list[Seat]) -> list[int]:
    """The first picture of each round before which the pile of played cards was taken away. Those are shuffles, even if they were cut out of the film.

    The dealer puts the cards of each round on a pile beside the play. There the picture keeps growing away from how it looked
    in the first round, and after a shuffle it is back to that at once. Nothing else on the table does that. The shoe does, the other way round.
    The film has to start with a fresh shoe."""
    rounds = [g for g in _rounds(table, found) if g[1] - g[0] >= 2]
    if len(rounds) < 6:
        return []
    step, best = 12, (STRAY, [])
    w, h = shots.size
    xs, ys = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    places = _map(table.to_mm, np.stack([xs, ys], -1).reshape(-1, 2)).reshape(*xs.shape, 2)
    # Where hands lie, or the dealer's cards, the picture changes with every round.
    cards = found.hands | _home(table, at, 150) | (np.abs(table.y) < ROW) & (np.abs(table.x) < LONG)
    far = cv2.distanceTransform((~cards).astype(np.uint8), cv2.DIST_L2, 5) * CELL
    i, j = (((places[..., k] + REACH) / CELL).astype(int).clip(0, len(far) - 1) for k in (1, 0))
    far = np.where(np.abs(places).max(-1) < REACH, far[i, j], REACH)
    mm = np.hypot(*(places[:, 1:] - places[:, :-1]).transpose(2, 0, 1)) / step         # mm in a px, there
    far = far / np.column_stack([mm, mm[:, -1]])
    windows = w // 20, w // 10

    def look(g):
        some = [cv2.warpAffine(shots.picture(i), _at(moved, shots.times[i]).move, shots.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE) for i in range(g[0], g[1] + 1)]
        # Two sizes of window, as a pile that is put back somewhere else needs a wide one and a small pile a narrow one.
        return [np.median([cv2.blur(im, (n, n))[::step, ::step] for im in some], 0) for n in windows]
    for n, views in zip(windows, zip(*_each(look, rounds))):
        views = np.stack(views)
        off = np.abs(views - views[0]).mean(-1)[:, (far > n / 2) & (places[..., 1] < 150)]
        same = {}
        for v in off.T:
            falls, stray = _fell(v)
            if falls:
                same.setdefault(tuple(falls), []).append(stray)
        for falls, stray in same.items():
            if len(stray) >= 3 and sorted(stray)[2] < best[0]:      # a pile covers more than one place
                best = sorted(stray)[2], list(falls)
    return [rounds[k][0] for k in best[1]]


def shoes(table: Table, found: Play, at: list[Seat], fresh: list[int] = ()) -> tuple[list[Shoe], list[Break], list[tuple[float, float]]]:
    """Stretches of play with a shuffle between them, the pauses that were or may have been one, and what looked like cards but not like a round.

    `fresh` holds the first pictures of rounds before which the pile of played cards was gone, see `emptied`."""
    t, home = table.times, _home(table, at)
    found = without_spreads(table, found, at)
    round_on = found.dealt
    busy = _groups(found.active)
    # Hands that shuffle or tidy can pass for cards for a moment, but not for as long as a round takes.
    real = [k for k, (a, b) in enumerate(busy) if round_on[a:b + 1].sum() >= (2 if t[b] - t[a] >= 8 else 3)]
    if not real:
        raise NotFound("no whole round was found")
    # Chips that are counted out on the felt lie at one seat or two, and none of them for long where the dealer's first card goes.
    card, each = _first_card_down(table), _held(table, at)
    used = {k: int(each[a:b + 1][round_on[a:b + 1]].any(0).sum()) for k, (a, b) in enumerate(busy) if k in real}
    odd = [k for k in real if 2 * used[k] < np.median(list(used.values())) and card[busy[k][0]:busy[k][1] + 1].mean() < .3]
    real = [k for k in real if k not in odd]
    cards = table.area(home & found.hands) >= .6

    def belongs(k, pause):
        a, b = busy[k]
        return pause < 30 and round_on[a:b + 1].any() or pause < 15 and cards[a:b + 1].sum() >= 3
    breaks = []
    for p, q in zip(real[:-1], real[1:]):
        on = np.nonzero(round_on)[0]
        last, new = on[on <= busy[p][1]][-1], on[on >= busy[q][0]][0]
        gap = float(t[new] - t[last])
        quiet = float(np.diff(t[[last, *(np.nonzero(found.active[last:new + 1])[0] + last), new]]).max())
        spread = bool(found.spread[last:new].any())
        gone = any(busy[p][1] < i <= busy[q][0] for i in fresh)
        if gone or gap >= MAYBE_BREAK and (spread or quiet >= MAYBE_BREAK):
            breaks.append((p, q, Break(float(t[last]), float(t[new]), spread, gone or spread or quiet >= SURE_BREAK or gap >= 1.5 * SURE_BREAK, gone)))
    cuts = [(p, q) for p, q, b in breaks if b.sure]
    out = []
    until = -1                                      # the last run that the shoe before took
    for p, q, beyond in zip([real[0], *(q for _, q in cuts)], [*(p for p, _ in cuts), real[-1]], [*(q for _, q in cuts), len(busy)]):
        # The first or last round may have been half hidden, so that it did not pass for one.
        while p - 1 > until and belongs(p - 1, t[busy[p][0]] - t[busy[p - 1][1]]) and not found.spread[busy[p - 1][0]:busy[p][0]].any():
            p -= 1
        while q + 1 < beyond and belongs(q + 1, t[busy[q + 1][0]] - t[busy[q][1]]) and not found.spread[busy[q][1]:busy[q + 1][1] + 1].any():
            q += 1
        until = q
        i, j = busy[p][0], busy[q][1]
        before = np.nonzero(found.spread[:i])[0]
        begin = max(0.0, t[i] - LEAD, t[before[-1]] + 4 if len(before) else 0.0, out[-1].end if out else 0.0)
        out.append(Shoe(round(float(begin), 1), round(min(float(t[j]) + EVERY + TAIL, table.times[-1]), 1), sum(p <= k <= q for k in real)))
    # Too short for a round, it seemed, but there were cards for the dealer and a player.
    brief = [k for k, (a, b) in enumerate(busy) if k not in real and k not in odd and round_on[a:b + 1].sum() >= 2]
    strange = [(float(t[a]), float(t[b]) + EVERY) for a, b in (busy[k] for k in sorted(odd + brief)) if not any(s.start <= t[a] and t[b] <= s.end for s in out)]
    return out, [b for _, _, b in breaks], strange


# -- all of it ----------------------------------------------------------------

def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _questions(table: Table, places: list[Seat], stretches: list[Shoe], breaks: list[Break], strange: list[tuple[float, float]], decks: int, sizes: list[list[Ring]]) -> list[Question]:
    t = stretches[0].start
    ask = [Question("table", "Is the dealer at the box marked Dealer, and does every seat in use have its box and circle in the right place?", t)]
    if table.lopsided < 1.5:
        ask.append(Question("dealer", "It was hard to tell the dealer's side from the players' side. Is the box marked Dealer really the dealer's?", t))
    if table.alone < 30 or table.misfit > 2.5:
        ask.append(Question("scale", "Few cards lay alone and flat, so the camera's angle is uncertain. Do the drawn cards look like the real ones in size and slant?", t))
    for i, s in enumerate(places, 1):
        if not s.printed:
            ask.append(Question(f"bet {i}", f"No printed betting circle or box was found for seat {i}. Is its bet placed inside the drawn circle?", t))
        if s.share < .4:
            ask.append(Question(f"seat {i}", f"Seat {i} had cards in only {s.share:.0%} of the rounds. Is it a seat?", t))
    bets = [s.bet for s in places if s.printed]
    if any(r < SMALL or any(_beside(q, x, y, r) for some in sizes for q in some) for x, y, r in bets):
        ask.append(Question("side bets", "Some of the printed circles are for side bets, it seems. Is the main bet placed inside the yellow circle at every seat?", t))
    ask.append(Question("shuffles", "The count starts again only where a new shoe is listed here. Is every shuffle in the film marked, "
                        "even if the shuffle itself was cut out of the film?", t))
    for s in stretches:
        if s.rounds < FEW:
            ask.append(Question("play", f"From {_clock(s.start)} to {_clock(s.end)} there seem to be only {s.rounds} round{'s' * (s.rounds != 1)}, "
                                "with a long pause beside them. Were they part of the game?", s.start, s.end))
    each = 2.7 * (1 + sum(p.share for p in places))         # cards in a round, about
    for a, b in zip(stretches, stretches[1:]):
        if (a.rounds + b.rounds) * each < 52 * decks:
            ask.append(Question("shuffle", f"The {a.rounds} rounds before {_clock(a.end)} and the {b.rounds} after {_clock(b.start)} would fit in one shoe of {decks} decks. "
                                "Were the cards really shuffled in between?", a.end, b.start))
        elif any(d.emptied and not d.spread and a.start < d.start < d.end <= b.end for d in breaks):
            ask.append(Question("shuffle", f"The pile of played cards was gone between {_clock(a.end)} and {_clock(b.start)}, so the count starts again there. "
                                "Were the cards shuffled?", a.end, b.start))
        elif min(a.rounds, b.rounds) < FEW or not any(d.spread and a.start < d.start < d.end <= b.end for d in breaks):
            ask.append(Question("shuffle", f"No round was played from {_clock(a.end)} to {_clock(b.start)}, so the count starts again after it. Were the cards shuffled?", a.end, b.start))
    for d in breaks:
        if not d.sure and any(s.start < d.start and d.end < s.end for s in stretches):
            ask.append(Question("shuffle", f"Play paused from {_clock(d.start)} to {_clock(d.end)}. Were the cards shuffled?", d.start, d.end, "no"))
    for i, s in enumerate(stretches, 1):
        cards = s.rounds * each
        if cards > 52 * decks:
            ask.append(Question(f"shoe {i}", f"From {_clock(s.start)} to {_clock(s.end)} about {cards:.0f} cards were dealt, more than {decks} decks hold. "
                                "A shuffle may have been cut out of the film. Is this really one shoe?", s.start, s.end))
    for a, b in strange:
        ask.append(Question("no round", f"What lay on the table from {_clock(a)} to {_clock(b)} did not look like a round, so it is left out. Is that right?", a, b))
    return ask


def find(path, decks: int = 8, say=lambda text: None) -> FilmSetup:
    """Looks at the whole film and guesses its setup. Raises NotFound when there is too little to go on."""
    say("Looking through the film")
    setup = from_shots(look(path), recording_id(path), decks, say)
    setup.shoes = [[after_fade(path, a, b), b] for a, b in setup.shoes]
    return setup


def from_shots(shots: Shots, film: str = "", decks: int = 8, say=lambda text: None) -> FilmSetup:
    say("Checking whether the camera moved")
    moved = periods(shots, Steady(_reference(shots)))
    say("Working out the camera's angle from the cards")
    table = flatten(shots, moved)
    say("Finding the seats and shoes")
    found = play(table)
    sizes = rings(table.print)
    places = seats(table, found, sizes, boxes(table.print))
    say("Looking for shuffles")
    fresh = emptied(shots, moved, table, without_spreads(table, found, places), places)
    stretches, breaks, strange = shoes(table, found, places, fresh)
    notes = []
    size = np.array([shots.scale, shots.scale, 1])

    def view(p: Period) -> View:
        h = np.diag(size) @ np.vstack([p.move, [0, 0, 1]]) @ np.linalg.inv(table.to_mm)
        return View(round(p.start, 1), round(p.end, 1), (h / h[2, 2]).tolist())
    # Only moves in or before play matter, and a hand on the table can shake it afterwards.
    used = [p for p in moved if any(p.start < s.end and p.end > s.start for s in stretches)] or moved[:1]
    for p in used[1:]:
        inside = next((i for i, s in enumerate(stretches, 1) if s.start < p.start < s.end), None)
        notes.append(f"The camera moved at {_clock(p.start)}" + (f", during shoe {inside}. The view follows it" if inside else "") + ".")
    return FilmSetup(film, [round(v * shots.scale) for v in shots.size], [round(v, 1) for v in found.row],
                     [Place([round(v, 1) for v in s.hand], [round(v, 1) for v in s.bet], s.printed, round(s.share, 2)) for s in places],
                     [view(p) for p in used], [[s.start, s.end] for s in stretches], _questions(table, places, stretches, breaks, strange, decks, sizes), notes)
