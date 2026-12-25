"""Reads bets, stacked or spread out, from a camera that looks down at the table at a slant.

    r = BetReader(spots, view, faces)
    r.see(t, frame)          # every frame, unscaled BGR, 6 a second or more
    r.bets(before)           # when the first card of a round is confirmed: {spot: Bet}

Reading a pile takes far longer than a frame lasts, so `see` only keeps what a pile
looked like, and a pile is read on the side once somebody asks for it.

Each betting spot is first laid out as if seen from straight above. There the top
chip of every pile is a circle of known size, and its rings of colour give its
value. The pile's near side is then unrolled into a strip, in which every chip is
equally high at any camera angle. A small network counts the chips in the strip.
A second one (pile_net.py) looks at the whole pile, and pile.py draws chips under
the top one until the drawing looks like the picture. The three together give
the likely piles. Drawing needs a picture of the empty circle, which is collected
whenever no chips lie there; until then the networks read alone.

The networks have seen drawn chips only. What the chips of a table look like comes
from `faces`: one or more pictures of each value lying flat, as in table.json.
"""

from __future__ import annotations

import time
import weakref
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numba import njit

from . import pile_net
from .pile import BLUR, FAR_SIDE, THICK as ADDS, Drawn, PileDrawing, outline

CHIP, THICK = 39.4, 3.45            # mm: width and height of a usual casino chip
PX = 1.6                            # px per mm of the picture from above, the same as camera/reader.py
R = CHIP / 2 * PX
RINGS = 8
COLS, FACE, STEP, DEEP = 64, 10, 6, 14          # the strip: columns, rows on the top face, rows per chip, chips deep
SPREAD = np.deg2rad(82)
FAR = 9.5                           # a face that differs more than this from every photo is no chip (Lab units)
FAINT = 14.0                        # but up to here it may be one, so the place isn't known to be empty
FLANK = 1.0                          # how far round (radians) the colours of a chip's side are taken
LIGHTS = .8, 1.0, 1.25, 1.5
SHOWN = .55                         # least visible part of a face
EDGE = .7, 10.0                     # a chip's colour ends at its edge: on how much of its far side, and by how much at least (Lab units)
PLAIN = 4.5                         # a face as much like its photo as this may lie without such an edge, on a cloth or print of its own colour or against a card. It only counts where nothing else lies
WEAK = .75, 3.0                     # the least edge that it still needs where the map is wrong, or on the insurance line. There the corner of a playing card can be as much like a pale chip
WRONG = .045, .02                   # a map of the table is taken to be wrong once chips are wider or narrower than it says by the first, and right again below the second. On good maps, a seat's chips measure up to 4% off
CLEAR = 2.5                         # how much worse any other value must fit a new photo
SIZES, RESIZE = 3, .012             # chips measured before their size replaces the map's; a change of size worth starting anew for
SHADE, CHANGE = 2.0, 8.0             # cost of a chip lit unlike the one on top, and of another value below
HABIT = 8                           # earlier rounds that count as a player's habit
SURE = .5                           # a bet read with less certainty has no amount, only a guess
WAIT, NEAR, LATE = 8.0, 1.5, 2.0    # seconds before and after the first card in which a bet is looked for
BESIDE = 1.75                       # how far above the circle's middle chips still are a bet, in half heights
LINE = 2.2, 3.5                     # the insurance line, as distance above the circle's middle in its half heights
STILL = .25                         # seconds without movement before a pile can be read
KEEP = 20.0                         # seconds after which nobody asks for an earlier pile any more
DOUBT, STRIP = .05, .8               # added to a network's probability of a count, as it is never quite sure; weight of the strip network
# How much worse a drawing must be to be e times less likely depends on how true to these chips drawings are. So each table
# starts with these odds, and drawings that agree with the networks shift them to the left.
WORTH = np.array([90, 150, 250, 450, 800, 3000.])
ODDS, LEARN = np.array([.1, .2, .5, 1, 1, 1, .2]), .8          # the last: drawings are worth nothing, and the networks count alone
SINGLE, TELL = .8, .8                # how sure the strip network must be of a single chip for that to test the pile network; how much one such chip tells
SHORT = 700                         # a pile of n chips is e times less likely when the best drawing with n or fewer costs so much more than the best of all
RARE, NEVER = 4, .2                 # a value that never lay on top at this table: extra cost of it in a pile, and its odds
CHANCE = .2                         # how likely the networks would be to count as many chips as a drawing that is worth nothing
HEIGHTS, OTHERS = (3, 5), .3         # from these counts of the strip network on, drawings are trusted by what they were worth for such piles; how much piles of other heights tell
LEAN, LOOK = (120, 120), (4, 8, 12, 18, 24)       # mm that the camera may well stand from where the map puts it; numbers of piles after which its place is looked for
HEED, FIRST = np.array([(STRIP, 1), (1.6, .15)]), (1, .5)       # weights of the strip and the pile network; at some angles the second one counts far too many. And the odds to start with
MISSED = np.array([0, 0, .075, .15, .22, .3, .25])       # how often the right pile then isn't among the drawings at all
ALONE = .95, .85                     # the same for the networks by themselves, as long as the empty circle isn't known: where the map is right, and where it is wrong
ANOTHER = 1.0                        # a chip is e times less likely to have another value than the one above it
SAME = 8                            # two pictures show the same when no 4x4 px block differs more than this
EMPTY = 2, 9                        # least and most pictures of the empty circle behind the one that is used
MODEL = Path(__file__).with_name("bets.onnx")


@dataclass
class Spot:
    """A betting circle, in pixels of the frame."""
    x: float
    y: float
    rx: float
    ry: float


@dataclass
class Pile:
    options: list[tuple[float, list[float]]]        # (probability, values from bottom to top) for each likely pile
    foot: tuple[float, float]       # mm on the table
    box: tuple[int, int, int, int]
    face: float                     # how far the top is from its photo
    known: float = 1.0              # the probability that the truth is among the options

    @property
    def chips(self) -> list[float]:
        return max(self.options)[1]


@dataclass
class Bet:
    amount: float | None            # None: there are chips, but nobody can be sure what they come to
    confidence: float
    low: float
    high: float
    chips: list[float]              # bottom to top, pile by pile
    how: str                        # "stack", "flat" when every chip lies by itself, or "late" when it wasn't read in time
    box: tuple[int, int, int, int]  # x, y, width, height in the frame
    t: float
    guess: float | None = None      # the likeliest amount, however unsure. None when the piles weren't read at all


class View:
    """The camera, worked out from where four table points lie in the picture.

    corners: frame px of (0, 0), (width, 0), (width, height), (0, height), in mm on the
    table. y must run towards the camera. thick: mm that each chip adds to a pile, measured on
    a pile of known height in this camera's own picture (see `measure_thickness`).
    """

    corrected = False           # whether the reader itself found out how large the map's mm are

    def __init__(self, corners, size, frame=(1920, 1080), thick: float = THICK):
        self.thick = thick
        w, h = size
        H = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(corners)).astype(float)
        c = np.array(frame) / 2
        G = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1]]) @ H
        a, b = G[:, 0], G[:, 1]
        # Both table directions are equally long and at right angles. Least squares over the two for the lens.
        A = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        B = -np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
        f2 = float(A @ B / (A @ A)) if A @ A > 0 else -1
        if f2 <= 0:
            raise ValueError("these four points do not fit a camera looking at a flat table")
        K = np.array([[f2 ** .5, 0, c[0]], [0, f2 ** .5, c[1]], [0, 0, 1]])
        M = np.linalg.inv(K) @ H
        M /= (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
        up = np.cross(M[:, 0], M[:, 1])
        if (np.linalg.inv(np.c_[M[:, 0], M[:, 1], up]) @ -M[:, 2])[2] < 0:
            up = -up
        self.P = K @ np.c_[M[:, 0], M[:, 1], up, M[:, 2]]

    def scaled(self, times: float) -> View:
        """The same camera over a map whose mm are so many times larger."""
        v = copy(self)
        v.corrected = times != 1
        v.P = self.P / (times, times, times, 1)
        return v

    def camera(self) -> np.ndarray | None:
        """Where the camera stands, in mm on and above the table. None when it is too far off to say."""
        P = self.P[:, :3]
        return -np.linalg.solve(P, self.P[:, 3]) if abs(np.linalg.det(P)) > 1e-9 else None

    def height(self) -> float:
        camera = self.camera()
        return np.inf if camera is None else abs(camera[2])

    def seen_from(self, place) -> View:
        """The same map with the camera standing elsewhere above it: piles then rise in another direction in the picture."""
        v = copy(self)
        v.P = self.P.copy()
        v.P[:, 2] = -(self.P[:, 0] * place[0] + self.P[:, 1] * place[1] + self.P[:, 3]) / place[2]
        return v

    def part(self, corner) -> View:
        """The same camera for a part of its picture whose top left pixel is `corner`."""
        v = copy(self)
        v.P = np.array([(1, 0, -corner[0]), (0, 1, -corner[1]), (0, 0, 1)]) @ self.P
        return v

    def pixel(self, p) -> np.ndarray:
        """Frame px of points (x, y, height) in mm."""
        p = np.atleast_2d(np.asarray(p, float))
        q = np.c_[p, np.ones(len(p))] @ self.P.T
        return q[:, :2] / q[:, 2:]

    def table(self, xy, height: float = 0) -> np.ndarray:
        """The point in mm that a pixel shows, on a plane so high above the table."""
        q = np.linalg.solve(np.c_[self.P[:, 0], self.P[:, 1], self.P[:, 2] * height + self.P[:, 3]], np.array([*xy, 1.0]))
        return np.array([*(q[:2] / q[2]), height])


class Face:
    """What one value looks like from above: the colour of each ring, in several lights, and of the rim."""

    def __init__(self, value: float, patch: np.ndarray):
        """patch: BGR, a chip 62 to 63 px wide in the middle, seen from straight above."""
        lab = to_lab(patch)
        c = (patch.shape[0] - 1) / 2
        r = np.hypot(*(np.mgrid[:patch.shape[0], :patch.shape[1]] - c))
        self.value, self.patch = float(value), patch
        # The camera's exposure moves when a white sleeve or many cards come into view.
        self.rings = [np.array([q[m].mean(0) for m in ((r >= R * i / RINGS * .94) & (r < R * (i + 1) / RINGS * .94) for i in range(RINGS))])
                      for q in (to_lab(np.clip(patch * light, 0, 255)) for light in LIGHTS)]
        self.rim = palette(lab[(r > R * .72) & (r < R * .92)])


    def scaled(self, times: float) -> Face:
        """The face in a photo in which the chip is so many times too wide. What the photo cuts off is made up from its margin."""
        c = (self.patch.shape[0] - 1) / 2 * (1 - times)
        return Face(self.value, cv2.warpAffine(self.patch, np.float32([(times, 0, c), (0, times, c)]), self.patch.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))


def to_lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def palette(lab):
    """The few colours of a rim, with how much there is of each."""
    k = 3
    cv2.setRNGSeed(1)
    _, l, c = cv2.kmeans(np.float32(lab), k, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
    return c, np.bincount(l.ravel(), minlength=k) / len(l)


def faces_from_table(table) -> list[Face]:
    """From a countwatch.camera.table.Table with photos from above."""
    return [Face(float(name), look.patch) for name, views in table.looks.items() for look in views["top"]]


def cut_face(frame, view: View, xy, height: float = 0, size: int = 61) -> np.ndarray:
    """The chip face centred at a pixel, as seen from above."""
    m = view.table(xy, height)
    side = (np.arange(size) - size // 2) / PX
    gx, gy = np.meshgrid(m[0] + side, m[1] + side)
    p = view.pixel(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, height)]).reshape(size, size, 2).astype(np.float32)
    return cv2.remap(frame, p[..., 0], p[..., 1], cv2.INTER_LINEAR)


def find_face(frame, view: View, xy, highest: int = 25) -> np.ndarray:
    """As cut_face for a chip near a pixel, on a pile of any height. For making `faces` from a frame of the table.

    A chip's rings are even all the way round only when cut out at the right place and size.
    """
    r = np.hypot(*(np.mgrid[:61, :61] - 30.0))
    rings = [(r >= a) & (r < a + 2) for a in range(8, 30, 2)]

    def uneven(x, y, h):
        lab = to_lab(cut_face(frame, view, (x, y), h)) * (.5, 1, 1)
        return sum(m.sum() * np.median(np.abs(lab[m] - np.median(lab[m], 0)), 0).sum() for m in rings) - 250 * _edge(lab, r)

    best = min((uneven(xy[0] + dx, xy[1] + dy, h), dx, dy, h) for h in range(0, highest * 4, 12) for dx in range(-6, 7, 3) for dy in range(-6, 7, 3))
    _, x, y, h = best
    best = min((uneven(xy[0] + x + dx, xy[1] + y + dy, h + dh), x + dx, y + dy, max(h + dh, 0)) for dh in (-6, 0, 6) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2))
    return cut_face(frame, view, (xy[0] + best[1], xy[1] + best[2]), best[3])


def _edge(lab, r) -> float:
    """How sharply the picture changes at a chip's outline."""
    upper = np.mgrid[:61, :61][0] < 36          # below lies the pile's own side
    a, b = lab[(r > 27) & (r < 30.3) & upper], lab[(r > 32) & (r < 35) & upper]
    return float(np.abs(np.median(a, 0) - np.median(b, 0)).sum())


_r = np.hypot(*np.mgrid[-16:17, -16:17]) * 2          # the search runs at half size
_KERNELS = [((_r >= R * i / RINGS * .94) & (_r < R * (i + 1) / RINGS * .94)).astype(np.float32) for i in range(RINGS)]
_AREA = np.array([k.sum() for k in _KERNELS], np.float32)
_full = np.hypot(*np.mgrid[-32:33, -32:33])
_RING = np.floor(_full / (R / RINGS * .94)).astype(np.int64)       # the ring that each pixel lies in; RINGS and more is outside


@njit(cache=True, nogil=True)
def _nearest_face(sums, seen, refs, area, cost, face, part, FAR):
    """For chips centred at every pixel: the face whose rings differ least from the picture's, and by how much. 1e3 when that is too much for a chip."""
    rings, h, w = seen.shape
    mean = np.empty((rings, 3), np.float32)
    for j in range(h):
        for i in range(w):
            total = np.float32(0)
            for k in range(rings):
                total += seen[k, j, i]
                for c in range(3):
                    mean[k, c] = sums[k, j, i, c] / max(seen[k, j, i], np.float32(1))
            total = max(total, np.float32(1))
            part[j, i], cost[j, i] = total / area, 1e3
            extra = 6 * (1 - part[j, i])
            if part[j, i] < SHOWN or extra > FAR:
                continue
            least = (FAR - extra) ** 2 * total * 1.0001
            for f in range(len(refs)):
                far = np.float32(0)
                for k in range(rings):
                    far += ((mean[k, 0] - refs[f, k, 0]) ** 2 + (mean[k, 1] - refs[f, k, 1]) ** 2 + (mean[k, 2] - refs[f, k, 2]) ** 2) * seen[k, j, i]
                    if far >= least:
                        break
                else:
                    least, cost[j, i], face[j, i] = far, np.sqrt(far / total) + extra, f


@njit(cache=True, nogil=True)
def _ring_difference(picture, weight, ring, ref):
    much, total = 0.0, 0.0
    for j in range(ring.shape[0]):
        for i in range(ring.shape[1]):
            k = ring[j, i]
            if k < len(ref):
                w = weight[j, i]
                total += w
                much += w * (abs(picture[j, i, 0] - ref[k, 0]) + abs(picture[j, i, 1] - ref[k, 1]) + abs(picture[j, i, 2] - ref[k, 2]))
    return much / max(total, 1)


def median(pictures) -> np.ndarray:
    """The median of a few pictures, as np.median gives it but several times faster."""
    a = list(pictures)
    for end in range(len(a) - 1, len(a) // 2 - 1, -1):          # the largest to the end, until the middle is reached
        for k in range(end):
            a[k], a[k + 1] = cv2.min(a[k], a[k + 1]), cv2.max(a[k], a[k + 1])
    half = len(a) // 2
    if len(a) % 2:
        return a[half]
    low = a[0]
    for q in a[1:half]:
        low = cv2.max(low, q)
    return ((low.astype(np.uint16) + a[half]) // 2).astype(np.uint8)


class Network:
    """How many chips a strip shows. Gives the probability of 1 to 12."""

    def __init__(self, model=MODEL, threads: int = 2):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])

    def __call__(self, strip: np.ndarray) -> np.ndarray:
        s = self.net.run(None, {"strip": strip.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]
        p = np.exp(s - s.max())
        return p / p.sum()


def unroll(frame, view: View, centre, height: float = 0, size: float = 1.0) -> np.ndarray:
    """The near side of a pile whose top face is centred at the pixel `centre`."""
    m = view.table(centre, height)
    o, a, b, z = view.pixel([m, m + (CHIP / 2, 0, 0), m + (0, CHIP / 2, 0), m + (0, 0, view.thick)])
    a, b, z = a - o, b - o, z - o
    near = np.arctan2(*(np.linalg.solve(np.c_[a, b], -z)[::-1]))
    phi = near + np.linspace(SPREAD, -SPREAD, COLS)
    r = np.r_[np.linspace(.7, 1, FACE, endpoint=False), np.ones(STEP * DEEP)] * size * CHIP / 2
    below = np.r_[np.zeros(FACE), (np.arange(STEP * DEEP) + .5) / STEP] * view.thick
    x, y = m[0] + np.outer(r, np.cos(phi)), m[1] + np.outer(r, np.sin(phi))
    if not view.corrected:                      # `thick` was measured with rows that take no heed of that what lies lower looks smaller
        ring = size * (np.outer(np.cos(phi), a) + np.outer(np.sin(phi), b))
        p = np.float32([centre + ring * q for q in np.linspace(.7, 1, FACE, endpoint=False)] + [centre + ring - z * (k + .5) / STEP for k in range(STEP * DEEP)])
        return cv2.remap(frame, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = np.float32(view.pixel(np.stack([x, y, np.repeat(height - below[:, None], COLS, 1)], -1).reshape(-1, 3)).reshape(-1, COLS, 2))
    return cv2.remap(frame, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def flank(frame, view: View, centre, size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """How the side of the top chip looks: angles on the table, and the colour (BGR) there."""
    m = view.table(centre)
    o, a, b, z = view.pixel([m, m + (CHIP / 2, 0, 0), m + (0, CHIP / 2, 0), m + (0, 0, view.thick)])
    near = np.arctan2(*(np.linalg.solve(np.c_[a - o, b - o], o - z)[::-1]))
    off = np.linspace(SPREAD, -SPREAD, COLS)
    use = np.abs(off) < FLANK                   # further round, the side is too thin to be seen
    return (near + off)[use], unroll(frame, view, centre, size=size)[FACE:FACE + STEP // 2, use].mean(0)


def measure_thickness(view: View, counter, known) -> float:
    """The `thick` at which the counter best agrees with piles of known height.

    known: (frame, pixel of the top chip's middle, chips) for a dozen piles or more.
    """
    def fit(thick):
        view.thick = thick
        return sum(np.log(counter(unroll(frame, view, np.asarray(at)))[n - 1] + .02) for frame, at, n in known)

    before = view.thick
    try:
        return max(np.arange(2.8, 5.6, .1), key=fit).round(1)
    finally:
        view.thick = before


class Trust:
    """How far to believe the drawings, learned from the piles of one table. It goes on when the camera is moved or a new shoe starts."""

    def __init__(self):
        self.odds = np.log(np.outer(FIRST, ODDS))[None].repeat(len(HEIGHTS) + 1, 0)       # [height, weights of the networks, worth of the drawings]
        self.sizes: deque = deque(maxlen=60)        # how wide chips are, as a multiple of what the map says
        self.wrong = False                          # whether they say that the map is wrong
        self.mapped = np.log(ODDS[:-1])             # what drawings are worth as long as it is right, see `weigh_mapped`
        self.lean = 0.0, 0.0                        # mm that the camera stands from where the map puts it
        self.piles: deque = deque(maxlen=LOOK[-1])  # pictures of the last piles, for finding that out
        self.seen = 0
        self.short: deque = deque(maxlen=30)        # how much worse single chips are drawn than with others below, where none are
        self.top: Counter = Counter()               # how often each value was on top
        self.photos: dict[float, tuple] = {}        # faces cut from the film itself, at that size, and their flanks
        self.learned: deque = deque(maxlen=20)      # the last piles learned from, as one that lies there for long tells no more
        self.map: np.ndarray | None = None          # the map of the table that the sizes, the place and the photos were learned with

    def start(self, view: View) -> None:
        """What was learned about the picture is worth nothing once the camera was moved."""
        if self.map is not None and not np.allclose(self.map, view.P):
            self.sizes.clear()
            self.piles.clear()
            self.photos.clear()
            self.lean, self.seen, self.wrong = (0.0, 0.0), 0, False
        self.map = view.P

    def new(self, at, counts) -> bool:
        """Whether this pile wasn't learned from before."""
        n = int(counts[0].argmax())
        if any(np.hypot(at[0] - x, at[1] - y) < 3 and n == k for x, y, k in self.learned):
            return False
        self.learned.append((*at, n))
        return True

    def count(self, counts, learn: bool = True) -> np.ndarray:
        """The probability of every count, from the networks alone. A single chip is hard to miscount for the strip network, so there it shows
        whether the pile network sees too many at this table."""
        if len(counts) == 1:
            return counts[0]
        both = np.array([np.prod([(p + DOUBT) ** w for p, w in zip(counts, heed)], 0) for heed in HEED])
        both /= both.sum(1, keepdims=True)
        if learn and counts[0][0] > SINGLE:
            self.odds += TELL * np.log([.2 + .8 * counts[1][0], .5])[None, :, None]        # it may be right where the strip network isn't; and by chance
            self.odds -= self.odds.max((1, 2), keepdims=True)
        heeded = np.exp(self.odds[self.height(counts)]).sum(1)
        return heeded @ both / heeded.sum()

    def sees(self, counts) -> bool:
        """Whether the pile network has the chips of this table's piles in the right places."""
        first, second = np.exp(self.odds[self.height(counts)]).sum(1)
        return first > second

    @staticmethod
    def height(counts) -> int:
        return int(np.searchsorted(HEIGHTS, counts[0].argmax() + 1, "right"))

    def weigh_mapped(self, drawn, counts, at) -> tuple[np.ndarray, float]:
        """The same as `weigh` for a map that is right. Drawings then deserve more trust than `weigh` gives them, and are worth the same for all heights."""
        cost, n = np.array([d.cost for d in drawn]), np.array([len(d.chips) - 1 for d in drawn])
        others = np.array([sum(a != b for a, b in zip(d.chips, d.chips[1:])) for d in drawn])
        net = np.prod([(p[n] + DOUBT) ** w for p, w in zip(counts, HEED[0])], 0) * np.exp(-ANOTHER * others)
        fit = np.exp(-(cost - cost.min())[None] / WORTH[:, None])
        both = fit / fit.sum(1, keepdims=True) * net
        likely = np.log(both.sum(1))
        now = np.exp(self.mapped + likely - (self.mapped + likely).max())
        now /= now.sum()
        if not any(np.hypot(at[0] - x, at[1] - y) < 3 and drawn[0].chips == chips for x, y, chips in self.learned):
            self.learned.append((*at, drawn[0].chips))
            self.mapped = self.mapped + LEARN * likely
            self.mapped -= self.mapped.max()
        return now @ (both / both.sum(1, keepdims=True)), 1 - float(now @ MISSED[:-1])

    def weigh(self, drawn, counts, alone: int, learn: bool = True) -> tuple[np.ndarray, float]:
        """The probability of every drawing, from how well it fits and what the networks count, and that one of them is right.
        The last `alone` of them are the piles that the networks see by themselves, one for each count."""
        m = len(drawn) - alone
        cost, n = np.array([d.cost for d in drawn]), np.array([len(d.chips) - 1 for d in drawn])
        others = np.array([sum(a != b for a, b in zip(d.chips, d.chips[1:])) for d in drawn])
        # A value that never lay on top of a pile so far is bare in use at this table.
        self.top[drawn[0].chips[-1]] += learn
        prior = np.exp(-ANOTHER * others) * np.array([NEVER ** sum(self.top[v] == 0 for v in set(d.chips)) for d in drawn])
        fit = np.zeros((len(ODDS), len(drawn)))
        fit[:-1, :m] = np.exp(-(cost[:m] - cost[:m].min())[None] / WORTH[:, None])
        fit[:-1] /= fit[:-1].sum(1, keepdims=True)
        # Drawings can bare say how many chips lie in a high pile, as one that slid far explains a whole flank. But they do tell when a few don't do.
        short = np.array([min([c for c, k in zip(cost[:m], n[:m]) if k <= q], default=np.inf) for q in range(len(counts[0]))]) - cost[:m].min()
        if learn and counts[0][0] > SINGLE:
            self.short.append(short[0])
        fewer = np.exp(-np.minimum(short / max(SHORT, 1.5 * np.median(self.short) if self.short else 0), 5))[n]
        both = []
        for heed in HEED if len(counts) > 1 else HEED[:1]:
            net = np.prod([(p + DOUBT) ** w for p, w in zip(counts, heed)], 0)
            both.append(fit * net[n] / net.sum() * prior)
            by_themselves = net[n[m:]] * prior[m:] * fewer[m:]
            both[-1][-1, m:] = CHANCE * by_themselves / by_themselves.sum()
        both = np.array(both)                       # [weights of the networks, worth of the drawings, drawing]
        likely = np.log(both.sum(2))
        high = self.height(counts)
        odds = self.odds[high, :len(both)] + likely
        now = np.exp(odds - odds.max())
        now /= now.sum()
        if learn:
            for h in range(len(self.odds)):
                self.odds[h, :len(both)] += LEARN * likely * (1 if h == high else OTHERS)
                self.odds[h] -= self.odds[h, :len(both)].max()
        return np.einsum("hw,hwd->d", now / both.sum(2), both), 1 - float(now.sum(0) @ MISSED)


class PileReader:
    """Every pile near one spot, in one picture."""

    def __init__(self, view: View, faces: list[Face], counter=None, trust: Trust | None = None):
        """counter: takes the place of both networks, see `Network`."""
        self.map, self.given, self.counter = view, faces, counter or Network()
        self.net = None if counter else pile_net.PileNet()
        self.trust = trust or Trust()
        self.trust.start(view)
        self.regions: dict[tuple, tuple] = {}
        self.size = 0.0
        self.resize()

    def resize(self) -> bool:
        """Takes the size that chips have in this picture, once some were measured. A map of the table is rarely right to
        the last percent, and a chip that is wider than expected looks like a second one that slid out below it."""
        size = float(np.median(self.trust.sizes)) if len(self.trust.sizes) >= SIZES else 1.0
        self.trust.wrong = bool(abs(size - 1) >= WRONG[self.trust.wrong])
        if not self.trust.wrong:                # then the place of the camera is right as well
            size, self.trust.lean, self.trust.seen = 1.0, (0.0, 0.0), 0
            self.trust.piles.clear()
        if size == self.size or abs(size - self.size) < RESIZE and size != 1:
            return False
        if self.size:
            self.trust.photos.clear()
        self.size = size
        self.view, self.faces = self.standing(self.trust.lean), [f.scaled(size) for f in self.given]
        self.regions.clear()
        self.draw()
        return True

    def standing(self, lean) -> View:
        """The view when the camera stands so far from where the map puts it."""
        view = self.map.scaled(1 / self.size)
        camera = view.camera()
        return view if camera is None or lean == (0, 0) else view.seen_from(camera + np.array([*lean, 0]))

    def look_up(self, frame, at) -> None:
        """Finds out in which direction piles rise in the picture. A small mistake in the map turns that by many degrees when the camera
        looks down steeply, and then the rows of a strip don't follow the chips. So the camera is put where the network sees the strips most clearly."""
        place = self.view.table(at)[:2]
        if self.size == 1 or self.net is None or self.map.camera() is None or any(np.hypot(*(place - p)) < 3 for *_, p in self.trust.piles):
            return
        corner = np.maximum(np.asarray(at) - 110, 0).astype(int)
        self.trust.piles.append((frame[corner[1]:corner[1] + 330, corner[0]:corner[0] + 220].copy(), corner, np.asarray(at) - corner, place))
        self.trust.seen += 1
        if self.trust.seen not in LOOK and self.trust.seen % LOOK[-1]:
            return
        known: dict[tuple, float] = {}

        def clear(lean):
            if lean not in known:
                view = self.standing(lean)
                known[lean] = sum(np.log(self.counter(unroll(crop, view.part(c), q)).max()) for crop, c, q, _ in self.trust.piles) - ((lean[0] / LEAN[0]) ** 2 + (lean[1] / LEAN[1]) ** 2) / 2
            return known[lean]

        lean = self.trust.lean
        for step in (60, 30, 15):
            for _ in range(5):
                best = max(((lean[0] + a * step, lean[1] + b * step) for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))), key=clear)
                if best == lean:
                    break
                lean = best
        if lean != self.trust.lean:
            self.trust.lean = lean
            self.view = self.standing(lean)
            self.draw()

    def draw(self) -> None:
        self.drawing = PileDrawing(self.view, {f.value: f.patch for f in reversed(self.faces)} | {v: p for v, (p, _) in self.trust.photos.items()},
                                   dict.fromkeys(self.trust.photos, R * BLUR), {v: q for v, (_, q) in self.trust.photos.items()})

    def photograph(self, frame, tops) -> None:
        """Photos that were cut out too small lack the coloured edge, which is all that is seen of the lower chips. So new ones are cut from the film."""
        if self.size <= 1:
            return
        new = {}
        for at, _, face, _ in tops:
            value = self.faces[face].value
            if value not in self.trust.photos and value not in new:
                patch = cut_face(frame, self.view, at, size=69)
                lab = to_lab(patch[4:-4, 4:-4]) * np.float32((.6, 1, 1))
                far = {}
                for f in self.faces:
                    far[f.value] = min([far.get(f.value, 1e3)] + [_ring_difference(lab, np.ones(lab.shape[:2], np.float32), _RING[2:-2, 2:-2], q.astype(np.float32) * np.float32((.6, 1, 1))) for q in f.rings])
                if all(q > far[value] + CLEAR for v, q in far.items() if v != value):
                    new[value] = patch, flank(frame, self.view, at, BLUR)
        if new:
            self.trust.photos.update(new)
            self.draw()

    def warm_up(self, spot: Spot) -> None:
        """Does everything once. The first time after installing, that compiles for some ten seconds: better now than at the first bet."""
        self.tops(cv2.copyMakeBorder(self.faces[0].patch, 40, 40, 40, 40, cv2.BORDER_CONSTANT))
        black = np.zeros((int(spot.y) + 300, int(spot.x) + 300, 3), np.uint8)
        self.drawing.read(black, black, (0, 0), (spot.x, spot.y), self.faces[0].value, [(spot.x, spot.y + 40)])

    def region(self, spot: Spot, place: str = "bet") -> tuple[np.ndarray, np.ndarray]:
        """Where each pixel of the picture from above lies in the frame, and the mm of its corner."""
        c = self.view.table((spot.x, spot.y))
        w = np.linalg.norm(self.view.table((spot.x + spot.rx, spot.y)) - c)
        near = np.linalg.norm(self.view.table((spot.x, spot.y + spot.ry)) - c)
        x0, x1 = c[0] - 1.9 * w - 24, c[0] + 1.9 * w + 24
        if place == "bet":
            y0, y1 = self.view.table((spot.x, spot.y - BESIDE * spot.ry))[1] - 24, c[1] + 1.15 * near + 8
        else:
            y0, y1 = (self.view.table((spot.x, spot.y - q * spot.ry))[1] + m for q, m in ((LINE[1], -24), (LINE[0], 24)))
        gx, gy = np.meshgrid(np.arange(x0, x1, 1 / PX), np.arange(y0, y1, 1 / PX))
        p = self.view.pixel(np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]).reshape(*gx.shape, 2).astype(np.float32)
        return p, np.array([x0, y0])

    def place(self, spot: Spot, foot) -> str | None:
        """The bet lies in the circle, beside it or above it. What lies nearer to the player is the player's own.

        Insurance lies further off, on the line in front of the cards.
        """
        x, y = self.view.pixel([*foot[:2], 0])[0]
        dx, dy = (x - spot.x) / spot.rx, (y - spot.y) / spot.ry
        if -LINE[1] < dy < -LINE[0] and abs(dx) < 1.9:
            return "line"
        return "bet" if -BESIDE < dy < .62 and abs(dx) < 1.9 and (abs(dx) < 1.05 or dy < .4) else None

    def tops(self, picture, away: float | None = None, worst: float = FAR, strict: bool = False) -> list[tuple[float, float, float, int, bool]]:
        """(x, y, difference, face index, whether no edge was seen) of the piles' top chips, clearest first and those without an edge last.

        away: direction in the picture that leads away from the camera. Then a chip must have an edge there, or look very much like its photo; if strict, both a weak edge and that.
        worst: how much a chip may differ from the photos."""
        lab = to_lab(picture) * np.float32((.6, 1, 1))
        half = cv2.resize(lab, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        refs = np.concatenate([f.rings for f in self.faces]).astype(np.float32) * np.float32((.6, 1, 1))
        free = np.ones(half.shape[:2], np.float32)
        h, w = free.shape
        cost, face, part = np.full((h, w), 1e3, np.float32), np.zeros((h, w), int), np.zeros((h, w), np.float32)

        def update(x0, y0, x1, y1):
            """The difference from every face, for chips centred in this part of the picture."""
            X0, Y0, X1, Y1 = max(x0 - 16, 0), max(y0 - 16, 0), min(x1 + 16, w), min(y1 + 16, h)
            f = free[Y0:Y1, X0:X1]
            hidden = half[Y0:Y1, X0:X1] * f[..., None]
            see = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
            seen = np.maximum(np.stack([cv2.filter2D(f, -1, k, borderType=cv2.BORDER_CONSTANT)[see] for k in _KERNELS]), 0)
            sums = np.stack([cv2.filter2D(hidden, -1, k, borderType=cv2.BORDER_CONSTANT)[see] for k in _KERNELS])
            _nearest_face(sums, seen, refs, float(_AREA.sum()), cost[y0:y1, x0:x1], face[y0:y1, x0:x1], part[y0:y1, x0:x1], worst)

        update(0, 0, w, h)
        out, edgeless = [], []
        refused = np.zeros((h, w), np.uint8)
        for _ in range(40):
            j, i = np.unravel_index(cost.argmin(), cost.shape)
            if cost[j, i] > worst or len(out) == 12:
                break
            x, y = self._centre(lab, cv2.resize(free, lab.shape[1::-1], interpolation=cv2.INTER_NEAREST), i * 2 + .5, j * 2 + .5, refs[face[j, i]])
            top = x, y, float(cost[j, i]), int(face[j, i]) // len(LIGHTS)
            if away is not None and not self.has_edge(lab, x, y, away):
                shown = picture[max(int(y) - 2, 0):int(y) + 3, max(int(x) - 2, 0):int(x) + 3].any()        # black lies outside the camera's picture
                if shown and cost[j, i] < PLAIN and (not strict or self.has_edge(lab, x, y, away, WEAK)) and all(np.hypot(x - q[0], y - q[1]) > R for q in edgeless):
                    edgeless.append((*top, True))
                cv2.circle(refused, (int(i), int(j)), 4, 1, -1)
                cost[refused > 0] = 1e3
                continue
            out.append((*top, False))
            cv2.circle(free, (int(i), int(j)), int(R * .51), 0, -1)
            update(max(i - 33, 0), max(j - 33, 0), min(i + 34, w), min(j + 34, h))
            cost[refused > 0] = 1e3
        return out + edgeless

    def has_edge(self, lab, x: float, y: float, away: float, least=EDGE) -> bool:
        """Whether the colour changes where a chip would end. A line on the cloth or a part of another chip can look like a face, but doesn't end like one."""
        for size in (1,) if len(self.trust.sizes) >= SIZES and least is EDGE else (1, .9, 1.1):
            r = np.float32([.88, .92, .96, 1.06, 1.1, 1.14])[:, None] * R * size
            q = cv2.remap(lab, np.float32(x + r * np.cos(away + FAR_SIDE)), np.float32(y + r * np.sin(away + FAR_SIDE)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            shown = q[:3].any((0, 2))           # what lies outside the camera's picture is black, and has no edges
            if shown.any() and (np.linalg.norm(q[:3].mean(0) - q[3:].mean(0), axis=1) > least[1])[shown].mean() >= least[0]:
                return True
        return False

    @staticmethod
    def _centre(lab, free, x, y, ref) -> tuple[float, float]:
        """The place near (x, y), to half a pixel, where the rings fit best."""
        big = cv2.copyMakeBorder(lab, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
        see = cv2.copyMakeBorder(free, 40, 40, 40, 40, cv2.BORDER_CONSTANT)

        def fit(p):
            c = (float(p[0]) + 40, float(p[1]) + 40)
            a = cv2.getRectSubPix(big, (65, 65), c)
            w = cv2.getRectSubPix(see, (65, 65), c)
            return _ring_difference(a, w, _RING, ref)

        at, cost = (x, y), fit((x, y))
        for step in (2, 1, .5):
            for _ in range(4):
                tries = [(fit((at[0] + a * step, at[1] + b * step)), (at[0] + a * step, at[1] + b * step)) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))]
                if min(tries)[0] >= cost:
                    break
                cost, at = min(tries)
        return at

    def read(self, frame, spot: Spot, region, place: str = "bet", felt=lambda: None) -> list[Pile]:
        """felt: gives (picture of the place without chips, frame px of its top left corner), or None."""
        piles: list[Pile] = []
        tops = self.found(frame, spot, region, place, felt)
        self.measure(frame, tops)
        if self.resize():
            tops = self.found(frame, spot, region, place, felt)
        self.photograph(frame, [q[:4] for q in tops if not q[-1]])
        inside: list[np.ndarray] = []           # where on the table the chips of the piles already read are seen
        for at, far, face, size, edgeless in tops:
            if edgeless and piles:
                break
            seen = self.view.table(at)[:2]
            if any(np.hypot(*(seen - q)) < CHIP * .45 for q in inside):
                continue                        # a chip that slid out of a pile already read
            if not self.belongs(frame, at, spot, place):
                continue                        # most often the player's own chips
            self.look_up(frame, at)
            options, foot, middles, known = self.options(frame, at, face, felt, [q for q, *_, bare in tops if not bare and self.nearer(q, at)], size)
            if self.place(spot, foot) != place:
                continue
            inside += [self.view.table(q)[:2] for q in middles]
            n = len(max(options)[1])
            o = [self.view.pixel([foot[0] + a, foot[1] + b, h])[0] for a in (-20, 20) for b in (-20, 20) for h in (0, n * self.view.thick)]
            lo, hi = np.min(o, 0), np.max(o, 0)
            piles.append(Pile(options, tuple(foot[:2]), (int(lo[0]), int(lo[1]), int(hi[0] - lo[0]), int(hi[1] - lo[1])), far, known))
        return piles

    def measure(self, frame, tops) -> None:
        """How wide chips are, as a multiple of what the map says."""
        for at, far, *_, edgeless in tops:
            edge = not edgeless and far < FAR / 2 and outline(frame, self.map, at)
            if edge:                            # on a pile, a chip is nearer to the camera and looks wider
                n = int(self.counter(unroll(frame, self.view, at)).argmax()) + 1
                self.trust.sizes.append(edge[0] * (1 - n * self.view.thick / self.view.height()))

    def belongs(self, frame, at, spot: Spot, place: str) -> bool:
        """Whether the pile with this top chip may stand in that place, whatever its height."""
        high = self.counter(unroll(frame, self.view, at))
        return any(self.place(spot, self.view.table(at - n * self.up(at))) == place for n, q in enumerate(high, 1) if q >= min(.1, high.max()))

    def chips(self, frame, spot: Spot, region, place: str) -> list[tuple[np.ndarray, float]]:
        """(frame px of the middle, difference) of all that looks like the top of a pile here, however faintly."""
        tops = self.found(frame, spot, region, place, worst=FAINT)
        return [(at, far) for at, far, *_ in tops if self.belongs(frame, at, spot, place)]

    def found(self, frame, spot: Spot, region, place: str, felt=lambda: None, worst: float = FAR) -> list[tuple[np.ndarray, float, int, float, bool]]:
        """(frame px of the middle, difference, face index, size, whether no edge was seen) of the top chips in a region."""
        if self.size != 1:                      # the region was laid out by the map
            key = spot.x, spot.y, place
            region = self.regions[key] = self.regions.get(key) or self.region(spot, place)
        grid, corner = region
        x0, y0, picture = self.changed(cv2.remap(frame, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR), grid, felt())
        if not picture.size:
            return []
        away = self.view.table(np.array([spot.x, spot.y]) + self.up(np.array([spot.x, spot.y]))) - self.view.table((spot.x, spot.y))
        out = []
        for i, j, far, face, edgeless in self.tops(picture, np.arctan2(away[1], away[0]), worst, self.trust.wrong or place == "line"):
            at = self.view.pixel([*(corner + np.array([x0 + i, y0 + j]) / PX), 0])[0]
            # Where the map is wrong, a photo cut by it is off the middle, and so are its rings. The edge isn't.
            edge, size = self.size != 1 and outline(frame, self.view, at), 1.0
            if edge and abs(edge[0] - 1) < .06 and np.hypot(*(self.view.table(edge[1]) - self.view.table(at))[:2]) < CHIP * .1:
                at, size = edge[1], max(edge[0], .98)
            out.append((at, far, face, size, edgeless))
        return out

    def changed(self, picture, grid, felt) -> tuple[int, int, np.ndarray]:
        """The part of the picture from above where something lies on the felt, and its corner. Looking there alone saves half the time."""
        if felt is None:
            return 0, 0, picture
        empty, (x, y) = felt
        bare = cv2.remap(empty, grid[..., 0] - np.float32(x), grid[..., 1] - np.float32(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        there = cv2.blur(cv2.absdiff(picture, bare), (5, 5)).max(-1) > SAME
        rows, columns = np.flatnonzero(there.any(1)), np.flatnonzero(there.any(0))
        if not len(rows):
            return 0, 0, picture[:0]
        # even corners, as the search runs at half size
        x0, y0 = max(int(columns[0]) - 8, 0) // 2 * 2, max(int(rows[0]) - 8, 0) // 2 * 2
        return x0, y0, picture[y0:rows[-1] + 9, x0:columns[-1] + 9]

    def options(self, frame, at, face: int, felt, others, size: float = 1.0):
        """The likely piles under a top chip, the mm where the likeliest stands, frame px of the faces of its chips, and Pile.known."""
        around = self.around(at)
        counts, whole = [np.mean([self.counter(unroll(frame, self.view, q)) for q in around], 0)], None
        if self.net:
            crops = [pile_net.cut_pile(frame, self.view, q) for q in around]
            seen = [self.net(*c) for c in crops]
            counts.append(np.mean([p for p, _ in seen], 0))
            whole = crops[0][0], seen[0][1]
        wrong = self.trust.wrong
        new = wrong and self.trust.new(at, counts)
        felt, strip, p, up = felt(), unroll(frame, self.view, at), self.trust.count(counts, new) if wrong else np.mean(counts, 0), self.up(at)
        rare = {f.value: RARE for f in self.faces if not self.trust.top[f.value]} if wrong else {}
        alone = [(float(q), pile_net.values(*whole, n, self.faces, face, rare=rare) if whole and (self.trust.sees(counts) or not wrong) else self.values(strip, n, face, rare)) for n, q in enumerate(p, 1) if q > .03] if wrong or felt is None else []
        if felt is None:
            n = int(p.argmax()) + 1
            return alone, self.view.table(at - n * up)[:2], [at - k * up for k in range(n)], ALONE[wrong]
        empty, corner = felt
        if not wrong:
            drawn = self.drawing.read(frame, empty, corner, at, self.faces[face].value, others)
            p, known = self.trust.weigh_mapped(drawn, counts, at)
            best = drawn[int(p.argmax())]
            return [(float(q), d.chips) for q, d in zip(p, drawn) if q > .002], self.view.table(best.middles[0], ADDS)[:2], best.middles, known
        own = None
        if self.trust.photos:
            size *= BLUR
            own = cut_face(frame, self.view, at, size=69), R * size, flank(frame, self.view, at, size)
        drawn = self.drawing.read(frame, empty, corner, at, self.faces[face].value, others, size, own)
        drawn += [Drawn(0.0, chips, [at - k * up for k in range(len(chips))][::-1]) for _, chips in alone]
        p, known = self.trust.weigh(drawn, counts, len(alone), new)
        best = drawn[int(p.argmax())]
        total: dict[tuple, float] = {}
        for q, d in zip(p, drawn):
            total[tuple(d.chips)] = total.get(tuple(d.chips), 0.0) + float(q)
        return [(q, list(chips)) for chips, q in total.items() if q > .002], self.view.table(best.middles[0], ADDS)[:2], best.middles, known

    def around(self, at) -> list[np.ndarray]:
        """The found middle and four places by it, as that is only good to a pixel or so. The networks' answers are averaged over them."""
        m = self.view.table(at)
        off = np.linalg.norm(self.view.pixel(m + (CHIP / 2, 0, 0))[0] - self.view.pixel(m)[0]) * .028
        return [at + np.array(d) * off for d in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))]

    def nearer(self, a, b) -> bool:
        """Whether the chip at pixel a lies nearer to the camera than the one at b, by most of a radius."""
        m = self.view.table(b)
        return a[1] - b[1] > .8 * (self.view.pixel(m + (0, CHIP / 2, 0)) - self.view.pixel(m))[0, 1]

    def up(self, at) -> np.ndarray:
        m = self.view.table(at)
        return self.view.pixel(m + (0, 0, self.view.thick))[0] - at

    def values(self, strip, n: int, top: int, rare={}) -> list[float]:
        """Values of the chips, bottom to top. The top one is known from its face."""
        names = sorted({f.value for f in self.faces})
        cost = np.zeros((n, len(names)))
        lab = to_lab(strip[:, COLS // 5:-COLS // 5])
        bands = [lab[FACE + k * STEP + 1:FACE + (k + 1) * STEP - 1].reshape(-1, 3) for k in range(n)]
        # The top chip's own side tells how much darker the pile's side is than a face.
        shade = min(np.arange(.3, 1.5, .1), key=lambda q: rim_distance(bands[0], self.faces[top].rim, q))
        for k in range(1, n):
            for v, name in enumerate(names):
                cost[k, v] = min(rim_distance(bands[k], f.rim, shade * q) + SHADE * abs(np.log(q)) for f in self.faces if f.value == name for q in (.3, .45, .65, .8, 1, 1.25))
        cost[0] = 1e3
        cost[0, names.index(self.faces[top].value)] = 0
        # Chips of a value lie together, and the dearest at the bottom, more often than not.
        change = np.array([[0 if a == b else CHANGE if b > a else CHANGE + 4 for b in names] for a in names], float) + np.array([[(a != b) * rare.get(b, 0) for b in names] for a in names])
        best, back = cost[0], []
        for k in range(1, n):
            step = best[:, None] + change
            back.append(step.argmin(0))
            best = step.min(0) + cost[k]
        v = int(best.argmin())
        path = [v]
        for b in reversed(back):
            v = int(b[v])
            path.append(v)
        return [names[v] for v in path]


def rim_distance(band, rim, light: float) -> float:
    """How badly the colours of a band fit those of a rim seen in this light."""
    c, share = rim
    lit = cv2.cvtColor(cv2.cvtColor(c[None].astype(np.float32), cv2.COLOR_LAB2BGR) * np.float32(light), cv2.COLOR_BGR2LAB)[0]
    d = np.sqrt((((band[:, None] - lit[None]) * np.float32((.7, 1, 1))) ** 2).sum(-1))
    got = np.bincount(d.argmin(1), minlength=len(c)) / len(band)
    return float(d.min(1).mean() + 6 * np.abs(got - share).sum() / 2)


class Take:
    """What a zone looked like while nothing moved there. Read when first asked for, on the side."""

    def __init__(self, t: float, crops: list[np.ndarray], read, aside: ThreadPoolExecutor):
        self.t, self.crops, self._read, self.aside = t, crops, read, aside
        self.found: Future | None = None

    def ask(self) -> Future:
        if self.found is None or self.found.cancelled():
            self.found = self.aside.submit(self._read, self.crops)
        return self.found

    def piles(self, until: float | None = None) -> list[Pile] | None:
        """Waits for the reading, but not past `until` on time.monotonic's clock. None if it isn't done by then."""
        found = self.ask()
        try:
            return found.result(None if until is None else max(until - time.monotonic(), 0))
        except TimeoutError:
            found.cancel()              # if not begun yet: the readings asked for next are worth more
            return None


@dataclass
class State:
    """A zone over a time in which nothing moved there."""
    start: float
    end: float
    takes: list[Take]               # one soon, one more from more frames

    @property
    def frames(self) -> int:
        return len(self.takes[-1].crops)

    @property
    def piles(self) -> list[Pile]:
        return self.takes[-1].piles()

    def at(self, t: float) -> State | None:
        """The same as it was known at time t, whatever was seen since."""
        takes = [q for q in self.takes if q.t <= t]
        return State(self.start, min(self.end, t), takes) if takes else None


def alike(a, b) -> bool:
    a, b = (cv2.resize(q, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) for q in (a, b))
    return int(cv2.absdiff(a, b).max()) <= SAME


class Zone:
    """The betting circle of one spot, or the piece of the insurance line in front of it."""

    def __init__(self, reader: PileReader, spot: Spot, place: str, aside: ThreadPoolExecutor):
        self.reader, self.spot, self.place, self.aside = reader, spot, place, aside
        self.region = reader.region(spot, place)
        self.states: deque[State] = deque()
        self.last, self.since = None, 0.0
        self.recent: deque[np.ndarray] = deque(maxlen=7)
        self.empty: deque[np.ndarray] = deque(maxlen=EMPTY[1])
        self._felt: np.ndarray | None = None
        self.read: tuple | None = None              # the last picture read: picture, frames it was made of, whether the felt was known, piles
        self.learning: Future | None = None
        g = self.region[0]
        self.low = np.maximum(np.floor(g.min((0, 1))) - 4, 0).astype(int)
        self.high = np.ceil(g.max((0, 1))).astype(int) + (4, 40 if place == "bet" else 4)

    @property
    def felt(self) -> np.ndarray | None:
        """The place without chips, once it was seen so often enough."""
        if self._felt is None and len(self.empty) >= EMPTY[0]:
            self._felt = median(self.empty)
        return self._felt

    def see(self, t: float, frame: np.ndarray) -> None:
        (x0, y0), (x1, y1) = self.low, self.high
        crop = frame[y0:y1, x0:x1]
        small = cv2.resize(crop, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(np.int16)
        before, self.last = self.last, small
        if before is None or (np.abs(small - before).max(-1) > 14).mean() > .004:
            self.since = t
            self.recent.clear()
        self.recent.append(crop.copy())
        if t - self.since < STILL:
            return
        known = self.states[-1] if self.states and self.states[-1].start == self.since else None
        if known is None or known.frames < 5 <= len(self.recent):               # once soon, once more from more frames
            # Held weakly, or the zone and its pictures would stay in memory long after a new shoe has got new ones.
            zone, shape, crops = weakref.proxy(self), frame.shape, list(self.recent)
            if len(crops) >= 5:
                if self.learning and self.learning.done():
                    self.learning.result()          # a mistake in there would otherwise never be seen
                self.learning = self.aside.submit(lambda: zone._learn(shape, crops))
            take = Take(t, crops, lambda crops: zone._read(shape, crops), self.aside)
            if known is None:
                self.states.append(known := State(self.since, t, [take]))
                while len(self.states) > 1 and self.states[0].end < t - KEEP:
                    self.states.popleft()
            else:
                known.takes.append(take)
        known.end = t

    def known(self, t: float | None = None) -> list[State]:
        """Every state, oldest first, as known at time t."""
        states = list(self.states)
        return states if t is None else [q for q in (s.at(t) for s in states) if q]

    def _whole(self, shape, crops) -> tuple[np.ndarray, np.ndarray]:
        """The calm picture of this place, and a frame that is black around it."""
        (x0, y0), (x1, y1) = self.low, self.high
        full = np.zeros(shape, np.uint8)
        full[y0:y1, x0:x1] = calm = median(crops)
        return calm, full

    def _learn(self, shape, crops) -> None:
        """Finds out what the place looks like without chips, from every calm look. Runs on the side, in turn with the readings,
        so what is known of the empty place never depends on the computer's speed."""
        calm, full = self._whole(shape, crops)
        chips = self.reader.chips(full, self.spot, self.region, self.place)
        if not chips:
            # A hand at rest also looks like no chips, but seldom in most of the pictures.
            self.empty.append(calm)
            self._felt = None
        # A pile that wasn't recognised before may have been taken for the empty place.
        wrong = [q for q in self.empty if any(far <= FAR and self._same(calm, q, at) for at, far in chips)]
        if wrong:
            self.empty = deque((q for q in self.empty if not any(q is w for w in wrong)), maxlen=EMPTY[1])
            self._felt = self.read = None

    def _same(self, a, b, at) -> bool:
        """Whether two pictures show the same where a chip lies."""
        x, y = np.int32(at - self.low)
        r = int(abs(self.reader.view.pixel(self.reader.view.table(at) + (CHIP / 3, 0, 0))[0, 0] - at[0]))
        cut = slice(max(y - r, 0), y + r), slice(max(x - r, 0), x + r)
        return min(a[cut].shape[:2]) > 7 and alike(a[cut], b[cut])

    def _read(self, shape, crops) -> list[Pile]:
        calm, full = self._whole(shape, crops)
        felt = self.felt
        if self.read and self.read[1] >= len(crops) and self.read[2] == (felt is not None) and alike(calm, self.read[0]):
            return self.read[3]                     # a hand passed over, and nothing changed
        x0, y0 = self.low
        piles = [] if felt is not None and alike(calm, felt) else self.reader.read(full, self.spot, self.region, self.place, lambda: None if felt is None else (felt, (x0, y0)))
        self.read = calm, len(crops), felt is not None, piles
        return piles


class BetReader:
    """Follows every spot from frame to frame. Uses only frames it has been given, so it works live.

    minimum: the table's least bet, if known. A reading below it can't be right.
    habit: how much a player's earlier rounds count when a pile's height is in doubt; 0 turns it off.
    trust: what an earlier reader at this table has learned.
    """

    warm = False                    # whether everything was done once in this run of the program

    def __init__(self, spots: dict[int, Spot], view: View, faces: list[Face], counter=None, minimum: float = 0, habit: float = 1.0, trust: Trust | None = None):
        reader = PileReader(view, faces, counter, trust)
        if not BetReader.warm:
            for spot in list(spots.values())[:1]:
                reader.warm_up(spot)
                BetReader.warm = True
        aside = ThreadPoolExecutor(1, "piles")
        self.circles = {s: Zone(reader, z, "bet", aside) for s, z in spots.items()}
        self.lines = {s: Zone(reader, z, "line", aside) for s, z in spots.items()}
        self.minimum, self.habit = minimum, habit
        self.wanted: list[Take] = []
        self.rounds: dict[int, dict[float, dict[float, float]]] = {s: {} for s in spots}      # spot -> first card's time -> amount -> probability

    def see(self, t: float, frame: np.ndarray) -> None:
        for zone in (*self.circles.values(), *self.lines.values()):
            zone.see(t, frame)

    def _of_round(self, zone: Zone, before: float, t: float | None) -> tuple[list[State], list[State]]:
        """What lay in a circle around the time of a round's first card, and the part of it that was still there just before."""
        states = [q for q in zone.known(t) if q.end > before - WAIT and q.start < before + LATE]
        return states, [q for q in states if q.end > before - NEAR]

    def ask(self, before: float, t: float) -> None:
        """Have the piles read that `bets` will probably want, so that they are done by then."""
        wanted: list[Take] = []
        for zone in self.circles.values():
            states, near = self._of_round(zone, before, t)
            for q in near[-1:] or states[-1:]:
                wanted.append(q.takes[-1])
        for take in self.wanted:
            if take.found and not any(take is q for q in wanted):
                take.found.cancel()             # a pile that has changed since, if its turn hasn't come yet
        for take in wanted:
            take.ask()
        self.wanted = wanted

    def bets(self, before: float, t: float | None = None, until: float | None = None) -> dict[int, Bet]:
        """The bets of the round whose first card came at `before`.

        Chips put down while the first card was already on its way count too, if
        their frames have been seen: ask again LATE seconds later to include them.
        t: leave out what was seen after that time.
        until: don't wait longer than this on time.monotonic's clock. A bet that isn't read by then is unread.
        """
        out = {}
        for s, zone in self.circles.items():
            states, near = self._of_round(zone, before, t)
            # A hand in the way also looks like no chips, so chips seen about then win from none.
            state = piles = None
            for q in (*reversed(near), *states[-1:]):
                state, piles = q, q.takes[-1].piles(until)
                if piles or piles is None:
                    break
            if state and piles is None:
                out[s] = Bet(None, 0.0, 0.0, 0.0, [], "late", (0, 0, 0, 0), state.end)
            elif piles:
                seen = amounts(piles, self.minimum)
                past = [r for at, r in self.rounds[s].items() if at < before - 1]
                out[s] = to_bet(piles, state.end, seen, past, self.habit)
                self.rounds[s][before] = seen
        return out

    def now(self, spot: int, t: float | None = None, until: float | None = None) -> Bet | None:
        """What lies on the spot now, or when nothing moved there last. `t` and `until` as for `bets`."""
        return self._last(self.circles[spot], t, until)

    def insurance(self, spot: int) -> Bet | None:
        """What lies on the insurance line in front of the spot. The caller knows whether the dealer shows an ace."""
        return self._last(self.lines[spot])

    @staticmethod
    def _last(zone: Zone, t: float | None = None, until: float | None = None) -> Bet | None:
        states = zone.known(t)
        if not states:
            return None
        piles = states[-1].takes[-1].piles(until)
        if piles is None:
            return Bet(None, 0.0, 0.0, 0.0, [], "late", (0, 0, 0, 0), states[-1].end)
        return to_bet(piles, states[-1].end) if piles else None


def amounts(piles: list[Pile], minimum: float = 0) -> dict[float, float]:
    """How likely each total is."""
    total = {0.0: 1.0}
    for p in piles:
        more: dict[float, float] = {}
        for a, q in total.items():
            for w, chips in p.options:
                more[a + sum(chips)] = more.get(a + sum(chips), 0) + q * w
        total = more
    kept = {a: q for a, q in total.items() if a >= minimum} or total
    n = sum(kept.values())
    return {a: q / n for a, q in kept.items()}


def to_bet(found: list[Pile], t: float, seen: dict[float, float] | None = None, past=(), habit: float = 0) -> Bet:
    seen = seen or amounts(found)
    # People bet the same again more often than not. That settles a doubt, but can't overrule a clear reading.
    likely = {a: q * (1 + habit * sum(r.get(a, 0) for r in past[-HABIT:])) for a, q in seen.items()}
    n = sum(likely.values())
    likely = {a: q / n for a, q in likely.items()}
    best = max(likely, key=likely.get)
    sure = likely[best] * float(np.prod([p.known for p in found]))
    near = [a for a, q in likely.items() if q > .1] or [best]
    # The chips behind the amount: the likeliest way for the piles to add up to it.
    ways = {0.0: (1.0, [])}
    for p in found:
        more = {}
        for a, (q, had) in ways.items():
            for w, chips in p.options:
                b = a + sum(chips)
                if b not in more or q * w > more[b][0]:
                    more[b] = q * w, [*had, chips]
        ways = more
    piles = ways[best][1]
    boxes = np.array([p.box for p in found])
    lo, hi = boxes[:, :2].min(0), (boxes[:, :2] + boxes[:, 2:]).max(0)
    return Bet(best if sure >= SURE else None, sure, min(near), max(near), [c for p in piles for c in p],
               "flat" if len(piles) > 1 and all(len(p) == 1 for p in piles) else "stack",
               (int(lo[0]), int(lo[1]), int(hi[0] - lo[0]), int(hi[1] - lo[1])), t, best)
