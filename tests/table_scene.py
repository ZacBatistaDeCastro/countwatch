"""A pretend blackjack table: physical cards and hands move, the product watches.

Nothing is filmed and no neural network runs. The product's own CameraRun gets
  - a finder that always knows the table (picture mm = table mm),
  - a reader that says which card corners a camera would see, with noise,
  - per zone the 1/8-scale picture that ZoneTracker compares, drawn directly.
Everything after the reader (CameraRun, _look, ZoneTracker, RoundLogic, and
reader.merge, which makes cards out of corners) is the product's own code.

Names of the product that are touched, all checked in `Watch`:
  CameraRun(reader=, finder=), <zone>.picture, tracking.cv2.resize, <logic>.card
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from countwatch.camera import layout as L
from countwatch.camera import pipeline, tracking
from countwatch.camera.reader import PX_MM, Chip, merge
from countwatch.count import RANKS

FPS = 12.0
ARM = (25.0, 31.0)                      # card centre to the middle of its index, mm, as cards.onnx sees it
CELL = 8 / PX_MM                        # mm per dot of the small picture
W2, H2 = L.CARD_W / 2, L.CARD_H / 2
FELT, FACE, BACK = (52, 92, 34), (232, 236, 238), (140, 60, 40)
SKIN, SLEEVE = (130, 160, 215), (38, 36, 36)
INDEX = np.array([(0, 0), (-3, -6), (3, -6), (-3, 6), (3, 6)], float)       # spots of one index that must be free
REACH = 36.0                            # half the width of a hand, mm


# ---------------------------------------------------------------- layouts
def roomy(seats: int = 5) -> L.Layout:
    """Like casino_5p in the product."""
    lay = L.straight(f"roomy_{seats}", seats, 290)
    lay.chips = {"white": 1}
    return lay


def cramped(seats: int = 5) -> L.Layout:
    """Like the real film: spot zones 220 x 300 mm every 215 mm, so neighbours overlap by 5 mm."""
    step, side = 215.0, 110.0
    w = max(seats * step, 700) + 2 * side
    left = (w - seats * step) / 2
    x = {i + 1: left + (seats - 1 - i) * step - 2.5 for i in range(seats)}
    return L.Layout(f"cramped_{seats}", w, 700.0, 60.0, {0: (45, 45), 1: (w - 45, 45), 2: (w - 45, 655), 3: (45, 655)},
                    L.Zone(w / 2 - 260, 20, 520, 170), {s: L.Zone(v, 200, 220, 300) for s, v in x.items()},
                    {s: L.Zone(v + 5, 510, 210, 150) for s, v in x.items()}, {"white": 1})


# ---------------------------------------------------------------- things on the table
@dataclass(eq=False)
class Body:
    """One physical card."""
    id: int
    rank: str
    seat: object                        # spot number or "dealer"
    x: float
    y: float
    rot: float
    z: int
    face: bool = True
    on: bool = True
    speed: float = 0.0                  # mm/s
    place: int = 0                      # 0 for the first card of a hand, 1 for the second ...
    round: int = 0
    faced: float | None = None          # when it first lay face up
    gone: float | None = None
    sight: int = 0                      # most corners ever in view while it lay still
    log: list = field(default_factory=list)         # (seconds, what was done to it)
    border: bool = False


class Hand:
    """A hand with its sleeve. `path` is [(seconds, x, y)] of the finger tips."""

    def __init__(self, path, root):
        self.path, self.root = path, root

    def tip(self, t):
        p = self.path
        if t <= p[0][0]:
            return p[0][1:]
        for (a, x, y), (b, u, v) in zip(p, p[1:]):
            if t <= b:
                f = (t - a) / max(b - a, 1e-6)
                return x + f * (u - x), y + f * (v - y)
        return p[-1][1:]


class Small(np.ndarray):
    """The 1/8-scale picture of a zone, passed off as the full one."""


class _Cv2:
    """cv2 for tracking.py, whose shrinking of a zone's picture has already been done here."""

    def __getattr__(self, name):
        return getattr(cv2, name)

    @staticmethod
    def resize(im, size=None, fx=0, fy=0, **kw):
        if not isinstance(im, Small):
            return cv2.resize(im, size, fx=fx, fy=fy, **kw)
        if size is not None or abs(fx - 1 / 8) > 1e-9 or abs(fy - 1 / 8) > 1e-9:
            raise RuntimeError("the product no longer looks at a zone at 1/8 scale: adapt scene.py")
        return np.asarray(im)


class _Finder:
    quality, shuffle_visible = 1.0, False

    def update(self, frame):
        return np.eye(3)


def _need(thing, *names):
    for n in names:
        if not hasattr(thing, n):
            raise RuntimeError(f"the product no longer has {getattr(thing, '__name__', type(thing).__name__)}.{n}: adapt scene.py")


_GRAIN = np.random.default_rng(5).normal(0, 1.2, (400, 400, 3)).round().astype(np.int8).astype(np.uint8)
_YES = {r: np.full(13, .001) + .988 * (np.arange(13) == i) for i, r in enumerate(RANKS)}
_PIPS = {"A": [(0, 0)], "2": [(0, -28), (0, 28)], "3": [(0, -28), (0, 0), (0, 28)], "4": [(-13, -28), (13, -28), (-13, 28), (13, 28)]}
_PIPS["5"] = _PIPS["4"] + _PIPS["A"]
_PIPS["6"] = _PIPS["4"] + [(-13, 0), (13, 0)]
_PIPS["7"] = _PIPS["6"] + [(0, -14)]
_PIPS["8"] = _PIPS["7"] + [(0, 14)]
_PIPS["9"] = _PIPS["4"] + [(-13, -10), (13, -10), (-13, 10), (13, 10), (0, 0)]
_PIPS["T"] = _PIPS["9"][:-1] + [(0, -19), (0, 19)]


def _turned(degrees):
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


class Scene:
    """The table, its clock, and the product looking at it. `wait` lets time pass."""

    def __init__(self, layout: L.Layout | None = None, seed: int = 0, noise: float = 1.0, settle: float = 2.0):
        self.layout, self.noise = layout or roomy(), noise
        self.rng, self.t, self.frames = random.Random(seed), 0.0, 0
        self.cards: list[Body] = []             # on the table now
        self.all: list[Body] = []
        self.moves: list = []                   # (card, start, end, from, to, then)
        self.hands: list[Hand] = []
        self.chips: dict[int, int] = {}
        self.top = 0
        self.changed = True
        self.corners: list = []                 # (card, x, y, turn, clear) that a camera could read now
        self.ghosts: list = []                  # false readings: (until, x, y, turn, rank, score)
        self.owner: dict = {}                   # reading -> card it came from
        self.pictures: dict = {}
        self.round = 0
        self.watch = Watch(self)
        self.wait(settle)

    # -- what a script may do; times in seconds ------------------------------------------
    def add(self, rank, seat, x, y, rot=0.0, face=True, under=None, place=0, lies=True) -> Body:
        """A card appears without any flight."""
        self.top += 1
        b = Body(len(self.all), rank, seat, x, y, rot, self.top if under is None else under.z - .5, face, place=place, round=self.round)
        self.cards.append(b)
        self.all.append(b)
        if lies:
            self._lies(b)
        self.changed = True
        return b

    def deal(self, rank, seat, x, y, rot=0.0, flight=.3, face=True, place=0, under=None, hand=True) -> Body:
        """A card comes from the shoe, held by the dealer, who then takes the hand away."""
        sx, sy = self.layout.width - 90, 40
        b = self.add(rank, seat, sx, sy, rot, face, under, place, lies=False)
        self.move([b], [(x, y, rot)], flight, hand=hand)
        return b

    def move(self, cards, to, secs=.5, what=None, hand=True, then=None):
        """Slides cards to new places (x, y, rot) at once, and waits until they lie there."""
        end = self.t + max(secs, 1 / FPS)
        for b, p in zip(cards, to):
            self.moves.append((b, self.t, end, (b.x, b.y, b.rot), p))
            if what:
                b.log.append((self.t, what))
        if hand and cards:                      # fingers on the far edge of the top card
            b, p = max(zip(cards, to), key=lambda q: q[0].z)
            self.reach([(self.t, b.x, b.y - 46), (end, p[0], p[1] - 46), (end + .3, self.layout.width / 2, -80)])
        self.wait(end - self.t)

    def slide(self, cards, dx, dy, secs=.5, turn=0.0, what="slid", hand=True):
        cards = cards if isinstance(cards, (list, tuple)) else [cards]
        self.move(cards, [(b.x + dx, b.y + dy, b.rot + turn) for b in cards], secs, what, hand)

    def lift(self, cards, off=.8, dx=0.0, dy=0.0, hand=True):
        """Picks cards up, holds them away from the table for `off` seconds and lays them down again."""
        cards = cards if isinstance(cards, (list, tuple)) else [cards]
        at = [(b.x + dx, b.y + dy, b.rot) for b in cards]
        self.move(cards, [(b.x, b.y - 30, b.rot) for b in cards], .2, "lifted", hand)
        for b in cards:
            b.on = False
        self.changed = True
        self.wait(off)
        for b in sorted(cards, key=lambda b: b.z):
            self.top += 1
            b.on, b.z = True, self.top
        self.move(cards, at, .2, None, hand)

    def flip(self, b: Body, x=None, y=None, secs=.35):
        """Turns a face-down card over, perhaps onto another place."""
        x, y = b.x if x is None else x, b.y if y is None else y
        self.top += 1
        b.z = self.top
        self.move([b], [((b.x + x) / 2, (b.y + y) / 2, b.rot)], secs / 2)
        b.face, b.faced = True, None
        self.move([b], [(x, y, b.rot)], secs / 2)

    def remove(self, cards):
        for b in cards:
            if b in self.cards:
                self.cards.remove(b)
                b.gone = self.t
        self.moves = [m for m in self.moves if m[0] in self.cards]
        self.changed = True

    def sweep(self, cards, secs=.35, drag=0.0):
        """Takes cards away: straight up under the hand, or dragged `drag` mm to the discard tray first."""
        cards = [b for b in cards if b in self.cards]
        if not cards:
            return
        d = self.layout.dealer.x - 60, 60.0
        to = []
        for b in cards:
            r = np.hypot(d[0] - b.x, d[1] - b.y) + 1e-6
            f = min(drag / r, 1)
            to.append((b.x + f * (d[0] - b.x), b.y + f * (d[1] - b.y), b.rot))
        for b in cards:
            b.gone = self.t                     # from here on it is on its way out
        self.move(cards, to, secs)
        self.remove(cards)
        for b in cards:
            b.gone -= secs

    def reach(self, path, player=False):
        """A hand follows `path` = [(time, x, y)] of its finger tips."""
        x = path[len(path) // 2][1]
        mid = self.layout.width / 2
        self.hands.append(Hand(path, (x + 40, self.layout.height + 80) if player else (mid + .35 * (x - mid), -80.0)))

    def rest(self, x, y, secs, player=False):
        """A hand comes, stays `secs` seconds with its fingers at (x, y), and goes. Time does not pass here."""
        out = (x + 30, self.layout.height + 60) if player else (self.layout.width / 2, -80)
        self.reach([(self.t, *out), (self.t + .3, x, y), (self.t + .3 + secs, x, y), (self.t + .6 + secs, *out)], player)
        for b in self.cards:
            if np.hypot(b.x - x, b.y - y) < 60:
                b.log.append((self.t, "hand over it"))

    def bet(self, seat, chips):
        self.chips[seat] = chips

    def wait(self, secs):
        n = max(round(secs * FPS), 1) if secs > 0 else 0
        for _ in range(n):
            self._step()

    # -- one frame --------------------------------------------------------------------------
    def _lies(self, b):
        if b.face and b.faced is None:
            b.faced = self.t
        zones = self.layout.spots
        if b.seat != "dealer":
            b.border |= not zones[b.seat].contains(b.x, b.y) or any(z.contains(b.x, b.y, 6) for s, z in zones.items() if s != b.seat)

    def _step(self):
        self.frames += 1
        t = self.t = self.frames / FPS
        if self.moves:
            left = []
            for m in self.moves:
                b, a, e, p, q = m
                f = min((t - a) / (e - a), 1.0) if e > a else 1.0
                g = f * f * (3 - 2 * f)
                x, y = p[0] + g * (q[0] - p[0]), p[1] + g * (q[1] - p[1])
                b.speed = float(np.hypot(x - b.x, y - b.y)) * FPS
                b.x, b.y, b.rot = x, y, p[2] + g * (q[2] - p[2])
                if f < 1:
                    left.append(m)
                else:
                    self._lies(b)
            self.moves, self.changed = left, True
        elif self.changed:
            for b in self.cards:
                b.speed = 0.0
        if self.hands:
            self.hands = [h for h in self.hands if t < h.path[-1][0]]
            self.changed = True
        if self.changed:
            self._look()
            self.changed = bool(self.moves) or any(b.speed for b in self.cards)
        self.watch.frame(t)

    def _look(self):
        """Which corners are in view: no card on top and no hand over them."""
        on = [b for b in self.cards if b.on]
        self.corners = []
        self.tips = [(h, h.tip(self.t)) for h in self.hands]
        if not on:
            return
        a = np.deg2rad([b.rot for b in on])
        turn = np.stack([np.stack([np.cos(a), np.sin(a)], -1), np.stack([-np.sin(a), np.cos(a)], -1)], 1)      # local -> table
        at = np.array([(b.x, b.y) for b in on])
        z = np.array([b.z for b in on])
        local = np.stack([INDEX - ARM, INDEX + ARM])                    # both corners, 5 spots each
        pts = np.einsum("cpi,nij->ncpj", local, turn) + at[:, None, None]
        d = pts[:, :, :, None] - at                                     # card, corner, spot, other card
        uv = np.einsum("ncpmj,mij->ncpmi", d, turn)
        hid = ((np.abs(uv[..., 0]) < W2) & (np.abs(uv[..., 1]) < H2) & (z > z[:, None, None, None])).any(3)
        for h, tip in self.tips:
            q, r = np.array(tip), np.array(h.root)
            v = r - q
            f = np.clip(((pts - q) @ v) / (v @ v + 1e-9), 0, 1)
            hid |= np.hypot(*np.moveaxis(pts - q - f[..., None] * v, -1, 0)) < REACH
        n = hid.sum(2)
        for i, b in enumerate(on):
            if not b.face:
                continue
            seen = 0
            for c in (0, 1):
                if not hid[i, c, 0] and n[i, c] <= 2:
                    x, y = pts[i, c, 0]
                    self.corners.append((b, float(x), float(y), b.rot + 180 * c, n[i, c] == 0))
                    seen += 1
            if b.speed == 0:
                b.sight = max(b.sight, seen)

    @staticmethod
    def _over(p, r, x0, y0, x1, y1):
        """Whether an arm from p to r may show in a box."""
        return any(x0 - 45 < p[0] + f * (r[0] - p[0]) < x1 + 45 and y0 - 45 < p[1] + f * (r[1] - p[1]) < y1 + 45
                   for f in (0, .125, .25, .375, .5, .625, .75, .875, 1))

    # -- the small picture ---------------------------------------------------------------------
    def picture(self, tracker, frame, h):
        ox, oy = tracker.to_mm[0, 2], tracker.to_mm[1, 2]
        shape = round(tracker.size[1] / 8), round(tracker.size[0] / 8)
        tray = isinstance(tracker, tracking.TrayTracker)
        x1, y1 = ox + shape[1] * CELL, oy + shape[0] * CELL
        if tray:
            seat = next(s for s, z in self.layout.bets.items() if z == tracker.zone)
            things, key = [], self.chips.get(seat, 0)
        else:
            things = [b for b in self.cards if b.on and ox - 55 < b.x < x1 + 55 and oy - 55 < b.y < y1 + 55]
            things.sort(key=lambda b: b.z)
            key = tuple((b.id, b.x, b.y, b.rot, b.z, b.face) for b in things)
        tips = [(h, p) for h, p in getattr(self, "tips", []) if self._over(p, h.root, ox, oy, x1, y1)]
        key = (key, tuple((id(h), p) for h, p in tips))
        old = self.pictures.get(id(tracker))
        if old is None or old[0] != key:
            im = np.empty((*shape, 3), np.uint8)
            im[:] = FELT
            put = lambda p: ((np.asarray(p) - (ox, oy)) / CELL - .5) * 16           # 1/16 dots, as cv2 wants them
            if tray:
                for i in range(key[0]):
                    x, y = put(self.chip(tracker.zone, i)).round().astype(int)
                    cv2.circle(im, (int(x), int(y)), int(19.5 / CELL * 16), (225, 225, 225), -1, cv2.LINE_AA, 4)
            for b in things:
                m = _turned(b.rot)
                box = put(np.array([(-W2, -H2), (W2, -H2), (W2, H2), (-W2, H2)]) @ m + (b.x, b.y))
                cv2.fillConvexPoly(im, box.round().astype(np.int32), FACE if b.face else BACK, cv2.LINE_AA, 4)
                if b.face:
                    ink = (40, 40, 200) if b.id % 2 else (35, 35, 35)
                    if b.rank in "JQK":
                        c = put(np.array([(-16, -28), (16, -28), (16, 28), (-16, 28)]) @ m + (b.x, b.y))
                        cv2.fillConvexPoly(im, c.round().astype(np.int32), (90, 130, 190), cv2.LINE_AA, 4)
                    for x, y in put(np.array(_PIPS.get(b.rank, []) + [(-25, -31), (25, 31)], float) @ m + (b.x, b.y)).round().astype(int).tolist():
                        cv2.circle(im, (x, y), int(3.6 / CELL * 16), ink, -1, cv2.LINE_AA, 4)
            for h, p in tips:
                q, r = np.array(p), np.array(h.root)
                wrist = q + (r - q) * min(120 / (np.hypot(*(r - q)) + 1e-6), 1)
                for a, e, colour in ((wrist, r, SLEEVE), (q, wrist, SKIN)):
                    a, e = put(a) / 16, put(e) / 16
                    cv2.line(im, (round(a[0]), round(a[1])), (round(e[0]), round(e[1])), colour, round(2 * REACH / CELL), cv2.LINE_AA)
            old = self.pictures[id(tracker)] = key, im
        im = old[1]
        if self.noise:
            u, v = self.rng.randrange(400 - shape[0]), self.rng.randrange(400 - shape[1])
            im = im + _GRAIN[u:u + shape[0], v:v + shape[1]]            # wraps like a signed number
        else:
            im = im.copy()
        im = im.view(Small)
        im.box, im.tracker = (ox, oy, x1, y1), tracker
        return im

    @staticmethod
    def chip(zone, i):
        return zone.x + 35 + 45 * (i % 4), zone.y + 40 + 45 * (i // 4)

    # -- the reader --------------------------------------------------------------------------------
    def read_cards(self, picture, *_, **__):
        ox, oy, x1, y1 = picture.box
        rng, noise, found = self.rng, self.noise, []

        def say(x, y, turn, rank, score, sure, second, owner):
            p = _YES[rank]
            if not sure:
                p = np.full(13, .01)
                p[RANKS.index(rank)], p[RANKS.index(second)] = .6, .29
                p /= p.sum()
            a = np.deg2rad(turn)
            c, s = np.cos(a), np.sin(a)
            self.owner[round(x, 2), round(y, 2)] = owner
            x, y = x - ox, y - oy
            found.append((x, y, x + ARM[0] * c - ARM[1] * s, y + ARM[0] * s + ARM[1] * c, turn, p, score, True))

        for b, x, y, turn, clear in self.corners:
            if not (ox + 5 < x < x1 - 5 and oy + 7 < y < y1 - 7):
                continue
            if not noise:
                if clear:
                    say(x, y, turn, b.rank, .9, True, None, b)
                continue
            fast = b.speed > 60
            miss = min(.25 + b.speed / 1500, .8) if fast else .025 if clear else .4
            if rng.random() < miss * noise:
                continue
            slip = rng.random() < noise * (.15 if fast else .001 if clear else .06)
            rank = rng.choice([r for r in RANKS if r != b.rank]) if slip else b.rank
            score = rng.uniform(.45, .75) if fast or not clear or slip else min(rng.gauss(.89, .04), .99)
            sd = (3 if fast else .7) * noise
            say(x + rng.gauss(0, sd), y + rng.gauss(0, sd), turn + rng.gauss(0, 2 * noise), rank, score, not slip, b.rank, b)
        if rng.random() < .0075 * noise:        # something that looks like a corner, seldom for longer than a moment
            until = self.t + (rng.uniform(.25, .7) if rng.random() < .2 else 0)
            self.ghosts.append((until, rng.uniform(ox + 15, x1 - 15), rng.uniform(oy + 15, y1 - 15), rng.uniform(-180, 180),
                                rng.choice(RANKS), rng.uniform(.45, .7)))
        self.ghosts = [g for g in self.ghosts if g[0] >= self.t]
        for _, x, y, turn, rank, score in self.ghosts:
            if ox + 5 < x < x1 - 5 and oy + 7 < y < y1 - 7:
                say(x + rng.gauss(0, .7), y + rng.gauss(0, .7), turn, rank, score, True, None, None)
        return merge(found, ARM, 6.0)

    def read_chips(self, picture, *_, **__):
        z = picture.tracker.zone
        seat = next(s for s, q in self.layout.bets.items() if q == z)
        return [Chip(x - picture.box[0], y - picture.box[1], "white", .9) for x, y in (self.chip(z, i) for i in range(self.chips.get(seat, 0)))]

    # -- results -------------------------------------------------------------------------------------
    @property
    def got(self) -> list[tuple]:
        """What was reported: (rank, to)."""
        return [(r.rank, r.to) for r in self.watch.reports]

    def times(self, b: Body) -> int:
        return sum(r.body is b for r in self.watch.reports)


@dataclass
class Report:
    t: float
    body: Body | None                   # the physical card it came from, None for something that is no card
    rank: str
    to: object
    hand: int
    how: str = ""                       # for a card reported before: what became of the first report


class Watch:
    """The product at work on a scene, with a note of which physical card each report came from."""

    def __init__(self, scene: Scene):
        self.scene = scene
        _need(pipeline, "CameraRun", "ZoneTracker", "MARGIN")
        _need(tracking.ZoneTracker, "picture", "unchanged", "update")
        _need(tracking, "cv2", "TrayTracker")
        _need(pipeline.CameraRun, "_look", "frame")
        tracking.cv2 = _Cv2()
        if hasattr(pipeline, "balance"):        # the drawn picture has no colours to correct
            pipeline.balance = lambda picture, gains: picture
        self.run = run = pipeline.CameraRun(iter(()), scene.layout, reader=scene, finder=_Finder())
        _need(run, "zones", "trays", "logic")
        _need(run.logic, "card")
        self.reports: list[Report] = []
        self.ends: list[float] = []             # when the product closed a round
        self.actions: list[tuple] = []
        self.how: dict[int, str] = {}           # card id -> why the product did not report a sighting of it
        self.said: list = []                    # (track, card, zone name) of each report
        for z in (*run.zones.values(), *run.trays.values()):
            _need(z, "size", "to_mm")
            z.picture = lambda frame, h, z=z: scene.picture(z, frame, h)
        self.pending: list = []
        card = run.logic.card

        def heard(k, to, *a, **kw):
            self.pending.append((k, to))
            return card(k, to, *a, **kw)
        run.logic.card = heard
        self._explain()
        self.picture = np.zeros((8, 8, 3), np.uint8)
        self.checked = False

    def _explain(self):
        """Optional notes for `--show`. A version without these names only loses the notes."""
        def spy(thing, name, told):
            f = getattr(thing, name, None)
            if f is not None:
                def g(*a, **kw):
                    out = f(*a, **kw)
                    told(out, *a)
                    return out
                setattr(thing, name, g)

        def note(k, text):
            b = self.whose(k)
            if b is not None:
                self.how[b.id] = text
        for z in self.run.zones.values():
            spy(z, "_moved_from", lambda out, k, *a: isinstance(out, tuple) and out[0] is not None and note(k, "_moved_from: taken for an older card that moved"))
            spy(z, "_put_back", lambda out, k, *a: out is not None and note(k, "_put_back: taken for a lifted card laid back"))
        spy(self.run.logic, "impossible", lambda out, k, *a: out and note(k, "impossible: refused by the rules of the game"))

    def whose(self, k) -> Body | None:
        s, votes = self.scene, []
        for x, y in k.points:
            key = round(x, 2), round(y, 2)
            if key in s.owner:
                votes.append(s.owner[key])
        if votes and None not in votes:         # corners of two equal cards may have been glued into one: then the nearer
            return min(votes, key=lambda b: np.hypot(b.x - k.x, b.y - k.y))
        if votes and not any(votes):
            return None
        near = min((b for b in s.cards if b.on and b.face), key=lambda b: np.hypot(b.x - k.x, b.y - k.y), default=None)
        return near if near is not None and np.hypot(near.x - k.x, near.y - k.y) < 30 else None

    def frame(self, t):
        self.pending.clear()
        out = self.run.frame(t, self.picture)
        cards = [e for e in out if e["type"] == "card"]
        if len(cards) != len(self.pending):
            raise RuntimeError("the product reported cards without going through logic.card: adapt scene.py")
        for e, (k, to) in zip(cards, self.pending):
            b = self.whose(k)
            how = ""
            for q, c, z in self.said:
                if b is not None and c is b:
                    if z != to:
                        how = "the neighbouring zone had reported it"
                    elif any(q is r for r in self.run.zones[z].tracks):
                        how = "its first track still waits at the old place"
                    else:
                        how = "its first track had been dropped"
            self.said.append((k, b, to))
            self.reports.append(Report(t, b, max(e["probs"], key=e["probs"].get), e["to"], e.get("hand", 0), how))
        for z in self.run.zones.values():
            for k in z.tracks:
                if getattr(k, "instead", False) and not k.reported and (b := self.whose(k)) is not None:
                    self.how[b.id] = "instead: held back because an older card is thought to lie there"
        self.ends += [t for e in out if e["type"] == "round_end"]
        self.actions += [(t, e.get("spot"), e["action"]) for e in out if e["type"] == "action"]
        if not self.checked and self.run.zones["dealer"].previous is not None:
            z = self.run.zones["dealer"]
            if z.previous.shape[:2] != (round(z.size[1] / 8), round(z.size[0] / 8)):
                raise RuntimeError("zone.previous is no longer the 1/8-scale picture: adapt scene.py")
            self.checked = True
