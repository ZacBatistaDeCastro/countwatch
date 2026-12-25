"""What the program knows about a table, kept in a file from one game to the next.

    learn = Learner(layout, table, stacked)     # watch a game: learn.see(frame, homography), learn.keep(pile reader)
    learn.profile().save("table7.profile.json")

    known = load("table7.profile.json")
    corners = known.find(frame)                 # the table, found by the print on its cloth. ValueError when it is another table
    trust = known.trust()                       # give this to the pile reader, then known.fill(reader, frame)

A profile holds the map of the table, photos of its chips, how wide they are on that map, how far each way of
reading piles can be believed here, and what the betting places look like without chips. The camera may stand
somewhere else than before: what depends on its place is then left out or worked out anew.
It holds pictures of the table, so treat it as you would the film.
"""

from __future__ import annotations

import base64
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import layout as layouts
from . import table as tables
from .bets import BetReader, Trust, View
from .markers import FixedView, project

HALF = 960                      # px, width of the kept picture of the table
LOOKS, FIRST = 21, 4.0          # pictures that the bare table is made of; seconds between the first ones, which doubles whenever they are full
RATIO, AGREE = .75, 40          # a piece of print must match so much better than the next best, and so many must agree on where the table is
STILL = 2.0                     # px (of a picture 1920 wide): the camera stands where it stood
SIZES = 20                      # measured chip widths that are kept: enough to go by, few enough for a new game to correct
SHIFT, SAME, MOST = 3, 14, .5   # an empty place is moved by at most so many px; a pixel agrees within this; and so many of them must
EARLY, LATER, AFTER = 60, 300, 25        # pictures between two looks at where the table is, at first and later; and after which a look must be done
MOVED, FIRM = 4.0, 2.5          # px (1920 wide) by which the table must be off to count as moved, and within which two looks must agree
LEARNED = "odds", "mapped"      # what holds for these chips from any place of the camera
PLACED = "lean", "wrong"        # what holds only as long as the camera stays


def _png(im) -> str:
    return base64.b64encode(cv2.imencode(".png", im)[1]).decode()


def _picture(text, grey: bool = False) -> np.ndarray:
    im = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("a picture cannot be read")
    return im


def _marks(picture):
    """Points on the print, with what is around each."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    points, what = cv2.SIFT_create(5000).detectAndCompute(cv2.createCLAHE(3, (8, 8)).apply(grey), None)
    if what is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([p.pt for p in points]), np.sqrt(what / (what.sum(1, keepdims=True) + 1e-7))


def _small(frame) -> np.ndarray:
    return cv2.resize(frame, (HALF, round(frame.shape[0] * HALF / frame.shape[1])), interpolation=cv2.INTER_AREA)


def _ground(view_matrix) -> np.ndarray:
    """From mm on the table to px."""
    return np.asarray(view_matrix)[:, [0, 1, 3]]


@dataclass
class Profile:
    layout: layouts.Layout
    corners: np.ndarray                         # px of the layout's corners in the camera's picture then
    size: tuple[int, int]                       # px, of that picture
    bare: np.ndarray                            # the table with whatever moved taken out, HALF px wide
    chips: tables.Table | None = None
    stacked: float | None = None                # mm that each chip adds to a pile
    camera: np.ndarray | None = None            # View.P of the last pile reader
    widths: list[float] = field(default_factory=list)       # of chips, as a multiple of what the map says
    tops: dict[float, int] = field(default_factory=dict)    # how often each value lay on top
    photos: dict[float, tuple] = field(default_factory=dict)        # chip faces cut from the film, and the colours of their flanks
    short: list[float] = field(default_factory=list)
    learned: dict[str, object] = field(default_factory=dict)
    empty: dict[tuple[str, int], tuple] = field(default_factory=dict)       # ("bet" or "line", spot) -> picture without chips, px of its corner

    def find(self, frame) -> np.ndarray:
        """The layout's corners in this picture."""
        there, here = _marks(self.bare), _marks(_small(frame))
        good = []
        if len(there[0]) > 1 and len(here[0]) > 1:
            good = [a for a, b in cv2.BFMatcher().knnMatch(there[1], here[1], k=2) if a.distance < RATIO * b.distance]
        agree, h = 0, None
        if len(good) >= AGREE:
            cv2.setRNGSeed(1)
            h, use = cv2.findHomography(there[0][[m.queryIdx for m in good]], here[0][[m.trainIdx for m in good]], cv2.USAC_MAGSAC, 1.5, maxIters=5000, confidence=.999)
            agree = int(use.sum()) if h is not None else 0
        if agree < AGREE:
            raise ValueError("this is not the table of that profile, or too little of its print can be seen")
        return (project(h, self.corners * (HALF / self.size[0])) * (frame.shape[1] / HALF)).astype(np.float64)

    def stays(self, view: View) -> bool:
        """Whether the camera stands where it stood."""
        if self.camera is None:
            return False
        w, h = self.layout.width, self.layout.height
        grid = [(x, y, z) for x in (0, w / 2, w) for y in (0, h / 2, h) for z in (0, 40)]
        then = View.__new__(View)
        then.P = self.camera
        return bool(np.hypot(*(view.pixel(grid) - then.pixel(grid)).T).max() < STILL * max(1.0, self.size[0] / 1920))

    def trust(self) -> "Known":
        return Known(self)

    def fill(self, reader: BetReader, frame) -> int:
        """Gives the reader the pictures of the empty places, as this camera sees them. They are a first guess: new ones take their place. Returns how many fitted."""
        done = 0
        for place, zones in (("bet", reader.circles), ("line", reader.lines)):
            for spot, zone in zones.items():
                kept = self.empty.get((place, spot))
                seen = kept and self._as_seen(kept, zone, frame)
                if seen is not None:
                    zone.empty.extend([seen, seen.copy()])
                    done += 1
        return done

    def _as_seen(self, kept, zone, frame):
        """An empty place moved to where it is in this picture and into its light, or None when it doesn't look the same around the chips."""
        picture, corner = kept
        (x0, y0), (x1, y1) = zone.low, zone.high
        now = frame[y0:y1, x0:x1]
        if not now.size:
            return None
        move = _ground(zone.reader.map.P) @ np.linalg.inv(_ground(self.camera))
        at = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ move
        back = self.size[0] / self.bare.shape[1]
        size = now.shape[1::-1]
        out = cv2.warpPerspective(self.bare, at @ np.diag([back, back, 1.0]), size, borderMode=cv2.BORDER_REPLICATE)       # beyond the kept picture's edge
        here = at @ np.float64([[1, 0, corner[0]], [0, 1, corner[1]], [0, 0, 1]])
        inside = cv2.warpPerspective(np.full(picture.shape[:2], 255, np.uint8), here, size, flags=cv2.INTER_NEAREST) > 0
        exact = np.allclose(here / here[2, 2], np.eye(3), atol=1e-3)
        moved = picture if exact and picture.shape == now.shape else cv2.warpPerspective(picture, here, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out = np.where(inside[..., None], moved, out)
        best = None
        little = now[::4, ::4].astype(np.float32)
        for dx in range(-SHIFT, SHIFT + 1):
            for dy in range(-SHIFT, SHIFT + 1):
                there = np.roll(out, (dy, dx), (0, 1))[::4, ::4].astype(np.float32)
                light = np.median(((little + 4) / (there + 4)).reshape(-1, 3), 0)
                share = (np.abs(there * light - little).max(-1) < SAME).mean() - .002 * np.hypot(dx, dy)
                if best is None or share > best[0]:
                    best = share, (dx, dy), light
        share, (dx, dy), light = best
        if share < MOST:
            return None
        return np.clip(np.roll(out, (dy, dx), (0, 1)) * light, 0, 255).astype(np.uint8)

    # -- files
    def save(self, path) -> None:
        learned = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in self.learned.items()}
        d = {"countwatch_profile": 1, "layout": self.layout.to_dict(), "corners": np.asarray(self.corners).tolist(), "size": list(self.size), "bare": _png(self.bare),
             "chips": self.chips and self.chips.to_dict(), "stacked": self.stacked, "camera": None if self.camera is None else self.camera.tolist(),
             "widths": self.widths, "tops": [[v, n] for v, n in self.tops.items()], "short": self.short, "learned": learned,
             "photos": [{"value": v, "face": _png(face), "flank": [np.asarray(q).tolist() for q in flank]} for v, (face, flank) in self.photos.items()],
             "empty": [{"place": p, "spot": s, "corner": [int(c) for c in corner], "png": _png(im)} for (p, s), (im, corner) in self.empty.items()]}
        path = Path(path)
        new = path.with_name(path.name + ".new")            # a crash or a full disk must not cost the old file
        new.write_text(json.dumps(d, allow_nan=False), encoding="utf-8")
        os.replace(new, path)


def load(path) -> Profile:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["countwatch_profile"] != 1:
            raise ValueError
        def numbers(values, shape):
            a = np.array(values, float)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError
            return a
        chips = tables.from_dict(d["chips"]) if d["chips"] else None
        fresh = Trust()
        learned = {}
        for k, v in d["learned"].items():
            if not hasattr(fresh, k):
                continue                                    # from another version of the program
            now = getattr(fresh, k)
            if isinstance(now, np.ndarray):
                if np.shape(v) == now.shape:
                    learned[k] = numbers(v, now.shape)
            elif isinstance(now, bool):
                learned[k] = bool(v)
            else:
                learned[k] = tuple(numbers(v, (len(now),)).tolist())
        size = tuple(int(v) for v in numbers(d["size"], (2,)))
        if min(size) < 1:
            raise ValueError
        widths = [float(v) for v in d["widths"]]
        if any(not .5 < w < 2 for w in widths):
            raise ValueError
        return Profile(layouts.from_dict(d["layout"]), numbers(d["corners"], (4, 2)), size, _picture(d["bare"]), chips,
                       None if d["stacked"] is None else float(d["stacked"]), None if d["camera"] is None else numbers(d["camera"], (3, 4)), widths,
                       {float(v): int(n) for v, n in d["tops"]}, {float(p["value"]): (_picture(p["face"]), tuple(np.array(q) for q in p["flank"])) for p in d["photos"]},
                       [float(v) for v in d["short"]], learned, {(str(e["place"]), int(e["spot"])): (_picture(e["png"]), tuple(int(c) for c in e["corner"])) for e in d["empty"]})
    except (cv2.error, KeyError, TypeError, ValueError, AttributeError, IndexError):
        raise ValueError(f"{path} is not a table profile. Make one with: python -m countwatch camera ... --learn FILE") from None


class KnownView(FixedView):
    """A fixed camera over a known table. Now and then the table is found anew by its print, on the side, so a camera that is moved
    or zoomed is followed. A look counts at a set picture, so what is read doesn't depend on the computer's speed."""

    def __init__(self, profile: Profile, corners):
        super().__init__(profile.layout, corners)
        self.layout = profile.layout
        self.profile, self.corners = profile, np.asarray(corners, float)
        self.frames, self.next = 0, EARLY
        self.looking = self.doubt = None
        self.aside = ThreadPoolExecutor(1, "table")

    def update(self, frame):
        self.moved = 0.0
        self.frames += 1
        if self.frames == self.next:
            self.looking = self.aside.submit(self._look, frame.copy())
        elif self.looking and self.frames == self.next + AFTER:
            seen, self.looking = self.looking.result(), None
            self.next = self.frames + (LATER if self.frames > 10 * EARLY else EARLY)
            scale = max(1.0, frame.shape[1] / 1920)
            if seen is not None and self._off(seen, self.corners) > MOVED * scale:
                if self.doubt is not None and self._off(seen, self.doubt) < FIRM * scale:
                    super().__init__(self.profile.layout, seen)
                    self.moved, self.corners, self.doubt = self._off(seen, self.corners), seen, None
                else:
                    self.doubt, self.next = seen, self.frames + 1      # look again at once
            else:
                self.doubt = None
        return self.homography

    def _look(self, frame):
        try:
            return self.profile.find(frame)
        except ValueError:
            return None                 # too much is hidden at the moment

    def _off(self, a, b) -> float:
        """How far apart two sets of corners put the places where cards and bets lie. The corners themselves may be far outside
        the picture, where a hair's difference in the print makes many pixels."""
        places = [z.centre for of in (self.layout.spots, self.layout.bets) for z in of.values()]
        a, b = (project(FixedView(self.layout, c).homography, places) for c in (a, b))
        return float(np.hypot(*(a - b).T).max())


class Known(Trust):
    """Starts with what was learned at this table before. Whenever the camera moves it goes back to that, and not to nothing."""

    def __init__(self, profile: Profile):
        super().__init__()
        self.profile = profile
        for k in LEARNED:
            if k in profile.learned:
                setattr(self, k, profile.learned[k].copy())
        self.top = Counter(profile.tops)
        self.short.extend(profile.short)

    def start(self, view: View) -> None:
        fresh = self.map is None or not np.allclose(self.map, view.P)
        super().start(view)
        if not fresh:
            return
        self.sizes.extend(self.profile.widths)
        self.photos.update(self.profile.photos)
        if self.profile.stays(view):
            for k in PLACED:
                if k in self.profile.learned:
                    setattr(self, k, self.profile.learned[k])


class Learner:
    """Collects a profile while a game is watched. Costs next to nothing: one small picture every few seconds."""

    def __init__(self, layout: layouts.Layout, chips: tables.Table | None = None, stacked: float | None = None):
        self.layout, self.chips, self.stacked = layout, chips, stacked
        self.looks: list[np.ndarray] = []
        self.due, self.every = -math.inf, FIRST
        self.ground: np.ndarray | None = None
        self.size = 0, 0
        self.reader: BetReader | None = None
        self.empty: dict[tuple[str, int], tuple] = {}

    def see(self, t: float, frame, homography, reader: BetReader | None = None) -> None:
        """homography: from mm to px, as the camera run has it."""
        moved = self.ground is None or np.abs(project(homography, self._edge()) - project(self.ground, self._edge())).max() > STILL / 2
        if moved:
            self.looks, self.due, self.every, self.empty = [], -math.inf, FIRST, {}
        self.ground, self.size = np.array(homography, float), frame.shape[1::-1]
        if reader is not None and reader is not self.reader:
            if self.reader is not None and not moved:
                self.empty |= self._empty(self.reader)
            self.reader = reader
        if t >= self.due:
            self.looks.append(_small(frame))
            if len(self.looks) == LOOKS:
                self.looks, self.every = self.looks[::2], self.every * 2
            self.due = t + self.every

    def _edge(self):
        w, h = self.layout.width, self.layout.height
        return np.array([(0, 0), (w, 0), (w, h), (0, h)], float)

    def profile(self) -> Profile:
        if not self.looks:
            raise ValueError("nothing was seen of the table, so there is nothing to keep")
        out = Profile(self.layout, project(self.ground, self._edge()), tuple(self.size), np.median(np.stack(self.looks), 0).astype(np.uint8), self.chips, self.stacked)
        if self.reader is None:
            return out
        piles = next(iter(self.reader.circles.values())).reader
        trust = piles.trust
        widths = np.sort(np.array(trust.sizes, float))
        out.camera = np.array(piles.map.P, float)
        out.widths = np.quantile(widths, np.linspace(0, 1, min(SIZES, len(widths)))).tolist() if len(widths) else []
        out.tops, out.short, out.photos = dict(trust.top), [float(v) for v in trust.short], dict(trust.photos)
        out.learned = {k: getattr(trust, k) for k in (*LEARNED, *PLACED) if hasattr(trust, k)}
        out.empty = self.empty | self._empty(self.reader)
        return out

    @staticmethod
    def _empty(reader: BetReader) -> dict:
        return {(place, s): (z.felt, tuple(int(v) for v in z.low)) for place, zones in (("bet", reader.circles), ("line", reader.lines)) for s, z in zones.items() if z.felt is not None}
