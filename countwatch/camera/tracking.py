"""Follows the cards in one zone, so that each physical card is reported once.

A card may be hidden by a hand or by a later card, nudged, or slid aside for a
split. It is only dropped when the bare table shows where it lay.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..count import HI_LO, RANKS
from .layout import CARD_H, CARD_W, Zone
from .reader import PX_MM, Card, Chip, two_cards

MARGIN = 18.0               # mm read around a zone
SAME_PLACE = 9.0            # mm a resting card may seem to move between frames
OTHER_RANK = 4.0            # added to that distance when the rank reads differently
CONFIRM = 4                 # sightings before a card is reported, when both ends are visible
WATCH = .8                  # seconds a card must have lain there, so that a blurred first look is outvoted
CONFIRM_ONE = 7             # the same when only one corner is, which a hand can imitate
FAINT = .6                  # least mean score for a card of which only one corner was ever seen
TWIN, TWIN_FAINT = 45.0, .7  # the same within so many mm of a clear card of that rank, which may lend it its look
PATIENCE = 14               # sightings after which it is reported even if doubtful
SURE = .9
STUCK = 5.0                 # seconds of a still picture without cards after which old ones are forgotten
HIDDEN = 2.5                # seconds to wait for a hand to leave before deciding whether a card was moved
LIFTED = 2.0                # seconds a card may be off the table and still be the same card
PEEKED = 5.0                # the same for the dealer, who turns the hole card with the first one in hand
NEARBY = 60.0               # mm a card may have been slid under that hand
TAGS = np.array(HI_LO)


@dataclass
class Track:
    x: float
    y: float
    up: float
    points: tuple
    first: float                    # seconds
    last: float
    log: np.ndarray = field(default_factory=lambda: np.zeros(13))
    n: int = 0
    score: float = 0.0              # summed over sightings
    ends: int = 0                   # most corners seen at once
    bare: int = 0                   # frames in a row with bare table where it lay
    reported: bool = False
    marks: tuple = ()               # its corners when two were last seen at once
    instead: bool = False           # reads as another rank in the place of a reported card

    @property
    def probs(self) -> np.ndarray:
        # Frames of the same card are not independent, so their evidence is shared out.
        e = self.log / max(self.n, 1) * min(self.n, 3)
        e = np.exp(e - e.max())
        return e / e.sum()

    @property
    def rank(self) -> str:
        return RANKS[int(self.probs.argmax())]


def covers(card, point, inset: float = -1.0) -> bool:
    """Whether `point` lies within the card, at least `inset` mm from its edge."""
    t = np.deg2rad(card.up)
    dx, dy = point[0] - card.x, point[1] - card.y
    u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
    return abs(u) < CARD_W / 2 - inset and abs(v) < CARD_H / 2 - inset


def drop_artwork(cards: list[Card]) -> list[Card]:
    """Removes readings that come from the picture on a card.

    A card with both opposite corners in view has nothing lying on it, so a corner
    in its middle can only be part of its own picture.
    """
    whole = [c for c in cards if c.corners >= 2 and
             max(np.hypot(p[0] - q[0], p[1] - q[1]) for p in c.points for q in c.points) > 70]

    def artwork(c, w) -> bool:
        if w is c or w.corners < c.corners or w.score < c.score * .8:
            return False
        if all(covers(w, p, 11) for p in c.points):
            return True
        # Nearer the edge it could be a card lying on top, but that one would hide a corner of the first.
        return c.corners == 1 and covers(w, c.points[0], 1.5) and any(covers(c, p, -4) for p in w.points)

    return [c for c in cards if not any(artwork(c, w) for w in whole)]


def _other_card(k: Track, c: Card) -> bool:
    """A clear reading of another rank: after a split a new card often lands where the pair lay."""
    return k.reported and c.probs.max() > .8 and k.probs[int(c.probs.argmax())] < .05


def _apart(k: Track, c: Card) -> float:
    """How far a reading is from a known card, in mm."""
    gap = float(np.hypot(c.x - k.x, c.y - k.y)) + OTHER_RANK * (c.rank != k.rank)
    if gap > SAME_PLACE and c.rank == k.rank:
        # One corner alone may point to the wrong centre, but it is still the same corner.
        corner = min(float(np.hypot(p[0] - q[0], p[1] - q[1])) for p in k.points for q in c.points)
        if corner < SAME_PLACE / 2:
            return corner
    return gap


def _same_print(new, old) -> bool:
    """One card read twice, as happens with aces that have a letter in all four corners.

    Two equal cards show two corners closer together than any two on one card.
    """
    if new.ends == 1 and min((np.hypot(new.points[0][0] - x, new.points[0][1] - y) for x, y in old.marks), default=9) < 4:
        return True                             # a known corner of a half hidden card, whatever it reads as
    gap = np.hypot(new.x - old.x, new.y - old.y)
    if new.probs.argmax() != old.probs.argmax() or gap > 22:
        return False
    if new.last == old.last and two_cards(new.points, old.points):
        return False
    parallel = abs((new.up - old.up + 90) % 180 - 90) < 25
    return (gap < 14 and parallel) or any(np.hypot(a - c, b - d) < 5 for a, b in new.points for c, d in old.points)


FACE = tuple((dx, dy) for dx in (-20, -10, 0, 10, 20) for dy in (-30, -20, -10, 0, 10, 20, 30))    # mm, over a card


class ZoneTracker:
    def __init__(self, zone: Zone, away: float = LIFTED):
        self.zone, self.away = zone, away
        self.size = int((zone.w + 2 * MARGIN) * PX_MM), int((zone.h + 2 * MARGIN) * PX_MM)
        self.to_mm = np.array([[1 / PX_MM, 0, zone.x - MARGIN], [0, 1 / PX_MM, zone.y - MARGIN], [0, 0, 1]])
        self.tracks: list[Track] = []
        self.empty: np.ndarray | None = None        # small picture of the bare table
        self.looks: deque = deque(maxlen=5)         # the last pictures, until the bare table is known
        self.spare: np.ndarray | None = None        # the same from before a shuffle
        self.previous: np.ndarray | None = None
        self.still = 0
        self.taken = False                          # something is seen lying here
        self.cards: list[Card] = []
        self.lifted: list[Track] = []
        self.prints: deque = deque(maxlen=40)       # (x, y, rank) of felt printing that reads as a card
        self.blank_since: float | None = None

    def picture(self, frame, homography) -> np.ndarray:
        return cv2.warpPerspective(frame, homography @ self.to_mm, self.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)

    def unchanged(self, picture) -> bool:
        """Compares with the last frame, ignoring noise."""
        small = cv2.resize(picture, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA).astype(np.int16)
        same = self.previous is not None and float(np.abs(small - self.previous).max()) < 14
        self.previous = small
        self.still = self.still + 1 if same else 0
        return same

    @property
    def settled(self) -> bool:
        """Nothing left to learn while the picture stays the same."""
        return self.still > 4 and self.empty is not None and all(t.reported or t.instead or t.n == 0 for t in self.tracks)

    def is_bare(self, x, y, reach=FACE) -> bool:
        """The table shows at (x, y) mm, judged on small patches.

        A card gets many, because a black pip looks like dark felt.
        """
        if self.empty is None or self.previous is None:
            return False
        # A hand may have rested on the table when it was learned, so the look from before the shuffle counts too.
        return any(self._matches(then, x, y, reach) for then in (self.empty, self.spare) if then is not None)

    def _matches(self, table, x, y, reach) -> bool:
        k = PX_MM / 8
        hits = 0
        for dx, dy in reach:
            u = int((x + dx - self.zone.x + MARGIN) * k)
            v = int((y + dy - self.zone.y + MARGIN) * k)
            if not (0 <= v < self.previous.shape[0] and 0 <= u < self.previous.shape[1]):
                hits += 1
                continue
            now, then = self.previous[v, u].astype(float), table[v, u].astype(float)
            hits += np.abs(now - then).max() < 10 + .22 * then.max()
        return hits >= .8 * len(reach)

    def update(self, cards: list[Card], t: float) -> list[Track]:
        """Cards in table mm. Returns tracks that have just been confirmed."""
        # The clear table must not be learned while cards lie on it. One corner may be printing on the felt.
        self.taken = any(c.corners >= 2 for c in cards)
        if not self._ready():
            return []
        # Printing on the felt can look like the corner of a card.
        cards = drop_artwork([c for c in cards if not self._printed(c)])
        self.cards = cards
        free = set(range(len(cards)))
        pairs = sorted((_apart(k, c), i, j)
                       for i, k in enumerate(self.tracks) for j, c in enumerate(cards))
        matched = set()
        for gap, i, j in pairs:
            if gap > SAME_PLACE or i in matched or j not in free or _other_card(self.tracks[i], cards[j]):
                continue
            matched.add(i)
            free.discard(j)
            self._see(self.tracks[i], cards[j], t)
        for i, k in enumerate(self.tracks):
            if i not in matched:
                k.bare = k.bare + 1 if self.is_bare(k.x, k.y) else 0
        for j in free:
            c = cards[j]
            k = Track(c.x, c.y, c.up, c.points, t, t)
            self._see(k, c, t)
            self.tracks.append(k)

        new = []
        for k in self.tracks:
            if k.reported or k.last < t or t - k.first < WATCH or k.n < (CONFIRM if k.ends >= 2 else CONFIRM_ONE):
                continue
            twin = any(q is not k and q.ends >= 2 and q.rank == k.rank and np.hypot(q.x - k.x, q.y - k.y) < TWIN for q in self.tracks)
            if k.ends < 2 and k.score / k.n < (TWIN_FAINT if twin else FAINT):
                continue
            p = k.probs
            if max(p[TAGS == v].sum() for v in (1, 0, -1)) < SURE and k.n < PATIENCE:
                continue
            if any(_same_print(k, r) for r in self.tracks if r is not k and r.reported):
                k.n = -1
                continue
            k.instead = any(r.reported and np.hypot(r.x - k.x, r.y - k.y) < SAME_PLACE for r in self.tracks)
            if k.instead:                   # one of the two is wrong, unless the first card turns up elsewhere
                continue
            old, wait = self._moved_from(k, t)
            if wait:
                continue
            old = old or self._put_back(k)
            if old is not None:
                old.x, old.y, old.up, old.points, old.last, old.bare = k.x, k.y, k.up, k.points, t, 0
                old.marks = k.marks
                k.n = -1
                continue
            k.reported = True
            new.append(k)
        self.lifted = [k for k in self.lifted if t - k.last < self.away + 3] + [k for k in self.tracks if k.reported and k.bare == 3]
        # An unreported card that vanished was something passing by.
        self.tracks = [k for k in self.tracks if k.n >= 0 and k.bare < 3 and (k.reported or t - k.last < .5)]
        self._learn_empty(t)
        return new

    def _see(self, k: Track, c: Card, t: float) -> None:
        w = .3 if k.n else 1.0
        if np.hypot(c.x - k.x, c.y - k.y) <= SAME_PLACE:
            k.x, k.y, k.up = k.x + w * (c.x - k.x), k.y + w * (c.y - k.y), c.up
        k.points, k.last, k.bare = c.points, t, 0
        if c.corners >= 2:
            k.marks = c.points
        k.log += np.log(np.maximum(c.probs, 1e-4)) * (1 if c.corners == 1 else 1.5)
        k.n += 1
        k.score += c.score
        k.ends = max(k.ends, c.corners)

    def _printed(self, c: Card) -> bool:
        """Read off the bare felt, or a lone corner where the bare felt has read the same before.

        A logo such as "A1" stays readable while a chip or a hand covers part of it.
        """
        x, y = c.points[0]
        known = any(rank == c.rank and np.hypot(x - u, y - v) < SAME_PLACE for u, v, rank in self.prints)
        if self.is_bare(c.x, c.y):
            if not known:
                self.prints.append((x, y, c.rank))
            return True
        return known and c.corners == 1

    def _put_back(self, new: Track) -> Track | None:
        """A dealer may pick a card up, for example to turn the hole card with it, and lay it down again."""
        for k in self.lifted:
            if new.first - k.last < self.away and k.probs[int(new.probs.argmax())] >= .5:
                self.lifted.remove(k)
                self.tracks.append(k)
                return k
        return None

    def _moved_from(self, new: Track, t: float) -> tuple[Track | None, bool]:
        """A reported card of the same rank that is missing from a place where it would be seen.

        While a hand hides that place there is no telling, so the second value asks to wait.
        A card that stays hidden is taken to have been slid aside when the new one is near.
        """
        wait = False
        for k in self.tracks:
            if k is new or not k.reported or k.last >= new.first or k.probs[int(new.probs.argmax())] < .5:
                continue
            if np.hypot(k.x - new.x, k.y - new.y) < 13 or self.is_bare(k.x, k.y):
                return k, False
            if any(q is not k and q.instead and q.last == t and np.hypot(q.x - k.x, q.y - k.y) < SAME_PLACE for q in self.tracks):
                return k, False         # another card lies there now, as after a split
            if self.away == PEEKED and new.first - k.last < PEEKED:
                return k, False         # a dealer lays cards side by side, so one that is gone was moved, not covered
            others = [c for c in self.cards if min(np.hypot(c.x - q.x, c.y - q.y) for q in (k, new)) > SAME_PLACE]
            if not any(all(covers(c, p) for p in k.points) for c in others):
                waited = t - new.first > HIDDEN
                if not self._looks_hidden(k) or (waited and np.hypot(k.x - new.x, k.y - new.y) < NEARBY):
                    return k, False
                wait = wait or not waited
        return None, wait

    def _looks_hidden(self, k: Track) -> bool:
        """Something that is neither card nor bare table lies over the corner, such as a hand."""
        x, y = k.points[0]
        u, v = int((x - self.zone.x + MARGIN) * PX_MM / 8), int((y - self.zone.y + MARGIN) * PX_MM / 8)
        h, w = self.previous.shape[:2]
        p = self.previous[min(max(v, 0), h - 1), min(max(u, 0), w - 1)].astype(float)
        return p.max() - p.min() > .3 * max(p.max(), 1)

    def _ready(self) -> bool:
        """The first still picture with nothing on it is taken as the bare table.

        A shaking camera makes sharp edges flicker, so a few cells may differ from one frame to the next.
        """
        if self.empty is None:
            self.looks.append(self.previous.astype(np.float32))
            if self.taken:
                self.looks.clear()
            if len(self.looks) == self.looks.maxlen:
                middle = np.median(self.looks, 0)
                if max((np.abs(q - middle).max(2) > 14).mean() for q in self.looks) < .02:
                    self.empty = middle
        if self.empty is None and self.taken and self.spare is not None:
            self.empty = self.spare                 # dealt before there was a clear look at the table
        return self.empty is not None

    def forget(self) -> None:
        """Start again, for example after a shuffle."""
        self.clear()
        self.spare = self.spare if self.empty is None else self.empty
        self.empty = self.blank_since = self.previous = None
        self.looks.clear()
        self.still = 0

    def _learn_empty(self, t: float) -> None:
        """Follows slow changes of light. Anything that looks different is left alone unless it stays."""
        if self.blank_since is None or self.still == 0 or self.cards or self.taken:
            self.blank_since = t
        blank = t - self.blank_since
        now = self.previous.astype(np.float32)
        if blank > STUCK:                           # nothing here for a long time, whatever was remembered
            self.tracks = [k for k in self.tracks if not k.reported]
            self.empty = now
        elif blank > 1.5 and not self.tracks:
            self.empty = now
        elif blank > .3 and not self.tracks:
            near = np.abs(now - self.empty).max(2, keepdims=True) < 10 + .22 * self.empty.max(2, keepdims=True)
            self.empty = np.where(near, .8 * self.empty + .2 * now, self.empty)

    def clear(self) -> None:
        self.tracks, self.lifted = [], []


@dataclass
class _Chip:
    x: float
    y: float
    votes: dict = field(default_factory=dict)
    n: int = 0
    bare: int = 0


class TrayTracker(ZoneTracker):
    """Remembers the chips on one betting spot, so that a hand over them does not lower the bet."""

    REACH = ((0, 0), (-10, 0), (10, 0), (0, -10), (0, 10))

    def __init__(self, zone: Zone):
        super().__init__(zone)
        self.chips: list[_Chip] = []

    def clear(self) -> None:
        super().clear()
        self.chips = []

    def see(self, chips: list[Chip], t: float) -> None:
        self.taken = bool(chips)            # bets may go down before the clear table was ever seen
        self._ready()
        # No check against the clear table: it is learned only when no chip is seen, and a red chip on red felt looks alike.
        free = list(self.chips)
        for c in chips:
            k = min(free, key=lambda k: np.hypot(k.x - c.x, k.y - c.y), default=None)
            if k is None or np.hypot(k.x - c.x, k.y - c.y) > 18:
                k = _Chip(c.x, c.y)
                self.chips.append(k)
            else:
                free.remove(k)
            k.x, k.y, k.n, k.bare = c.x, c.y, k.n + 1, 0
            k.votes[c.colour] = k.votes.get(c.colour, 0) + c.score
        for k in free:
            gone = self.is_bare(k.x, k.y, self.REACH) if self.empty is not None else self.still > 0
            k.bare = k.bare + 1 if gone else 0
        self.chips = [k for k in self.chips if k.bare < 3 and not (k in free and k.n < 3)]
        self.cards = self.chips             # keeps the bare table from being learned while chips are down
        self._learn_empty(t)

    def colours(self) -> list[str]:
        return [max(k.votes, key=k.votes.get) for k in self.chips if k.n >= 3]
