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
from .table import UNKNOWN

MARGIN = 18.0               # mm read around a zone
SAME_PLACE = 9.0            # mm a resting card may seem to move between frames
ENDS = 32.0                 # mm between the middles of a card worked out from either end, at most, when the readings are poor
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
AGREED = .65                # least share of the readings of one chip that must name the same colour
JUST = 2.0                  # seconds since it was last seen in which a card that is covered now was slid, not dealt over
CLEAR = .8                  # score of a single corner that needs no second look
RESTED = .25                # seconds a card must have lain still to count when it is taken away before WATCH is over
TAGS = np.array(HI_LO)


@dataclass(eq=False)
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
    off: int = 0                    # sightings in a row that put its middle somewhere else
    left: float = -9.0              # when that was first seen
    reported: bool = False
    marks: tuple = ()               # its corners when two were last seen at once
    instead: bool = False           # reads as another rank in the place of a reported card
    reread: bool = False            # and is that same card, whatever rank it shows
    slid: float = -1e9              # when it was last found somewhere else than before
    origin: tuple = ()              # where it was first seen, then where it lay when it was reported
    seen: deque = field(default_factory=lambda: deque(maxlen=60))       # the last sightings, (seconds, card as it was read)

    @property
    def probs(self) -> np.ndarray:
        # Frames of the same card are not independent, so their evidence is shared out.
        e = self.log / max(self.n, 1) * min(self.n, 3)
        e = np.exp(e - e.max())
        return e / e.sum()

    @property
    def rank(self) -> str:
        return RANKS[int(self.probs.argmax())]

    def pulled_from(self, other: "Track") -> bool:
        """No longer lies beside the other as it was dealt."""
        if not (self.origin and other.origin):
            return True
        now, then = (np.subtract(p, q) for p, q in (((self.x, self.y), (other.x, other.y)), (self.origin, other.origin)))
        return np.hypot(*(now - then)) > 2 * SAME_PLACE

    def across(self, other: "Track") -> bool:
        """Lies crosswise to the other, as dealers lay the only card a double gets."""
        return abs((self.up - other.up) % 180 - 90) < 30

    def dealt_after(self, other: "Track") -> bool:
        """Came down as a new card when the other was last seen, and has lain there since."""
        return (self.reported and self.first > other.last - .5 and self.slid < other.last
                and np.hypot(self.x - self.origin[0], self.y - self.origin[1]) < SAME_PLACE)


def together(a: Track, b: Track) -> int:
    """Pictures that show both. Two cards that lie side by side show up together, one card read in two ways never does."""
    then = dict(b.seen)
    return sum(t in then and not _two_ends(c, then[t]) for t, c in a.seen)


def _two_ends(a: Card, b: Card) -> bool:
    """Whether these could be the two ends of one card, each read a little off, so that they weren't taken for one."""
    return (a.corners == b.corners == 1 and np.hypot(a.x - b.x, a.y - b.y) < ENDS
            and np.hypot(a.points[0][0] - b.points[0][0], a.points[0][1] - b.points[0][1]) > CARD_W - 2 * SAME_PLACE)


def covers(card, point, inset: float = -1.0) -> bool:
    """Whether `point` lies within the card, at least `inset` mm from its edge."""
    t = np.deg2rad(card.up)
    dx, dy = point[0] - card.x, point[1] - card.y
    u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
    return abs(u) < CARD_W / 2 - inset and abs(v) < CARD_H / 2 - inset


def drop_artwork(cards: list[Card]) -> list[Card]:
    """Removes readings that come from the print of a card that is read already.

    A card with both opposite corners in view has nothing lying on it, so a corner
    in its middle can only be part of its own picture.
    """
    def artwork(c, w) -> bool:
        if w is c or w.corners < max(c.corners, 2) or w.score < c.score * .8:
            return False
        if max(np.hypot(p[0] - q[0], p[1] - q[1]) for p in w.points for q in w.points) > 70:
            if all(covers(w, p, 11) for p in c.points):
                return True
            # Nearer the edge it could be a card lying on top, but that one would hide a corner of the first.
            return c.corners == 1 and covers(w, c.points[0], 1.5) and any(covers(c, p, -4) for p in w.points)
        # Only one side in view, as of an ace with a letter in each corner that is half covered. On top, a card would hide
        # all that is seen of it, and below, its own corner would not show.
        return c.corners == 1 and covers(w, c.points[0]) and all(covers(c, p, 1.5) for p in w.points)

    return [c for c in cards if not any(artwork(c, w) for w in cards)]


def _other_card(k: Track, c: Card) -> bool:
    """A clear reading of another rank: after a split a new card often lands where the pair lay."""
    return (k.reported or k.n >= CONFIRM) and c.probs.max() > .8 and k.probs[int(c.probs.argmax())] < .05


def _apart(k: Track, c: Card) -> float:
    """How far a reading is from a known card, in mm."""
    gap = float(np.hypot(c.x - k.x, c.y - k.y)) + OTHER_RANK * (c.rank != k.rank)
    if c.rank == k.rank:
        # One corner alone may point to the wrong centre, but it is still the same corner.
        corner = min(float(np.hypot(p[0] - q[0], p[1] - q[1])) for p in k.marks or k.points for q in c.points)
        if gap <= SAME_PLACE:
            return min(gap, corner)
        if corner < SAME_PLACE / 2:
            return corner + SAME_PLACE / 2          # less sure than a card that lies there, or it could take that one's reading and leave it over as new
    return gap


def _turned(card, offsets) -> np.ndarray:
    """Points given from the middle of a card, in mm on the table."""
    a = np.deg2rad(card.up)
    return np.asarray(offsets) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (card.x, card.y)


def _four(card) -> np.ndarray:
    """Where a card with a rank in each corner shows them, going by those that were seen."""
    a = np.deg2rad(card.up)
    own = np.abs((np.asarray(card.marks) - (card.x, card.y)) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]))
    u, v = own.mean(0)
    return _turned(card, [(-u, -v), (u, -v), (u, v), (-u, v)])


def _misread(a, b) -> bool:
    """One card read as two ranks by turns, or as another at each end, as in a blurred picture. Two cards never show their corners in the same places."""
    if a.probs.argmax() == b.probs.argmax() or sum(t >= b.first for t, _ in a.seen) < 3 or sum(t >= a.first for t, _ in b.seen) < 3:
        return False                            # one came when the other was gone, as when a hand is slid along
    if a.marks and b.marks and all(min(np.hypot(x - u, y - v) for u, v in b.marks) < 4 for x, y in a.marks):
        return True
    if np.hypot(a.x - b.x, a.y - b.y) > 14 or abs((a.up - b.up + 90) % 180 - 90) > 25:
        return False
    if a.marks and b.marks:
        return np.hypot(a.x - b.x, a.y - b.y) < SAME_PLACE
    if not a.marks and not b.marks:
        return False
    one, two = (b, a) if a.marks else (a, b)
    x, y = one.points[0]
    if min(np.hypot(x - u, y - v) for u, v in _four(two)) < 5:
        return True
    # In such a picture the turn and the middle are off. But all corners of a card lie equally far from halfway between two opposite ones.
    p, q = two.marks[:2]
    half = np.hypot(p[0] - q[0], p[1] - q[1]) / 2
    return half > 36 and abs(np.hypot(x - (p[0] + q[0]) / 2, y - (p[1] + q[1]) / 2) - half) < 6


def _same_print(new, old) -> bool:
    """One card read twice, as happens with aces that have a letter in all four corners.

    Two equal cards show two corners closer together than any two on one card.
    """
    if new.probs.argmax() == old.probs.argmax() and new.first <= old.last and not together(new, old):
        return True
    if _misread(new, old):
        return True
    if new.probs.argmax() == old.probs.argmax() and any(np.hypot(a - c, b - d) < 4 for a, b in new.points for c, d in (*old.points, *old.marks)):
        return True                             # no corner belongs to two cards
    if new.ends == 1 and min((np.hypot(new.points[0][0] - x, new.points[0][1] - y) for x, y in old.marks), default=9) < 4:
        return True                             # a known corner of a half hidden card, whatever it reads as
    if (new.ends == 1 and new.last == old.last and together(new, old) > 1
            and min(np.hypot(new.points[0][0] - x, new.points[0][1] - y) for x, y in old.points) < SAME_PLACE - 1):
        return True                             # two ranks don't fit there side by side, so one was read as another
    if (new.probs.argmax() == old.probs.argmax() and new.ends == 1 and old.ends >= 3 and old.marks
            and any(np.hypot(a - c, b - d) < 15 for a, b in new.points for c, d in _four(old))):
        return True                             # the corner of an ace that had not been read yet
    gap = np.hypot(new.x - old.x, new.y - old.y)
    turn = abs((new.up - old.up + 90) % 180 - 90)
    if new.probs.argmax() != old.probs.argmax() or gap > 22:
        return False
    if new.ends >= 2 and old.ends >= 2 and gap < SAME_PLACE and turn < 25:
        return True                             # a card this close under another would show no corner
    if new.last == old.last and two_cards(new.points, old.points):
        return False
    return (gap < 14 and turn < 25) or any(np.hypot(a - c, b - d) < 5 for a, b in new.points for c, d in old.points)


class Brightness:
    """How much brighter the whole table is now than in the first picture, per colour, so that a lamp or the camera's own settings don't pass for something on the felt.

    Taken from the middle of all places on the table, as cards, chips and hands cover only a part of it.
    """

    SMALL = .04                 # a difference that is left alone
    RANGE = .15                 # a change within `SPAN` seconds that may cost cards
    SPAN = 5.0

    def __init__(self, width: float, height: float):
        n = 64, max(int(64 * height / width), 8)
        self.size, self.to_mm = n, np.diag([width / n[0], height / n[1], 1.0])
        self.first: np.ndarray | None = None
        self.gain = np.ones(3, np.float32)
        self.recent: deque = deque()

    def see(self, frame, homography, t: float) -> np.ndarray:
        now = cv2.warpPerspective(frame, homography @ self.to_mm, self.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        if self.first is None:
            self.first = now
        good = (self.first > 12) & (self.first < 240) & (now > 4) & (now < 250)
        ratio = np.where(good, now / np.maximum(self.first, 1), np.nan)
        if good.any(axis=2).mean() < .1:
            return self.gain                    # a black picture says nothing
        whole = float(np.nanmedian(ratio))
        each = [float(np.nanmedian(ratio[..., i])) if good[..., i].mean() > .1 else whole for i in range(3)]
        gain = np.clip(np.float32(each), .2, 5)
        self.gain = np.ones(3, np.float32) if np.abs(gain - 1).max() < self.SMALL else gain
        self.recent.append((t, whole))
        while self.recent[0][0] < t - self.SPAN:
            self.recent.popleft()
        return self.gain

    @property
    def unsteady(self) -> bool:
        levels = [g for _, g in self.recent]
        return bool(levels) and max(levels) > (1 + self.RANGE) * min(levels)


FACE = tuple((dx, dy) for dx in (-20, -10, 0, 10, 20) for dy in (-30, -20, -10, 0, 10, 20, 30))    # mm, over a card


WHOLE = np.array([(dx, dy) for dx in range(-27, 28, 9) for dy in range(-39, 40, 13)])               # the same up to the edges


class ZoneTracker:
    def __init__(self, zone: Zone, away: float = LIFTED):
        self.zone, self.away = zone, away
        self.size = int((zone.w + 2 * MARGIN) * PX_MM), int((zone.h + 2 * MARGIN) * PX_MM)
        self.to_mm = np.array([[1 / PX_MM, 0, zone.x - MARGIN], [0, 1 / PX_MM, zone.y - MARGIN], [0, 0, 1]])
        self.tracks: list[Track] = []
        self.empty: np.ndarray | None = None        # small picture of the bare table
        self.looks: deque = deque(maxlen=5)         # the last pictures, until the bare table is known
        self.spare: np.ndarray | None = None        # the same from before a shuffle
        self.previous: np.ndarray | None = None     # the last small picture, in the light of the first one
        self.light = np.ones(3, np.float32)
        self.still = 0
        self.taken = False                          # something is seen lying here
        self.cards: list[Card] = []
        self.lifted: list[Track] = []
        self.glimpsed: list[Track] = []             # seen for a moment, too short to be counted by itself
        self.prints: deque = deque(maxlen=40)       # (x, y, rank) of felt printing that reads as a card
        self.blank_since: float | None = None

    def picture(self, frame, homography) -> np.ndarray:
        return cv2.warpPerspective(frame, homography @ self.to_mm, self.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)

    def unchanged(self, picture) -> bool:
        """Compares with the last frame, ignoring noise."""
        small = cv2.resize(picture, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
        small = (small if (self.light == 1).all() else np.rint(small / self.light)).astype(np.int16)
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

    def gone(self, k: Track, *more: Track) -> bool:
        """The table shows where the card lay, at least in what the other cards leave open of that place."""
        others = [c for c in (*self.cards, *more) if np.hypot(c.x - k.x, c.y - k.y) > SAME_PLACE]
        # A cell of the small picture is 5 mm wide, so one at the edge of another card shows a bit of both.
        reach = [(x - k.x, y - k.y) for x, y in _turned(k, WHOLE) if not any(covers(c, (x, y), -6) for c in others)]
        return len(reach) >= 8 and self.is_bare(k.x, k.y, reach)

    def _cells(self, x, y, reach) -> list[tuple[int, int]]:
        """The cells of the small picture at these offsets from (x, y). What lies outside it says nothing."""
        k = PX_MM / 8
        at = [(int((y + dy - self.zone.y + MARGIN) * k), int((x + dx - self.zone.x + MARGIN) * k)) for dx, dy in reach]
        return [(v, u) for v, u in at if 0 <= v < self.previous.shape[0] and 0 <= u < self.previous.shape[1]]

    def _matches(self, table, x, y, reach) -> bool:
        at = self._cells(x, y, reach)
        hits = 0
        for c in at:
            now, then = self.previous[c].astype(float), table[c].astype(float)
            hits += np.abs(now - then).max() < 10 + .22 * then.max()
        return hits >= .8 * len(at)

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
                k.bare = k.bare + 1 if self.gone(k) else 0
                if k.bare == 1:
                    k.left = t
        for j in free:
            c = cards[j]
            k = Track(c.x, c.y, c.up, c.points, t, t, origin=(c.x, c.y))
            self._see(k, c, t)
            self.tracks.append(k)

        new = []
        for k in self.tracks:
            taken = self._taken_away(k, t)      # now or never
            if k.reported or k.n < (CONFIRM if k.ends >= 2 or taken else CONFIRM_ONE):
                continue
            if taken:
                pass
            elif k.last < t or t - k.first < WATCH:
                continue
            twin = any(q is not k and q.ends >= 2 and q.rank == k.rank and np.hypot(q.x - k.x, q.y - k.y) < TWIN for q in self.tracks)
            if k.ends < 2 and k.score / k.n < (TWIN_FAINT if twin else FAINT):
                continue
            p = k.probs
            if max(p[TAGS == v].sum() for v in (1, 0, -1)) < SURE and k.n < PATIENCE:
                continue
            if any(not r.reported and r.n > 0 and r.score > k.score and _misread(k, r) for r in self.tracks):
                continue                        # the rank that is read more often is told
            twice = next((r for r in self.tracks if r is not k and r.reported and _same_print(k, r)), None)
            if twice:
                if k.last > twice.last:         # this is how it shows now
                    twice.x, twice.y, twice.up, twice.points, twice.last, twice.bare = k.x, k.y, k.up, k.points, k.last, 0
                    twice.seen.extend(q for q in k.seen if q[0] > twice.seen[-1][0])
                k.n = -1
                continue
            under = [r for r in self.tracks if r.reported and np.hypot(r.x - k.x, r.y - k.y) < SAME_PLACE]
            k.instead = bool(under)
            k.reread = bool(under) and (k.reread or any(self._reread(k, r) for r in under))
            if k.reread:                        # one of the two is wrong, unless the first card turns up elsewhere
                continue
            old, wait = self._moved_from(k, t)
            if wait:
                continue
            old = old or self._put_back(k)
            if old is not None:
                old.x, old.y, old.up, old.points, old.last, old.bare, old.slid = k.x, k.y, k.up, k.points, k.last, 0, t
                old.seen = k.seen
                old.marks = k.marks
                k.n = -1
                continue
            k.reported, k.origin = True, (k.x, k.y)
            new.append(k)
        if not any(k.reported for k in self.tracks):
            self.lifted = [k for k in self.lifted if t - k.last < self.away + 3]
        self.lifted += [k for k in self.tracks if k.reported and k.bare == 3]
        # An unreported card that vanished was something passing by.
        kept = [k for k in self.tracks if k.n >= 0 and k.bare < 3 and (k.reported or t - k.last < .5)]
        self.glimpsed = [k for k in self.glimpsed if t - k.last < 3] + [
            k for k in self.tracks if k not in kept and not k.reported and not k.instead and k.n >= 2]
        self.tracks = kept
        self._learn_empty(t)
        return new

    @staticmethod
    def _taken_away(k: Track, t: float) -> bool:
        """A card that lay still and is gone again, such as the dealer's last one when the table is cleared at once."""
        moved, lay = np.hypot(k.x - k.origin[0], k.y - k.origin[1]), k.last - k.first
        if t - k.last <= .2:
            return False
        if k.ends < 2:                          # half in view, so it has to be clearer
            return lay >= 2 * RESTED and moved < SAME_PLACE / 2 and k.score / k.n > CLEAR
        return (lay >= RESTED and moved < SAME_PLACE / 2) or (lay >= 2 * RESTED and moved < 2 * SAME_PLACE)

    @staticmethod
    def _reread(new: Track, old: Track) -> bool:
        """The card that lay here now reads differently. One laid on top takes a moment to land, and never lies exactly alike."""
        turn = abs((new.up - old.up + 90) % 180 - 90)
        alike = turn < 5 or all(min((np.hypot(x - u, y - v) for u, v in old.marks), default=9) < 4 for x, y in new.points)
        return new.first - old.last < .3 and np.hypot(new.x - old.x, new.y - old.y) < 3 and alike

    def _see(self, k: Track, c: Card, t: float) -> None:
        w = .3 if k.n else 1.0
        if np.hypot(c.x - k.x, c.y - k.y) <= SAME_PLACE:
            k.x, k.y, k.up = k.x + w * (c.x - k.x), k.y + w * (c.y - k.y), c.up
            k.off = 0
        elif c.corners >= 2 and not any(q is not k and q.rank == c.rank and np.hypot(q.x - c.x, q.y - c.y) < NEARBY / 2 for q in self.tracks):
            # Known by a corner. The old middle was wrong if this one stays, as when corners of two equal cards were joined.
            k.off += 1
            if k.off >= CONFIRM:
                k.x, k.y, k.up, k.off = c.x, c.y, c.up, 0
        k.points, k.last, k.bare = c.points, t, 0
        k.seen.append((t, c))
        if c.corners >= 2:
            k.marks = c.points
        k.log += np.log(np.maximum(c.probs, 1e-4)) * (1 if c.corners == 1 else 1.5)
        k.n += 1
        k.score += c.score
        k.ends = max(k.ends, c.corners)

    def _printed(self, c: Card) -> bool:
        """Read off the bare felt, or a lone corner where the bare felt has read the same before.

        A printed letter A stays readable while a chip or a hand covers part of it.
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
            # Nobody lays a card down exactly where it was, so while others of its round lie there it was only out of sight.
            exactly = (np.hypot(new.x - k.x, new.y - k.y) < 3 and abs((new.up - k.up + 90) % 180 - 90) < 5
                       and any(q.reported and q.first < k.last < q.last for q in self.tracks))
            nudged = new.first - k.left < .3 and np.hypot(new.x - k.x, new.y - k.y) < NEARBY        # while something hid it
            if (exactly or nudged or new.first - k.last < self.away) and k.probs[int(new.probs.argmax())] >= .5:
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
            # Seen together they are two. Once may be a blurred look, and a corner of each of two equal cards can pass for a third for half a second.
            if k is new or not k.reported or together(k, new) > (1 if len(k.points) > 1 or len(k.seen) >= CONFIRM_ONE else 3) or k.probs[int(new.probs.argmax())] < .5:
                continue
            if np.hypot(k.x - new.x, k.y - new.y) < 13 or self.gone(k):
                return k, False
            if any(q is not k and q.instead and q.last == t and np.hypot(q.x - k.x, q.y - k.y) < SAME_PLACE for q in self.tracks):
                return k, False         # another card lies there now, as after a split
            if self.away == PEEKED and new.first - k.last < PEEKED:
                return k, False         # a dealer lays cards side by side, so one that is gone was moved, not covered
            others = [c for c in self.cards if min(np.hypot(c.x - q.x, c.y - q.y) for q in (k, new)) > SAME_PLACE]
            hiding = [c for c in others if all(covers(c, p) for p in k.points)]
            waited = t - new.first > HIDDEN
            if hiding:
                over = [q for q in self.tracks for c in hiding if q is not k and np.hypot(c.x - q.x, c.y - q.y) < SAME_PLACE]
                if any(not q.reported and not q.instead for q in over) and not waited:
                    wait = True         # what hides it may itself turn out to have been slid
                elif new.first - k.last < JUST and not (over and all(q.dealt_after(k) and q.first < new.first - .5 for q in over)):
                    # Should it have been a new card after all, then the old one is counted when it shows again.
                    return k, False
            else:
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
        elif blank > .3 and not self.tracks and self.empty is not None:
            near = np.abs(now - self.empty).max(2, keepdims=True) < 10 + .22 * self.empty.max(2, keepdims=True)
            self.empty = np.where(near, .8 * self.empty + .2 * now, self.empty)

    def clear(self) -> None:
        self.tracks, self.lifted, self.glimpsed = [], [], []


@dataclass
class _Chip:
    x: float
    y: float
    votes: dict = field(default_factory=dict)
    n: int = 0
    bare: int = 0


class FixedZone(ZoneTracker):
    """A zone of a film without markers. Nobody films a clear table first there, so it is pieced together while the game runs.

    Each cell of the small picture is learned by itself, once it has been still for a while with no card on it.
    The look before that is kept as well, because what was still may have been a resting hand.
    """

    LEARN = 1.5                 # seconds a cell must have been still
    UNSEEN = 3.0                # seconds without a sighting after which a card in a still place is taken to be gone
    LIGHT = 25                  # the most a camera that adjusts itself may lift or lower the whole picture

    def __init__(self, zone: Zone, away: float = LIFTED):
        super().__init__(zone, away)
        self.older = self.anchor = self.since = None
        self.guessed = None                     # cells under the cards of a round that was under way at the start, until they are seen bare
        self.read = 0.0                         # when a card was last read here

    @property
    def settled(self) -> bool:
        """A card that was not seen last time may be gone from a place where the bare table isn't known, and that takes some seconds to tell."""
        return super().settled and (not self.guessed.any() or all(
            any(np.hypot(c.x - k.x, c.y - k.y) < CARD_H for c in self.cards) for k in self.tracks if k.reported))

    def _matches(self, table, x, y, reach) -> bool:
        return self._bare_share(table, x, y, reach) >= .8

    def _bare_share(self, table, x, y, reach) -> float:
        now = self.previous.astype(np.float32)
        light = np.clip(np.median(now - table, (0, 1)), -self.LIGHT, self.LIGHT)
        felt = np.median(table, (0, 1))
        looks = [table] if self.older is None else [table, self.older]
        at = self._cells(x, y, reach)
        hits = sum(any(np.abs(now[c] - then - by).max() < 10 + .22 * then.max()
                       for then in (*(q[c] for q in looks), felt) for by in (0, light)) for c in at)
        return hits / len(at) if at else 1.0

    def update(self, cards: list[Card], t: float) -> list[Track]:
        now = self.previous.astype(np.float32)
        v, u = np.mgrid[:now.shape[0], :now.shape[1]] * 8 / PX_MM - MARGIN
        near = lambda x, y: np.hypot(u + self.zone.x - x, v + self.zone.y - y) <= np.hypot(CARD_W, CARD_H) / 2 + 5  # noqa: E731
        if self.empty is None:                      # what lies under cards that are there already is guessed to be plain felt
            self.empty, self.guessed = now.copy(), np.zeros(now.shape[:2], bool)
            for c in cards:
                self.guessed |= near(c.x, c.y)
                if c.corners >= 2:
                    self.empty[near(c.x, c.y)] = np.median(now, (0, 1))
        if self.anchor is None:
            self.anchor, self.since = now.copy(), np.full(now.shape[:2], t)
        moved = np.abs(now - self.anchor).max(2) > 14
        self.anchor[moved], self.since[moved] = now[moved], t
        new = super().update(cards, t)
        seen = [(c.x, c.y) for c in self.cards] + [(k.x, k.y) for k in self.tracks]
        free = t - self.since > self.LEARN
        for x, y in seen:
            free &= ~near(x, y)
        other = free & (np.abs(now - self.empty).max(2) > 10 + .22 * self.empty.max(2))
        if self.older is None:
            self.older = self.empty.copy()
        self.older[other] = self.empty[other]
        self.empty = np.where(free[..., None], now, self.empty)
        self.guessed &= ~free
        if self.cards:
            self.read = t
        left = [k for k in self.tracks if self._left(k, t)]
        self.lifted += left
        self.tracks = [k for k in self.tracks if k not in left]
        return new

    def _printed(self, c: Card) -> bool:
        """No print shows two opposite corners of a card. Read where the table seems bare, that look was learned from a card."""
        return c.corners < 2 and super()._printed(c)

    def _left(self, k: Track, t: float) -> bool:
        """Not seen for a while, in a place that is still, looks half like the table and lies under no other card."""
        if not k.reported or t - k.last < self.UNSEEN or any(np.hypot(c.x - k.x, c.y - k.y) < CARD_H for c in self.cards):
            return False
        at = self._cells(k.x, k.y, FACE)
        if np.mean([t - self.since[c] > 1 for c in at] or [1]) <= .8:
            return False
        # Where nobody knows the bare table it has to do that no card is read in the whole zone any more.
        return self._bare_share(self.empty, k.x, k.y, FACE) >= .5 or (
            t - self.read > self.UNSEEN and np.mean([self.guessed[c] for c in at] or [0]) > .5)

    def forget(self) -> None:
        super().forget()
        self.older = self.anchor = self.since = self.guessed = None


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
        """What each chip was mostly read as, or UNKNOWN when the readings disagree, as they do in glare: no bet beats a made-up one."""
        out = []
        for k in self.chips:
            if k.n >= 3:
                best = max(k.votes, key=k.votes.get)
                out.append(best if k.votes[best] >= AGREED * sum(k.votes.values()) else UNKNOWN)
        return out
