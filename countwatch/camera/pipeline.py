"""Table video in, events out.

    for step in CameraRun(open_source("table.mp4"), layout, rules).steps(): ...

Per frame: find the table from its corner markers, cut out each zone from above,
find cards and chips, follow them, and turn what changed into events. The output
is the same stream the simulator and manual entry produce.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import cv2
import numpy as np

from ..count import RANKS, VALUES, rank_index
from ..rules import Rules
from ..strategy import hand_value
from .layout import CARD_H, CARD_W, Layout
from .markers import TableFinder, project
from .reader import PX_MM, TableReader
from .table import UNKNOWN, Table, colourless, cut
from .tracking import MARGIN, PEEKED, Track, TrayTracker, ZoneTracker

BET_WINDOW = 1.2            # seconds before the first card in which chips are voted on
GONE = .5                   # seconds without any card before a round is over
LATE = 1.0                  # seconds after the hole card, when no player can draw any more
FAR_APART = 62.0            # mm between two equal cards that have been split


@dataclass
class Step:
    t: float
    events: list[dict]
    status: dict


@dataclass
class Hand:
    tracks: list[Track] = field(default_factory=list)
    done: bool = False

    @property
    def values(self) -> list[int]:
        return [VALUES[rank_index(k.rank)] for k in self.tracks]


def shrink(frame, h, layout: Layout):
    """A very sharp picture is made smaller, as more detail than the reader uses would only alias."""
    a, b = project(h, [layout.dealer.centre, np.add(layout.dealer.centre, (1, 0))])
    scale = np.hypot(*(a - b))
    if scale > 1.6 * PX_MM:
        f = 1.15 * PX_MM / scale
        frame = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        h = np.diag([f, f, 1]) @ h
    return frame, h


class RoundLogic:
    """Turns confirmed cards and chip totals into bets, cards and decisions.

    Hit and double are read from the next card and the chips. Stand is assumed when
    play moves on. Insurance is read from chips added while the dealer shows an ace.
    Surrender is not seen.
    """

    def __init__(self, spots: Iterable[int]):
        self.spots = sorted(spots)
        self.round = 0
        self.idle: dict[int, int] = {}
        self.reset()

    def reset(self) -> None:
        self.dealing = False
        self.bets: dict[int, float] = {}
        self.hands: dict[int, list[Hand]] = {}
        self.dealer: list[Track] = []
        self.played_out = False
        self.offered: dict[int, float] = {}         # chips on each spot while insurance was open
        self.insured: set[int] = set()
        self.lost: set[int] = set()                # spots whose stake became unreadable while the hand was played

    def open(self, bets: dict[int, tuple[float, float]], unread: Iterable[int] = ()) -> list[dict]:
        """`unread` are spots with a bet that could not be read. Neither a low bet nor none is made up for them."""
        out = []
        bets = {s: b for s, b in bets.items() if s not in unread}
        self.dealing = True
        for s in self.spots:
            who = f"P{s}"
            if s in bets:
                if s not in self.idle:
                    out.append({"type": "player_joined", "player": who, "spot": s})
                self.idle[s] = 0
                self.bets[s] = bets[s][0]
                out.append({"type": "bet", "player": who, "spot": s, "amount": bets[s][0], "confidence": round(bets[s][1], 3)})
            elif s in unread:
                if s in self.idle:
                    self.idle[s] = 0
            elif s in self.idle:
                self.idle[s] += 1
                if self.idle[s] == 3:
                    del self.idle[s]
                    out.append({"type": "player_left", "player": who})
        out.append({"type": "deal_start", "round": self.round, **({"unread": [f"P{s}" for s in sorted(unread)]} if unread else {})})
        return out

    @staticmethod
    def _card(k: Track, to, hand=0) -> dict:
        p = k.probs
        keep = {r: round(float(v), 4) for r, v in zip(RANKS, p) if v > .002}
        return {"type": "card", "to": to, "hand": hand, "probs": keep}

    def _act(self, spot, hand, action) -> dict:
        return {"type": "action", "player": f"P{spot}", "spot": spot, "hand": hand, "action": action}

    def _stands(self, before: tuple[int, int]) -> list[dict]:
        out = []
        for s in self.spots:
            for h, hand in enumerate(self.hands.get(s, [])):
                if (s, h) >= before or hand.done or len(hand.tracks) < 2:
                    continue
                hand.done = True
                split_aces = len(self.hands[s]) > 1 and hand.values[0] == 11
                if hand_value(hand.values)[0] < 21 and not split_aces and s in self.bets:
                    out.append(self._act(s, h, "stand"))
        return out

    def insurance(self, stakes: dict[int, float], closing: bool = False) -> list[dict]:
        """Chips added to an untouched hand against an ace.

        Up to half the bet is insurance. As much as the bet itself, all a bettor of a
        single chip can do, could also be a double or a split. So that waits until the
        chips are taken back or play has moved on (`closing`) without either.
        """
        if len(self.dealer) != 1 or self.dealer[0].rank != "A":
            return []
        out = []
        for s, bet in self.bets.items():
            hands = self.hands.get(s, [])
            if s in self.insured or len(hands) != 1 or len(hands[0].tracks) != 2 or hands[0].done:
                continue
            before, now = self.offered.get(s, 0), stakes.get(s) or self.offered.get(s, 0)
            self.offered[s] = now
            if bet < now <= bet * (2 if closing else 1.6) or now == bet < before <= 2 * bet:
                self.insured.add(s)
                out.append({"type": "insurance", "player": f"P{s}", "spot": s})
        return out

    def impossible(self, k: Track, to) -> bool:
        """The rules leave no room for this card, and one of the same rank lies there: it was read again.

        A card of another rank is let through, because then an earlier one was probably misread.
        A dealer stops at 17 (or at soft 18), nobody draws to 21 or more, and no player
        draws once the dealer has turned the hole card.
        """
        there = self.dealer if to == "dealer" else [q for h in self.hands.get(to, []) for q in h.tracks]
        if not any(q.rank == k.rank for q in there):
            return False
        if to == "dealer":
            total, soft = hand_value([VALUES[rank_index(d.rank)] for d in self.dealer])
            return len(self.dealer) >= 2 and total >= 17 + bool(soft)
        hands = self.hands.get(to, [])
        if len(self.dealer) >= 2 and k.first > self.dealer[1].first + LATE:
            return True
        return len(hands) == 1 and len(hands[0].tracks) >= 2 and hand_value(hands[0].values)[0] >= 21

    def card(self, k: Track, to, stake: float | None) -> list[dict]:
        if to == "dealer":
            out = self.insurance({}, closing=True)
            self.dealer.append(k)
            if len(self.dealer) == 2:
                natural = hand_value([VALUES[rank_index(d.rank)] for d in self.dealer])[0] == 21
                if not natural:
                    out += self._stands((99, 0))
            return out + [self._card(k, "dealer")]
        hands = self.hands.setdefault(to, [Hand()])
        h = min(range(len(hands)), key=lambda i: min((np.hypot(k.x - q.x, k.y - q.y) for q in hands[i].tracks), default=0))
        hand, out = hands[h], []
        if len(hand.tracks) >= 2:
            out = self._stands((to, h))
            if to in self.bets:
                doubled = len(hand.tracks) == 2 and stake is not None and stake > self.bets[to] * (len(hands) + .6)
                out.append(self._act(to, h, "double" if doubled else "hit"))
                hand.done = hand.done or doubled
        hand.tracks.append(k)
        return out + [self._card(k, to, h)]

    def splits(self) -> list[dict]:
        out = []
        for s, hands in self.hands.items():
            for h, hand in enumerate(hands):
                if len(hand.tracks) == 2 and len(set(hand.values)) == 1 and len(hands) < 4:
                    a, b = hand.tracks
                    if np.hypot(a.x - b.x, a.y - b.y) > FAR_APART and s in self.bets:
                        out.append(self._act(s, h, "split"))
                        hand.tracks = [a]
                        hands.append(Hand([b]))
                        break
        return out

    def end(self) -> list[dict]:
        if not self.dealing:
            return []
        out = [] if len(self.dealer) >= 2 else self._stands((99, 0))
        self.round += 1
        lost = [f"P{s}" for s in sorted(self.lost & set(self.bets))]
        self.reset()
        return [*out, {"type": "round_end", **({"unread": lost} if lost else {})}]


class CameraRun:
    """Reads `frames`, pairs of (seconds, picture), such as capture.open_source gives."""

    def __init__(self, frames, layout: Layout, rules: Rules | None = None, reader: TableReader | None = None,
                 mid_shoe: bool = False, preview: bool = False, finder=None, table: Table | None = None):
        self.table, self.values = table, table.values if table else layout.chips
        self.frames, self.layout, self.rules = frames, layout, rules or Rules()
        self.reader = reader or TableReader()
        self.finder = finder or TableFinder(layout)
        self.zones: dict = {"dealer": ZoneTracker(layout.dealer, PEEKED), **{s: ZoneTracker(z) for s, z in layout.spots.items()}}
        self.trays = {s: TrayTracker(z) for s, z in layout.bets.items()}
        self.amounts: dict[int, float] = {s: 0.0 for s in self.trays}
        self.votes: deque[tuple[float, dict[int, float]]] = deque()
        self.logic = RoundLogic(layout.spots)
        self.mid_shoe, self.preview = mid_shoe, preview
        self.cards_since_shuffle = 0
        self.last_card = 0.0
        self.seen = 0
        self.pressed: set[str] = set()
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.warnings: list[str] = []
        self.frame_width = 0
        self.frames_read, self.grey = 0, False

    # operator buttons and preview, for a live page
    def press(self, what: str) -> None:
        if what not in ("shuffle", "end_round"):
            raise ValueError(f"unknown button {what!r}")
        self.pressed.add(what)

    def snapshot_jpeg(self) -> bytes | None:
        with self.lock:
            return self.jpeg

    # ------------------------------------------------------------------
    def steps(self) -> Iterator[Step]:
        yield Step(0.0, [{"type": "table_open", "table": self.layout.name, "rules": self.rules.to_dict()},
                         {"type": "mid_shoe_start"} if self.mid_shoe else {"type": "shuffle"}], {})
        spent: deque[float] = deque(maxlen=60)
        for t, frame in self.frames:
            start = time.perf_counter()
            events = [{**e, "t": round(t, 3)} for e in self.frame(t, frame)]
            spent.append(time.perf_counter() - start)
            yield Step(t, events, {"ms": 1000 * sum(spent) / len(spent), "view": self.finder.quality,
                                   "phase": "dealing" if self.logic.dealing else "betting", "warnings": self.warnings})
        rest = self.logic.end()
        if rest:
            yield Step(t, [{**e, "t": round(t, 3)} for e in rest], {})

    def _look(self, zone: ZoneTracker, frame, h, want_chips: bool):
        """Read one zone, or reuse the last reading when nothing there has changed."""
        picture = zone.picture(frame, h)
        if zone.unchanged(picture) and zone.settled:
            return None
        ox, oy = zone.zone.x - MARGIN, zone.zone.y - MARGIN
        if want_chips:
            chips = self.reader.read_chips(picture)
            for c in chips:
                if self.table:
                    c.colour = self.table.name(cut(picture, c.x * PX_MM, c.y * PX_MM, "top"), c.probs, "top")
                c.x, c.y = c.x + ox, c.y + oy
            return [c for c in chips if zone.zone.contains(c.x, c.y, 8)]
        cards = self.reader.read_cards(picture)
        for c in cards:
            c.x, c.y = c.x + ox, c.y + oy
            c.points = tuple((x + ox, y + oy) for x, y in c.points)
        return [c for c in cards if zone.zone.contains(c.x, c.y, 6)]

    def frame(self, t: float, frame) -> list[dict]:
        self.frame_width = frame.shape[1]
        h = self.finder.update(frame)
        self.warnings = []
        if h is None:
            self.warnings = ["the table markers have not been found"]
            return []
        if self.finder.quality < .3:
            self.warnings.append("the table markers are hidden")
        if self.table:
            if self.frames_read % 100 == 0:
                self.grey = colourless(frame)
            self.frames_read += 1
            if self.grey:
                self.warnings.append("the picture is black and white, so chips can't be matched to the table file and bets are wrong")
        frame, h = shrink(frame, h, self.layout)

        out = []
        if self.finder.shuffle_visible or self.seen < 12:
            # While the shuffle marker lies there the zones are not a clear table. It takes
            # up to a second to notice it, so nothing is read in the first second either.
            self.seen += 1
            if self.finder.shuffle_visible:
                out = self._clear(*self.zones.values(), *self.trays.values()) + self._shuffled()
                for z in (*self.zones.values(), *self.trays.values()):
                    z.forget()
                self.amounts = dict.fromkeys(self.amounts, 0.0)
            if self.preview:
                self._draw(frame, h)
            return out
        for s, tray in self.trays.items():
            chips = self._look(tray, frame, h, True)
            if chips is not None:
                tray.see(chips, t)
                self.amounts[s] = sum(self.values.get(c, 0) for c in tray.colours())
        strange = [s for s, tray in self.trays.items() if UNKNOWN in tray.colours()]
        self.warnings += [f"a chip at P{s} looks like none in the table file, so bets with it are not scored" for s in strange]
        self.votes.append((t, {s: None if s in strange else a for s, a in self.amounts.items()}))
        while self.votes and self.votes[0][0] < t - 4:
            self.votes.popleft()

        new: list[tuple[Track, object]] = []
        for to, zone in self.zones.items():
            cards = self._look(zone, frame, h, False)
            if cards is None:
                for k in zone.tracks:           # nothing moved, so what was visible still is
                    if any(np.hypot(k.x - c.x, k.y - c.y) < 9 for c in zone.cards):
                        k.last = t
                continue
            new += [(k, to) for k in zone.update(cards, t)]
        new.sort(key=lambda n: n[0].first)
        out += self.logic.splits()
        for k, to in new:
            if self.logic.impossible(k, to):
                continue
            if not self.logic.dealing:
                out += self.logic.open(*self._bets(k.first))
            out += self.logic.card(k, to, self._stake(to, t))
            self.cards_since_shuffle += 1
        if self.logic.dealing:
            out += self.logic.insurance(self._steady(t))
            if len(self.logic.dealer) < 2:          # after that the dealer pays, perhaps in other chips
                self.logic.lost |= {s for s in strange if self._stake(s, t) is None}
        if any(k.reported for z in self.zones.values() for k in z.tracks):
            self.last_card = t
        elif self.logic.dealing and t - self.last_card > GONE:
            out += self.logic.end()
            for z in self.zones.values():       # a card of the next round is never one of this round's put back
                z.lifted = []

        if self.pressed & {"end_round", "shuffle"}:
            out += self._clear(*self.zones.values())
        if "shuffle" in self.pressed:
            out += self._shuffled()
        self.pressed.clear()
        if self.preview:
            self._draw(frame, h)
        return out

    def _clear(self, *zones) -> list[dict]:
        for z in zones:
            z.clear()
        return self.logic.end()

    def _shuffled(self) -> list[dict]:
        if not self.cards_since_shuffle:
            return []
        self.cards_since_shuffle = 0
        return [{"type": "shuffle"}]

    def _bets(self, before: float) -> tuple[dict[int, tuple[float, float]], list[int]]:
        """The bet on each spot with how steadily it was read, and the spots where it can't be read."""
        votes = [v for t, v in self.votes if before - BET_WINDOW <= t < before] or [v for t, v in self.votes if t < before][-3:]
        out, unread = {}, []
        for s in self.trays:
            if votes:
                amount, n = Counter(v[s] for v in votes).most_common(1)[0]
                if amount is None:
                    unread.append(s)
                elif amount:
                    out[s] = amount, n / len(votes)
        return out, unread

    def _stake(self, to, t: float) -> float | None:
        """What lies on the spot now, or None when it can't be read."""
        if to == "dealer":
            return None
        recent = [v[to] for at, v in self.votes if at > t - 1.5]
        return Counter(recent).most_common(1)[0][0] if recent else None

    def _steady(self, t: float) -> dict[int, float]:
        """Chip totals that have not changed for a second."""
        recent = [v for at, v in self.votes if at > t - 1]
        return {s: recent[-1][s] for s in self.trays if len(recent) > 3 and recent[-1][s] is not None and len({v[s] for v in recent}) == 1}

    def _draw(self, frame, h) -> None:
        f = min(1.0, 1280 / frame.shape[1])
        im = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        h = np.diag([f, f, 1]) @ h
        for zone in self.zones.values():
            for k in zone.tracks:
                if k.reported:
                    a = np.deg2rad(k.up)
                    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (CARD_W / 2, CARD_H / 2)
                    c = c @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (k.x, k.y)
                    cv2.polylines(im, [project(h, c).astype(np.int32)], True, (0, 220, 255), 2, cv2.LINE_AA)
                    x, y = project(h, [(k.x, k.y)])[0].astype(int)
                    cv2.putText(im, k.rank, (int(x) - 8, int(y) + 8), 0, .9, (255, 60, 200), 3, cv2.LINE_AA)
        for s, tray in self.trays.items():
            for c in tray.chips:
                x, y = project(h, [(c.x, c.y)])[0].astype(int)
                cv2.circle(im, (int(x), int(y)), 6, (0, 220, 255), 2, cv2.LINE_AA)
            z = self.layout.bets[s]
            x, y = project(h, [(z.x, z.y + z.h)])[0].astype(int)
            cv2.putText(im, f"P{s}: {self.amounts[s]:g}" + " + ?" * (UNKNOWN in tray.colours()), (int(x), int(y)), 0, .7, (0, 220, 255), 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            self.jpeg = buf.tobytes()
