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
from .bets import BetReader, Spot, Trust, View, faces_from_table
from .capture import on_the_side
from .layout import CARD_H, CARD_W, Layout
from .light import SETTLED as LIGHT_SETTLED, Lamp, PhotoLight, balance
from .markers import FixedView, TableFinder, project
from .reader import PX_MM, TableReader
from .table import UNKNOWN, Table, colourless, cut
from .tracking import LIFTED, MARGIN, PEEKED, SAME_PLACE, WATCH, Brightness, FixedZone, Track, TrayTracker, ZoneTracker, together

BET_WINDOW = 1.2            # seconds before the first card in which chips are voted on
LAST_CHIP = .25             # and those in which a larger bet counts even if it wasn't there before: a chip put down late
RIM = 6                     # mm a card may lie outside its zone
BEYOND = 30                 # mm the same where no other zone is, for the next card of a hand
OFF_ROW = 40.0              # mm a card may lie from the dealer's row and still be the dealer's without a doubt
GONE = .5                   # seconds without any card before a round is over
LATE = 1.0                  # seconds after the hole card, when no player can draw any more
FAR_APART = 62.0            # mm between two equal cards that have been split
SETTLED = 2.2               # seconds after the first card until stacked bets are read, as some go down late
ACROSS = 30.0               # mm a hand may run past its zone, into the next one
FAN = 62.0                  # mm between one card of a hand and the next, at most
WORST = 5.0                 # a chip that matches no photo says no more than this about it
DOUBTED = .5                # confidence of a play that could have been another
OFFERED = 1.0               # seconds that chips must lie on the insurance line
BEHIND = 5.0                # seconds the play may lag behind a live camera to wait for a pile. After that the bet is unread


@dataclass
class Step:
    t: float
    events: list[dict]
    status: dict


@dataclass
class Sight:
    """What one picture shows, before any of it is believed."""
    t: float
    warnings: list[str]
    view: float                                     # how well the table's place is known
    looks: dict | None = None                       # zone -> cards, None where nothing changed. No dict at all: nothing was read
    chips: dict = field(default_factory=dict)       # the same for the chips on each spot
    stills: dict = field(default_factory=dict)      # zone -> (small picture, pictures in a row without a change)
    piles: BetReader | None = None
    shuffle: bool = False                           # the shuffle marker lies there
    pressed: set = field(default_factory=set)       # buttons
    shown: tuple | None = None                      # the picture and where the table is in it, to be drawn
    ms: float = 0.0


@dataclass
class Hand:
    tracks: list[Track] = field(default_factory=list)
    done: bool = False
    doubled: bool = False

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
    play moves on, unless the hand was cleared at once. A play that could have been
    another says so in its confidence. Insurance is read from chips added while the dealer shows an ace.
    A two-card hand that is cleared at once was surrendered when half the bet comes back. When that isn't
    seen, it may also have drawn a card that nobody saw. Seats whose bet can't be read have their plays told too.
    """

    def __init__(self, spots: Iterable[int], surrender: bool = True):
        """`surrender`: whether this table allows it."""
        self.spots, self.surrender = sorted(spots), surrender
        self.step = np.zeros(2)                     # how far, in mm, this dealer lays the next card of a hand from the last
        self.round = 0
        self.idle: dict[int, int] = {}
        self.crosswise = False                      # a card was laid crosswise at this table, so doubles show in the cards
        self.reset()

    @property
    def dealt(self) -> int:
        return len(self.dealer) + sum(len(h.tracks) for hands in self.hands.values() for h in hands)

    def reset(self) -> None:
        self.dealing = False
        self.bets: dict[int, float] = {}
        self.hands: dict[int, list[Hand]] = {}
        self.dealer: list[Track] = []
        self.played_out = False
        self.offered: dict[int, float] = {}         # chips on each spot while insurance was open
        self.insured: set[int] = set()
        self.staked: dict[int, float] = {}          # chips on each spot when its second card came
        self.gone: set[int] = set()                 # spots whose cards were cleared before the dealer played
        self.halved: set[int] = set()               # spots of those where half the bet was left
        self.lost: set[int] = set()                # spots whose stake became unreadable while the hand was played

    def open(self, bets: dict[int, tuple[float, float]], unread: Iterable[int] = (), guesses: dict[int, tuple[float, float]] | None = None) -> list[dict]:
        """`unread` are spots with a bet that could not be read. Neither a low bet nor none is made up for them.
        `guesses` are bets that were seen but not read for sure. They are passed on as such, and nothing during the hand is judged by them."""
        out = []
        guesses = guesses or {}
        bets = {s: b for s, b in {**guesses, **bets}.items() if s not in unread}
        self.dealing = True
        for s in self.spots:
            who = f"P{s}"
            if s in bets:
                if s not in self.idle:
                    out.append({"type": "player_joined", "player": who, "spot": s})
                self.idle[s] = 0
                if s not in guesses:
                    self.bets[s] = bets[s][0]
                out.append({"type": "bet", "player": who, "spot": s, "amount": bets[s][0], "confidence": round(bets[s][1], 3), **({"unsure": True} if s in guesses else {})})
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

    def _act(self, spot, hand, action, sure: float = 1.0) -> dict:
        return {"type": "action", "player": f"P{spot}", "spot": spot, "hand": hand, "action": action, **({"confidence": sure} if sure < 1 else {})}

    def _stands(self, before: tuple[int, int]) -> list[dict]:
        out = []
        for s in self.spots:
            for h, hand in enumerate(self.hands.get(s, [])):
                if (s, h) >= before or hand.done or len(hand.tracks) < 2:
                    continue
                if s in self.gone and len(hand.tracks) == 2 and before[0] in self.spots:
                    continue                    # the dealer may still be giving back half the bet
                hand.done = True
                split_aces = len(self.hands[s]) > 1 and hand.values[0] == 11
                if hand_value(hand.values)[0] < 21 and not split_aces:
                    out.append(self._cleared(s, h) if s in self.gone else self._act(s, h, "stand"))
        return out

    def _cleared(self, s: int, h: int) -> dict:
        """The last play of a hand under 21 that was cleared before the dealer plays: a card that nobody saw made it go over, or it was surrendered."""
        cards = self.hands[s][h].values
        may_surrender = self.surrender and len(self.hands[s]) == 1 and len(cards) == 2
        if may_surrender and s in self.halved:
            return self._act(s, h, "surrender")
        total, soft = hand_value(cards)
        over = total > 11 and not soft or len(cards) > 2        # one more card can do that
        return self._act(s, h, "hit", DOUBTED if may_surrender or not over or len(self.hands[s]) > 1 else 1.0)

    def half_back(self, stakes: dict[int, float | None]) -> None:
        """What lies on the spots of cleared hands. A lost bet is taken whole, but of a surrendered one half is left."""
        self.halved |= {s for s in self.gone & self.bets.keys() if stakes.get(s) and .4 < stakes[s] / self.bets[s] < .6}

    def insurance(self, stakes: dict[int, float], closing: bool = False, line: Iterable[int] = ()) -> list[dict]:
        """Chips added to an untouched hand against an ace.

        Up to half the bet is insurance. As much as the bet itself, all a bettor of a
        single chip can do, could also be a double or a split. So that waits until the
        chips are taken back or play has moved on (`closing`) without either.
        `line` are spots with chips on a printed insurance line, which leaves no doubt.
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
            if s in line or bet < now <= bet * (2 if closing else 1.6) or now == bet < before <= 2 * bet:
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
        same = [q for q in there if q.rank == k.rank]
        if not same or all(together(k, q) > 1 for q in same):       # each of those was seen while this one lay there too
            return False
        if to == "dealer":
            total, soft = hand_value([VALUES[rank_index(d.rank)] for d in self.dealer])
            return len(self.dealer) >= 2 and total >= 17 + bool(soft)
        hands = self.hands.get(to, [])
        if any(a.rank == b.rank and np.hypot(a.x - b.x, a.y - b.y) > FAR_APART for a in there for b in there):
            return False                # split, and each half draws its own cards
        if len(self.dealer) >= 2 and k.first > self.dealer[1].first + LATE:
            return True
        return len(hands) == 1 and len(hands[0].tracks) >= 2 and hand_value(hands[0].values)[0] >= 21

    def next_step(self, hand: Hand) -> np.ndarray:
        """From the last card of the hand to the next one, going by the two before it if they lie as usual."""
        if len(hand.tracks) > 1:
            a, b = hand.tracks[-2:]
            if 10 < np.hypot(b.x - a.x, b.y - a.y) < FAN:
                return np.array([b.x - a.x, b.y - a.y])
        return self.step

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

        def far(q: Track, step=self.step) -> float:
            """How badly `k` fits as the card after `q`: its distance from the usual place, and from `q` itself, as the halves of a split may fan out another way."""
            dx, dy = k.x - q.x, k.y - q.y
            return float(np.hypot(dx - step[0], dy - step[1]) + np.hypot(dx, dy))

        def off(hand: Hand) -> float:
            """The same for a whole hand. A pair that was pulled apart has two such places."""
            if self._parted(hand, k):
                return min(map(far, hand.tracks))
            return far(hand.tracks[-1], self.next_step(hand)) if hand.tracks else 0

        h = min(range(len(hands)), key=lambda i: (hands[i].doubled, off(hands[i])))
        hand, out = hands[h], []
        if len(hand.tracks) >= 2:
            out = self._stands((to, h))
            if len(hands) < 4 and self._half(hand, k, far):
                # A third card of that rank fell where the second one had lain, so what looks new is the second one, pulled away.
                hands.append(Hand([k]))
                return [*out, self._act(to, h, "split"), self._card(k, to, h)]
            if len(hands) < 4 and self._parted(hand, k):
                # The half that is dealt to first keeps the number of the hand.
                played, other = sorted(hand.tracks, key=far)
                out.append(self._act(to, h, "split"))
                hand.tracks = [played]
                hands.append(Hand([other]))
            else:
                out.append(self._drawn(k, to, h, stake))
        elif len(hands) == 1 and hand.tracks:
            self.staked[to] = max(self.bets.get(to, 0), stake or 0)
        hand.tracks.append(k)
        return out + [self._card(k, to, h)]

    @staticmethod
    def _half(hand: Hand, k: Track, far) -> bool:
        if len(hand.tracks) != 2 or any(q.rank != k.rank or k.across(q) for q in hand.tracks):
            return False
        return (all(np.hypot(q.x - k.x, q.y - k.y) > FAR_APART and abs(q.x - k.x) > 1.5 * abs(q.y - k.y) for q in hand.tracks[:1])
                and far(hand.tracks[1]) > 1.5 * FAN)

    @staticmethod
    def _parted(hand: Hand, k: Track) -> bool:
        """Was this pair split before `k` was dealt to it?

        Asked only now, because every split hand gets a card. A hand that is slid aside
        looks split for a moment, when one card has moved and the other has not yet.
        """
        if len(hand.tracks) != 2 or len(set(hand.values)) != 1:
            return False
        a, b = hand.tracks
        # Two tens can be laid as far apart as a split, but those stay where they were dealt.
        apart = np.hypot(a.x - b.x, a.y - b.y) > FAR_APART and (b.pulled_from(a) or abs(a.x - b.x) > 3 * abs(a.y - b.y))
        return bool(apart and not k.across(a) and not k.across(b))

    def _drawn(self, k: Track, to, h: int, stake: float | None) -> dict:
        """The play that brought this card. Only a third card can be a double, and then chips are added or the card lies crosswise."""
        hands, hand = self.hands[to], self.hands[to][h]
        if len(hand.tracks) > 2:
            return self._act(to, h, "hit")
        # Compared with the chips there before play, as a bet that was misread is not a double.
        bet = self.staked.get(to) or self.bets.get(to)
        paid = bool(bet and stake) and stake > bet * (len(hands) + sum(h.doubled for h in hands) + .6)
        across = k.across(hand.tracks[0])
        self.crosswise |= across
        if across:
            sure = 1.0
        elif paid:
            sure = DOUBTED if self.crosswise else 1.0       # this dealer lays the card of a double crosswise
        else:
            sure = 1.0 if self.crosswise or bet and stake else DOUBTED
        hand.doubled = across or paid
        hand.done = hand.done or hand.doubled
        return self._act(to, h, "double" if across or paid else "hit", sure)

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
                 mid_shoe: bool = False, preview: bool = False, finder=None, table: Table | None = None, stacked: float | None = None,
                 live: bool = False):
        """`stacked`: read piles of chips, each this many mm thick, from a camera that looks at the table at a slant.
        `live`: the pictures don't wait. Then nothing holds up looking at them: a play that has to wait for a pile is followed
        up to BEHIND seconds later. Otherwise every pile is waited for, so the answer never depends on the computer's speed.
        """
        if stacked and not (isinstance(finder, FixedView) and table and table.has("top") and layout.bets):
            raise ValueError("stacked bets need a fixed camera (--corners), photos of the chips from above (--table) and a layout with betting places")
        self.stacked, self.piles, self.trust = stacked, None, Trust()
        self.apart = bool(live and stacked)         # looking and following are done in two threads
        self.asked: BetReader | None = None         # the pile reader of the picture that is being followed
        self.looked = self.followed = self.at = float("-inf")      # the times of the last picture looked at and followed, and of the one being followed
        self.until: float | None = None             # how long that one may wait for a pile, on time.monotonic's clock
        self.waiting: list[tuple[Track, object]] = []
        self.lamp = Lamp()
        self.brightness = Brightness(layout.width, layout.height)
        self.photo_light = PhotoLight()
        self.table, self.values = table, table.values if table else layout.chips
        self.frames, self.layout, self.rules = frames, layout, rules or Rules()
        self.reader = reader or TableReader()
        self.finder = finder or TableFinder(layout)
        zone = ZoneTracker if layout.markers else FixedZone
        self.zones: dict = {"dealer": zone(layout.dealer, PEEKED), **{s: zone(z) for s, z in layout.spots.items()}}
        self.eyes = {to: ZoneTracker(z.zone) for to, z in self.zones.items()} if self.apart else {}       # these only see what changed
        self.trays = {} if stacked else {s: TrayTracker(z) for s, z in layout.bets.items()}
        self.amounts: dict[int, float] = {s: 0.0 for s in self.trays}
        self.votes: deque[tuple[float, dict[int, float]]] = deque()
        self.logic = RoundLogic(layout.spots, self.rules.late_surrender)
        self.picked_up: list[Track] = []            # cards of hands that are off the table as a whole
        self.rows: deque = deque(maxlen=9)          # how these cards are laid here: the dealer's first, each seat's first, and the step to the second
        self.starts = {s: deque(maxlen=9) for s in layout.spots}
        self.fans: deque = deque(maxlen=30)
        self.mid_shoe, self.preview = mid_shoe, preview
        self.cards_since_shuffle = 0
        self.last_card = 0.0
        self.seen = 0
        self.pressed: set[str] = set()
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.warnings: list[str] = []
        self.frame_width = 0
        self.frames_read, self.frames_seen, self.grey = 0, 0, False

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
        for sight in on_the_side(self._sights()) if self.apart else self._sights():
            start = time.perf_counter()
            t = sight.t
            events = [{**e, "t": round(t, 3)} for e in self._follow(sight)]
            spent.append(sight.ms + (0 if self.apart else time.perf_counter() - start))
            yield Step(t, events, {"ms": 1000 * sum(spent) / len(spent), "view": sight.view,
                                   "phase": "dealing" if self.logic.dealing else "betting", "warnings": self.warnings})
        rest = self.logic.end()
        if rest:
            yield Step(t, [{**e, "t": round(t, 3)} for e in rest], {})

    def _sights(self) -> Iterator[Sight]:
        for t, frame in self.frames:
            start = time.perf_counter()
            sight = self._see(t, frame)
            sight.ms = time.perf_counter() - start
            yield sight

    def _look(self, zone: ZoneTracker, frame, h, want_chips: bool):
        """Read one zone, or reuse the last reading when nothing there has changed."""
        picture = zone.picture(frame, h)
        if self.apart:
            # Whether anything is left to learn is only known once every earlier picture has been followed.
            if self.eyes[next(to for to, z in self.zones.items() if z is zone)].unchanged(picture) and self.followed == self.looked and zone.settled:
                return None
        elif zone.unchanged(picture) and zone.settled:
            return None
        ox, oy = zone.zone.x - MARGIN, zone.zone.y - MARGIN
        if want_chips:
            chips = self._chips(picture, zone.zone)
            for c in chips:
                c.x, c.y = c.x + ox, c.y + oy
            return [c for c in chips if zone.zone.contains(c.x, c.y, 8)]
        cards = self.reader.read_cards(picture, place=zone.zone)
        for c in cards:
            if c.corners > 1:
                self.lamp.see_card(picture, c.x, c.y, c.up, PX_MM)
            c.x, c.y = c.x + ox, c.y + oy
            c.points = tuple((x + ox, y + oy) for x, y in c.points)
        # `_play` picks them out later when it may still be busy with an earlier picture, as that takes the cards known by then.
        return cards if self.apart else [c for c in cards if self._belongs(c, zone)]

    def _belongs(self, card, zone: ZoneTracker) -> bool:
        return zone.zone.contains(card.x, card.y, RIM) or self._runs_out(card, zone)

    def _runs_out(self, card, zone: ZoneTracker) -> bool:
        """The next card of a long hand, on a part of the table that is in no zone. The picture shows a little more than the zone."""
        return (zone.zone.contains(card.x, card.y, BEYOND) and not any(z.zone.contains(card.x, card.y, RIM) for z in self.zones.values())
                and any(k.reported and np.hypot(k.x - card.x, k.y - card.y) < FAN + SAME_PLACE for k in zone.tracks))

    def _chips(self, picture, place) -> list:
        """The chips in a picture, read in plain light, or with a table file in the light of its photos."""
        gains = self.lamp.gains
        if gains is None or not self.table:
            chips = self.reader.read_chips(picture if gains is None else balance(picture, gains), place=place)
            for c in chips if self.table else ():
                c.colour = self.table.name(cut(picture, c.x * PX_MM, c.y * PX_MM, "top"), c.probs, "top")
            return chips
        ways = self.photo_light.ways(gains)
        for _ in range(2):          # once more if these chips showed that the photos were taken in another light
            way = self.photo_light.best
            chips = self.reader.read_chips(balance(picture, ways[way]), place=place)
            for c in chips:
                patch = cut(picture, c.x * PX_MM, c.y * PX_MM, "top")
                if self.photo_light.chips < LIGHT_SETTLED:
                    ranks = [self.table.rank(balance(patch, g), c.probs, "top") for g in ways]
                    self.photo_light.learn([min(r[0][0], WORST) if r else 0 for r in ranks])
                    near = ranks[way]
                else:
                    near = self.table.rank(balance(patch, ways[way]), c.probs, "top")
                c.colour = self.table.pick(near, "top")
            if self.photo_light.best == way:
                break
        return chips

    def _owner(self, card, seen_in):
        """The hand a card belongs to where zones overlap, as when a long hand climbs towards the dealer's: that of the nearest card."""
        for to, z in self.zones.items():        # one that lies on the line stays where it was counted
            if any(k.reported and np.hypot(k.x - card.x, k.y - card.y) < SAME_PLACE and k.rank == card.rank for k in z.tracks):
                return to
        both = [to for to, z in self.zones.items() if to == seen_in or z.zone.contains(card.x, card.y, RIM)]
        if len(both) == 1:
            return seen_in

        def near(to):
            z = self.zones[to].zone
            inside = min(card.x - z.x, z.x + z.w - card.x, card.y - z.y, z.y + z.h - card.y)
            return min((np.hypot(k.x - card.x, k.y - card.y) for k in self.zones[to].tracks if k.reported), default=1e6 - inside)
        return min(both, key=near)

    def _share(self, looks: dict) -> None:
        """Gives each reading to the zone that owns it. Where two zones overlap, the one that shows more of the card is used."""
        given = []
        for to, cards in looks.items():
            if cards is not None:
                owned = [(c, self._owner(c, to)) for c in cards]
                looks[to] = [c for c, who in owned if who == to]
                given += [(c, who) for c, who in owned if who != to]
        for c, who in given:
            there = looks[who] if looks[who] is not None else self.zones[who].cards
            twin = next((q for q in there if q.rank == c.rank and np.hypot(q.x - c.x, q.y - c.y) < SAME_PLACE), None)
            if twin is None and c.corners == 1 and any(np.hypot(p[0] - c.points[0][0], p[1] - c.points[0][1]) < SAME_PLACE for q in there for p in q.points):
                continue                # two letters never lie that close, so this one was read as another rank from the edge of the next picture
            if twin is None or twin.corners < c.corners:
                looks[who] = [q for q in there if q is not twin] + [c]

    def _misfit(self, k: Track, who) -> float:
        """How far a card lies, in mm, from where the next one of this seat or of the dealer is expected."""
        if who == "dealer":
            # In a row, each card up to a card's height from the next.
            return min((abs(q.y - k.y) + max(abs(q.x - k.x) - CARD_H, 0.0) for q in self.logic.dealer), default=np.inf)
        out = []
        for hand in self.logic.hands.get(who, []):
            if not hand.tracks:
                continue
            a = hand.tracks[-1]
            step = self.logic.next_step(hand)
            out += [float(np.hypot(a.x + step[0] - k.x, a.y + step[1] - k.y)), *(float(np.hypot(q.x - k.x, q.y - k.y)) for q in hand.tracks)]
        if not out and len(self.starts[who]) > 1:
            out = [float(np.hypot(*(np.median(self.starts[who], 0) - (k.x, k.y))))]
        return min(out, default=np.inf)

    def _hand_of(self, k: Track, seen_in):
        """Whose card this is. Hands lean into the next zone, so where each hand would get its next card decides."""
        own, playing = self._misfit(k, seen_in), self._playing()
        if playing and seen_in != "dealer" and seen_in < playing and len(self.logic.dealer) < 2 and self._misfit(k, playing) < 1.6 * FAN:
            return playing              # seats play in turn, so this one is done, and a split of the next took its place
        others = [(self._misfit(k, to), to) for to, z in self.zones.items()
                  if to != seen_in and z.zone.contains(k.x, k.y, 1.6 * FAN if to == playing else ACROSS)]
        gap, other = min(others, key=lambda o: o[0], default=(np.inf, seen_in))
        reach = FAN if self.logic.dealer or self.logic.hands.get(other) else 2 * FAN        # where a first card is laid varies more
        sure = 1.5
        if other == playing:            # a split takes room, and nobody else gets a card now
            pair = any(q.rank == k.rank for h in self.logic.hands[other] for q in h.tracks)
            reach, sure = 1.6 * FAN, .8 if pair and own > FAN else 1.2
        return other if gap < min(reach, own / sure if np.isfinite(own) else FAN / 2) else seen_in

    def _passing(self, k: Track, to) -> bool:
        """Held for a moment above the dealer's place on its way to a seat, far from where dealers lay their first card."""
        return (to == "dealer" and not self.logic.dealer and len(self.rows) > 1 and abs(np.median(self.rows) - k.y) > OFF_ROW)

    def _collected(self, k: Track, to) -> bool:
        """A card that was counted at another place and is on its way out, now that the players are done."""
        own = self.logic.dealer
        if to == "dealer" or len(own) < 2 or k.first < own[1].first + LATE:
            return False
        done = hand_value([VALUES[rank_index(q.rank)] for q in own])[0] >= 17 and k.first > own[-1].first + LATE
        lying = {id(c) for z in self.zones.values() for c in z.tracks}
        return any(q.rank == k.rank and (done or (k.first - LIFTED < q.last < k.first and id(q) not in lying))
                   for hands in self.logic.hands.values() for h in hands for q in h.tracks)

    def _playing(self):
        """The seat that got the last card, once the first two are dealt to everybody."""
        hands = self.logic.hands
        if not hands or min(sum(len(h.tracks) for h in hs) for hs in hands.values()) < 2:
            return None
        return max(hands, key=lambda s: max(q.first for h in hands[s] for q in h.tracks))

    def _remember(self, k: Track, to) -> None:
        """Learns where the first card of each seat is laid and how far the second lies from it."""
        if to == "dealer":
            self.rows.append(k.y)
        hands = self.logic.hands.get(to, []) if to != "dealer" else []
        if len(hands) == 1 and len(hands[0].tracks) == 1:
            self.starts[to].append((k.x, k.y))
        elif len(hands) == 1 and len(hands[0].tracks) == 2:
            a = hands[0].tracks[0]
            self.fans.append((k.x - a.x, k.y - a.y))
            self.logic.step = np.median(self.fans, 0)

    def _laid_back(self, k: Track, to) -> bool:
        """A whole hand was picked up, looked at and laid down again. Nobody gets new cards once the hand is gone, until the next round."""
        if to != "dealer":
            hands = self.logic.hands.get(to, [])
        elif len(self.logic.dealer) and self._misfit(k, to) > OFF_ROW:      # on its way to the discards
            hands = [h for hs in self.logic.hands.values() for h in hs]
        else:
            hands = []
        for hand in hands:
            for i, q in enumerate(hand.tracks):
                if q in self.picked_up and q.rank == k.rank and (to != "dealer" or k.first - q.last < LIFTED):
                    self.picked_up.remove(q)
                    hand.tracks[i], k.origin = k, q.origin
                    return True
        return False

    def _watch_hands(self) -> list[dict]:
        """Remembers the cards of every seat that has none left on the table.

        While others still play a hand is only cleared when it went over 21. If it had not, by
        what was counted, then the card that did it lay there for a moment only.
        """
        out, lying = [], {id(k) for z in self.zones.values() for k in z.tracks}
        self.picked_up = [q for q in self.picked_up if id(q) not in lying]
        for s, hands in self.logic.hands.items():
            tracks = [q for h in hands for q in h.tracks]
            fresh = [q for q in tracks if q not in self.picked_up]
            for h in hands:             # one half of a split went over 21, and those cards don't come back
                if hand_value(h.values)[0] > 21 and not any(id(q) in lying for q in h.tracks):
                    self.zones[s].lifted = [q for q in self.zones[s].lifted if q not in h.tracks]
            if any(id(q) in lying for q in tracks):
                self.logic.gone.discard(s)      # only picked up for a moment
                continue
            if not fresh:
                continue
            if len(hands) == 1 and len(self.logic.dealer) < 2 and hand_value(hands[0].values)[0] <= 21:
                self.logic.gone.add(s)
                out += self._glimpse(s, hands[0].values, fresh, lambda total, soft: total > 21)
            self.picked_up += [q for h in hands for q in h.tracks if q not in self.picked_up]
        return out

    def _glimpse(self, to, values, tracks, fits) -> list[dict]:
        """Counts a card that was seen too briefly to be counted by itself, where the rules say that there was one."""
        first, last = max(q.first for q in tracks), max(q.last for q in tracks)

        def likely(k) -> bool:
            if k.reported or k.instead or k.n < 2 or k.first <= first or abs(k.last - last) > 1.5 or k.score < .6 * k.n or k.probs.max() < .8:
                return False
            if any(q.rank == k.rank and not together(k, q) for q in tracks):
                return False                    # that card itself, on its way
            return self._misfit(k, to) < (FAN / 2 if k.ends > 1 else FAN) and fits(*hand_value([*values, VALUES[rank_index(k.rank)]]))

        k = max((k for z in self.zones.values() for k in (*z.glimpsed, *z.tracks) if likely(k)), key=lambda k: k.score, default=None)
        if k is None:
            return []
        k.reported = True
        self.cards_since_shuffle += 1
        return self.logic.card(k, to, self._stake(to, k.last))

    def _counted_next_door(self, k: Track, seen_in) -> bool:
        """A card on the line between two zones, reported by both."""
        for to, zone in self.zones.items():
            if to != seen_in and any(q.reported and q.first < k.last and q.rank == k.rank and np.hypot(q.x - k.x, q.y - k.y) < SAME_PLACE for q in zone.tracks):
                self.zones[seen_in].tracks = [q for q in self.zones[seen_in].tracks if q is not k]
                return True
        return False

    def _slid_over(self, k: Track, seen_in) -> bool:
        """A card that has just left the zone next to this one and is not new. Its hand keeps it, in its new place."""
        own = self._misfit(k, seen_in)
        hands = {"dealer": [self.logic.dealer], **{s: [h.tracks for h in hs] for s, hs in self.logic.hands.items()}}
        for to, zone in self.zones.items():
            if to == seen_in:
                continue
            ranks = [q.rank for tracks in hands.get(to, []) for q in tracks]
            splitting = to == self._playing() and ranks.count(k.rank) > 1 and any(q.reported and q.last > k.first for q in zone.tracks)
            reach = 4 * FAN if splitting else min(3 * FAN, 2 * own)
            for tracks in hands.get(to, []):
                for i, q in enumerate(tracks):
                    if q.rank == k.rank and q.last < k.first < q.last + LIFTED and np.hypot(q.x - k.x, q.y - k.y) < reach and (
                            zone.gone(q, k) or not any(q is c for c in zone.tracks)):
                        tracks[i], k.origin = k, q.origin
                        zone.tracks = [c for c in zone.tracks if c is not q]
                        zone.lifted = [c for c in zone.lifted if c is not q]
                        return True
        return False

    def frame(self, t: float, frame) -> list[dict]:
        return self._follow(self._see(t, frame))

    def _see(self, t: float, frame) -> Sight:
        """Looks at one picture. Changes nothing that `_follow` uses, except through what it returns, as that may run at the same time."""
        self.frame_width = frame.shape[1]
        h = self.finder.update(frame)
        sight = Sight(t, [], self.finder.quality)
        if h is None:
            sight.warnings.append("the table markers have not been found")
            self.looked = t
            return sight
        if self.finder.quality < .3:
            sight.warnings.append("the table markers are hidden")
        if self.table:
            if self.frames_read % 100 == 0:
                self.grey = colourless(frame)
            self.frames_read += 1
            if self.grey:
                sight.warnings.append("the picture is black and white, so chips can't be matched to the table file and bets are wrong")
        if isinstance(self.finder, TableFinder) and self.frames_seen % 10 == 0:
            self.lamp.see_markers(frame, h, self.layout, [i for i in self.finder.visible if i in self.layout.markers])
        self.frames_seen += 1
        if self.stacked:
            if self.finder.moved:                   # the camera was bumped, so the circles lie elsewhere in the picture
                self.piles = None
            self.piles = self.piles or self._pile_reader(frame, h)
            self.piles.see(t, frame)
            sight.piles = self.piles
        frame, h = shrink(frame, h, self.layout)
        light = self.brightness.see(frame, h, t)
        for zone in (*self.zones.values(), *self.trays.values(), *self.eyes.values()):
            zone.light = light
        if self.brightness.unsteady:
            sight.warnings.append("the light on the table changes a lot, so cards may be missed")

        sight.shuffle = self.finder.shuffle_visible
        if sight.shuffle or self.seen < 12:
            # While the shuffle marker lies there the zones are not a clear table. It takes
            # up to a second to notice it, so nothing is read in the first second either.
            self.seen += 1
            if sight.shuffle:
                for eye in self.eyes.values():
                    eye.forget()
        else:
            sight.chips = {s: self._look(tray, frame, h, True) for s, tray in self.trays.items()}
            sight.looks = {to: self._look(zone, frame, h, False) for to, zone in self.zones.items()}
            sight.stills = {to: (eye.previous, eye.still) for to, eye in self.eyes.items()}
            sight.pressed, self.pressed = self.pressed, set()
        if self.preview:
            if self.apart:
                self._draw(frame, h)
            else:
                sight.shown = frame, h              # drawn with the cards that this picture confirms
        self.looked = t
        return sight

    def _follow(self, sight: Sight) -> list[dict]:
        """What a picture means for the game: the events it brings."""
        self.warnings, self.asked, self.at = sight.warnings, sight.piles, sight.t
        # Behind a live camera, wait for a pile only as long as the page stays recent.
        self.until = time.monotonic() + max(0.0, BEHIND - (self.looked - sight.t)) if self.apart else None
        out = self._play(sight)
        if sight.shown:
            self._draw(*sight.shown)
        self.followed = sight.t
        return out

    def _play(self, sight: Sight) -> list[dict]:
        t, looks, out = sight.t, sight.looks, []
        if sight.shuffle:
            out = self._clear(*self.zones.values(), *self.trays.values()) + self._shuffled()
            for z in (*self.zones.values(), *self.trays.values()):
                z.forget()
            self.amounts = dict.fromkeys(self.amounts, 0.0)
        if looks is None:
            return out
        for to, (small, still) in sight.stills.items():
            self.zones[to].previous, self.zones[to].still = small, still
        for s, chips in sight.chips.items():
            if chips is not None:
                self.trays[s].see(chips, t)
                self.amounts[s] = sum(self.values.get(c, 0) for c in self.trays[s].colours())
        strange = [s for s, tray in self.trays.items() if UNKNOWN in tray.colours()]
        why = "looks like none in the table file, or like two of them" if self.table else "can't be told by its colour"
        self.warnings += [f"a chip at P{s} {why}, so bets with it are not scored" for s in strange]
        self.votes.append((t, {s: None if s in strange else a for s, a in self.amounts.items()}))
        while self.votes and self.votes[0][0] < t - 4:
            self.votes.popleft()

        new, self.waiting = self.waiting, []
        if self.apart:
            looks = {to: cards and [c for c in cards if self._belongs(c, self.zones[to])] for to, cards in looks.items()}
        self._share(looks)
        for to, zone in self.zones.items():
            cards = looks[to]
            if cards is None:
                for k in zone.tracks:           # nothing moved, so what was visible still is
                    if any(c.rank == k.rank and np.hypot(k.x - c.x, k.y - c.y) < 9 for c in zone.cards):
                        k.last = t
                continue
            new += [(k, to) for k in zone.update(cards, t)]
        new.sort(key=lambda n: n[0].first)
        lying = any(k.reported for z in self.zones.values() for k in z.tracks)
        if new and self.asked and not self.logic.dealing and lying and t < new[0][0].first + SETTLED:
            self.waiting, new = new, []
            if self.apart:
                self.asked.ask(self.waiting[0][0].first, t)
        for k, seen_in in new:
            if self._counted_next_door(k, seen_in) or self._slid_over(k, seen_in):
                continue
            to = self._hand_of(k, seen_in)
            if self._laid_back(k, to) or self.logic.impossible(k, to) or self._collected(k, to):
                continue
            if self._passing(k, to):
                if k.bare or not any(k is q for q in self.zones[to].tracks):
                    continue
                if t - k.first < SETTLED:
                    self.waiting.append((k, seen_in))
                    continue
                self.rows.clear()               # it stays, so this dealer lays the row elsewhere
            if not self.logic.dealing:
                out += self.logic.open(*self._bets(k.first))
            out += self.logic.card(k, to, self._stake(to, t))
            self._remember(k, to)
            self.cards_since_shuffle += 1
        if self.logic.dealing:
            out += self.logic.insurance(self._steady(t), line=self._on_line(t))
            if len(self.logic.dealer) < 2:          # after that the dealer pays, perhaps in other chips
                self.logic.lost |= {s for s in strange if self._stake(s, t) is None}
        out += self._watch_hands()
        self.logic.half_back({s: self._stake(s, t) for s in self.logic.gone if len(self.logic.dealer) < 2})
        if lying:
            self.last_card = t
        elif (self.logic.dealing and t - self.last_card > (GONE if self.logic.dealt > 2 else LIFTED + WATCH)       # nobody has played with two cards
              and not any(k.n and t - k.first < 2 * WATCH for k in self.zones["dealer"].tracks)):          # shown once all others are gone
            own = self.logic.dealer
            if own and hand_value([VALUES[rank_index(q.rank)] for q in own])[0] < 17:       # a dealer has to draw up to 17
                out += self._glimpse("dealer", [VALUES[rank_index(q.rank)] for q in own], own, lambda total, soft: total >= 17)
            out += self.logic.end()
            self.picked_up = []
            for z in self.zones.values():       # a card of the next round is never one of this round's put back
                z.lifted = []

        if sight.pressed & {"end_round", "shuffle"}:
            out += self._clear(*self.zones.values())
        if "shuffle" in sight.pressed:
            out += self._shuffled()
        return out

    def _clear(self, *zones) -> list[dict]:
        for z in zones:
            z.clear()
        self.waiting, self.picked_up = [], []
        return self.logic.end()

    def _pile_reader(self, frame, h) -> BetReader:
        w, d = self.layout.width, self.layout.height
        view = View(project(h, [(0, 0), (w, 0), (w, d), (0, d)]), (w, d), frame.shape[1::-1], self.stacked)
        spots = {}
        for s, z in self.layout.bets.items():
            c, side, near = project(h, [z.centre, (z.x + z.w, z.centre[1]), (z.centre[0], z.y + z.h)])
            spots[s] = Spot(*map(float, c), float(np.hypot(*(side - c))), float(np.hypot(*(near - c))))
        return BetReader(spots, view, faces_from_table(self.table), trust=self.trust)

    def _on_line(self, t: float) -> set[int]:
        """The spots with chips on the insurance line, while the dealer shows an ace."""
        if not self.asked or len(self.logic.dealer) != 1 or self.logic.dealer[0].rank != "A":
            return set()
        last = {s: states[-1] for s, z in self.asked.lines.items() if (states := z.known(t))}
        return {s for s, q in last.items() if q.start > self.logic.dealer[0].first and q.end - q.start >= OFFERED and q.takes[-1].piles(self.until)}

    def _shuffled(self) -> list[dict]:
        if not self.cards_since_shuffle:
            return []
        self.cards_since_shuffle = 0
        return [{"type": "shuffle"}]

    def _bets(self, before: float) -> tuple[dict[int, tuple[float, float]], list[int], dict[int, tuple[float, float]]]:
        """The bet on each spot with how steadily it was read, the spots where it can't be read, and the bets that are only a guess."""
        if self.asked:
            found = self.asked.bets(before, self.at, self.until)
            return ({s: (b.amount, b.confidence) for s, b in found.items() if b.amount is not None}, [s for s, b in found.items() if not b.guess],
                    {s: (b.guess, b.confidence) for s, b in found.items() if b.amount is None and b.guess})
        votes = [v for t, v in self.votes if before - BET_WINDOW <= t < before] or [v for t, v in self.votes if t < before][-3:]
        last = [v for t, v in self.votes if before - LAST_CHIP <= t < before]
        out, unread = {}, []
        for s in self.trays:
            if votes:
                amount, n = Counter(v[s] for v in votes).most_common(1)[0]
                late = {v[s] for v in last}
                if len(last) >= 3 and len(late) == 1 and None not in late and amount is not None and max(late) > amount:
                    amount = late.pop()
                    n = sum(v[s] == amount for v in votes)
                if amount is None:
                    unread.append(s)
                elif amount:
                    out[s] = amount, n / len(votes)
        return out, unread, {}

    def _stake(self, to, t: float) -> float | None:
        """What lies on the spot now, or None when it can't be read."""
        if self.asked and to != "dealer":
            if to not in self.logic.bets or not any(len(q.tracks) in (1, 2) for q in self.logic.hands.get(to, ())):
                return None                     # it makes no difference now, and reading a pile takes long
            lying = self.asked.now(to, self.at, self.until)
            return lying.amount if lying else 0.0
        if to not in self.trays:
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
