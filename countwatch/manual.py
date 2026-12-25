"""Manual entry: short typed commands become events.

ManualTable holds the logic for both the terminal (`run`) and the browser
(dashboard.serve). Commands are cheap to type and forgiving about order: the
cards of a round are put back into dealing order before they reach the
tracker, so each decision is judged at the count the player could have known.
"""

from __future__ import annotations

import difflib
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .count import VALUES, rank_index
from .detector import ALERT_LINE, WATCH_LINE, Assessment, Detector
from .edge import alert_word
from .events import read_jsonl, write_jsonl
from .monitor import seen_betting
from .rules import Rules, named_rules
from .strategy import hand_value
from .tracker import Tracker

HELP = """\
Bets, then cards, then `end`. Join commands with commas: 1 K 7, 2 5 5, d 6

  b 1 10          spot 1 bets 10            b 1 10 2 25    several spots
  b 10            every seat bets 10        same           repeat the last bets
  1 K 7           cards to spot 1. A third card is a hit. K7 without a space works too.
  d 6             dealer's card, then later d 10 5
  dd 1 5          double and draw a 5       split 1 5 9    split, one card on each hand
  1a 4 / 1b 9     cards to the first / second hand after a split
  ins 1           insurance                 sur 1          surrender
  stand 1         optional: `end` fills in any stand you left out
  end             finish the round (`end anyway` if cards are missing)
  shuffle         new shoe, count back to 0
  undo            take back the last line   seat 2 Anna    change who sits at spot 2
  count           show the count            help, quit

Count only: with no bets down, just type cards: K 7 2 A
During a round, `c 5` counts a card without giving it to a spot. ? is an unread card."""

_VERBS = {
    "b": "bet", "bet": "bet", "same": "same", "d": "dealer", "dealer": "dealer",
    "c": "loose", "card": "loose", "cards": "loose", "i": "insurance", "ins": "insurance", "insurance": "insurance",
    "h": "hit", "hit": "hit", "s": "stand", "st": "stand", "stand": "stand", "dd": "double", "double": "double",
    "p": "split", "split": "split", "sur": "surrender", "surrender": "surrender",
    "e": "end", "end": "end", "shuffle": "shuffle", "seat": "seat",
    "u": "undo", "undo": "undo", "count": "count", "help": "help",
}
_ON_SPOT = {"insurance", "hit", "stand", "double", "split", "surrender"}
_ADDRESS = re.compile(r"(\d{1,3})([a-h]?)")
_CARDS = re.compile(r"(?:10|[a2-9tjqk?])+")
_AMOUNT = re.compile(r"\$?(\d{1,9}(?:\.\d{1,2})?)")


class CommandError(ValueError):
    """A command that could not be followed. The table is unchanged."""


@dataclass
class Hand:
    cards: list[str] = field(default_factory=list)
    doubled: bool = False
    stood: bool = False
    surrendered: bool = False
    from_split: bool = False

    @property
    def values(self) -> list[int]:
        return [0 if c == "?" else VALUES[rank_index(c)] for c in self.cards]

    @property
    def total(self) -> int:
        return hand_value(self.values)[0]

    @property
    def natural(self) -> bool:
        return len(self.cards) == 2 and self.total == 21 and not self.from_split

    @property
    def unread(self) -> bool:
        return "?" in self.cards

    @property
    def note(self) -> str:
        if self.surrendered:
            return "surrendered"
        if self.total > 21:
            return "bust"
        if self.natural:
            return "blackjack"
        return "doubled" if self.doubled else "stands" if self.stood else ""


def parse_cards(tokens: list[str]) -> list[str]:
    cards = []
    for token in tokens:
        if not _CARDS.fullmatch(token.lower()):
            raise CommandError(f"Cannot read {token!r} as a card. Cards are A 2-9 10 (or T) J Q K, or ? if unread.")
        cards += ["T" if c == "10" else c.upper() for c in re.findall(r"10|.", token.lower())]
    return cards


def dealing_order(events: list[dict]) -> list[dict]:
    """The events of one round in the order they happen at a table."""
    start = next((i for i, e in enumerate(events) if e["type"] == "deal_start"), None)
    if start is None:
        return events
    received, acted = Counter(), set()

    def key(e):
        kind, spot = e["type"], e.get("spot", 0)
        if kind == "card":
            to = e["to"]
            received[to] += 1
            if to == "dealer":
                return (1, 0) if received[to] == 1 else (6, 0)
            if to == "burn":
                return (5, 1000)
            if received[to] <= 2 and to not in acted:
                return (0 if received[to] == 1 else 2, to)
            return (5, to)
        if kind == "insurance":
            return (4, spot)
        if kind == "action":
            acted.add(spot)
            return (5, spot)
        return (9, 0)

    keys = [key(e) for e in events[start + 1:]]
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return events[:start + 1] + [events[start + 1 + i] for i in order]


class ManualTable:
    """A table driven by typed commands or by events.

    `events` is the whole session and the only state that matters: everything
    else is rebuilt from it, which is also how undo works.
    """

    def __init__(self, rules: Rules | None = None, players: int | list[str] = 2, events: list[dict] | None = None):
        self._undo: list[tuple[int, list[dict], str]] = []
        self.revision = 0          # changes whenever the events do
        self.round_revision = 0    # changes whenever finished rounds do
        if events:
            self.rebuild(events)
            return
        if isinstance(players, int):
            players = [f"P{i + 1}" for i in range(players)]
        names = [str(p).strip() for p in players]
        if not 1 <= len(names) <= 9 or not all(names) or len(set(names)) != len(names):
            raise ValueError("a table needs 1 to 9 players with different names")
        self.rebuild([{"type": "table_open", "table": "manual", "recording": uuid.uuid4().hex[:16],
                       "rules": (rules or named_rules(None)).to_dict()},
                      {"type": "shuffle"},
                      *({"type": "player_joined", "player": n, "spot": i + 1} for i, n in enumerate(names))])

    # State ------------------------------------------------------------
    def rebuild(self, events: list[dict]) -> None:
        old = self.tracker.logs if hasattr(self, "tracker") else {}
        self.events: list[dict] = []
        self.tracker = Tracker(strict=True)
        self.seats: dict[int, str] = {}
        self.last_bets: dict[int, float] = {}
        self._clear_shoe()
        for e in events:
            self._emit(e)
        # Scoring goes on from where it was. It checks for itself that the rounds it knew have not changed.
        for player, log in self.tracker.logs.items():
            if player in old:
                log.memo = old[player].memo
        self.revision += 1
        self.round_revision += 1

    def _clear_shoe(self):
        self.seen: Counter = Counter()
        self._clear_round()

    def _clear_round(self):
        self.round_start = len(self.events)
        self.bets: dict[int, float] = {}
        self.hands: dict[tuple[int, int], Hand] = {}
        self.dealer = Hand()
        self.insured: set[int] = set()
        self.unread: set[str] = set()      # players whose bet was seen but not read
        self.dealing = False

    def _emit(self, e: dict) -> None:
        finished = self.tracker.feed(e) == "round"
        self.events.append(e)
        self.revision += 1
        kind = e["type"]
        if kind == "table_open":
            self.seats, self.last_bets = {}, {}
            self._clear_shoe()
        elif kind in ("shuffle", "mid_shoe_start"):
            self._clear_shoe()
        elif kind == "player_joined":
            self.seats[e["spot"]] = e["player"]
        elif kind == "player_left":
            self.seats = {s: p for s, p in self.seats.items() if p != e["player"]}
        elif kind == "bet":
            self.seats[e["spot"]] = e["player"]
            self.bets[e["spot"]] = float(e["amount"])
        elif kind == "deal_start":
            self.dealing = True
            self.unread = set(e.get("unread", ()))
            self.hands = {(s, 0): Hand() for s in self.bets}
        elif kind == "card":
            probs = e.get("probs")
            rank = e.get("rank") or (max(probs, key=probs.get) if probs else "?")
            rank = "T" if rank == "10" else rank.upper()
            self.seen[rank] += 1
            if e["to"] == "dealer":
                self.dealer.cards.append(rank)
            elif e["to"] != "burn":
                self.hands.setdefault((e["to"], e.get("hand", 0)), Hand()).cards.append(rank)
        elif kind == "insurance":
            self.insured.add(e["spot"])
        elif kind == "action":
            self._act(e)
        elif kind == "round_end":
            if self.bets:
                self.last_bets = self.bets
            self._clear_round()
        if finished:
            self.round_revision += 1

    def _act(self, e):
        hand = self.hands.get((e["spot"], e.get("hand", 0)))
        if hand is None:
            return
        act = e["action"]
        if act == "double":
            hand.doubled = True
        elif act == "stand":
            hand.stood = True
        elif act == "surrender":
            hand.surrendered = True
        elif act == "split" and len(hand.cards) >= 2:
            new = max(h for s, h in self.hands if s == e["spot"]) + 1
            hand.from_split = True
            self.hands[(e["spot"], new)] = Hand([hand.cards.pop()], from_split=True)

    @property
    def rules(self) -> Rules:
        return self.tracker.rules

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    def _replace_round(self, events: list[dict]) -> None:
        if events != self.events[self.round_start:]:
            self.rebuild(self.events[:self.round_start] + events)

    def _transaction(self, change, label: str):
        """Run `change`; on failure put everything back, on success allow undo."""
        start, before, revision = self.round_start, self.events[self.round_start:], self.revision
        try:
            result = change()
        except Exception as err:
            if self.revision != revision:
                self.rebuild(self.events[:start] + before)
            if isinstance(err, (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError)):
                raise err if isinstance(err, CommandError) else CommandError(f"Bad event: {err}") from None
            raise
        if self.revision != revision:
            self._undo.append((start, before, label))
        return result

    def undo(self) -> str:
        if not self._undo:
            raise CommandError("Nothing to undo.")
        start, before, label = self._undo.pop()
        self.rebuild(self.events[:start] + before)
        return f"Took back: {label}"

    def add_events(self, events: list[dict]) -> None:
        """Feed ready-made events, for example from another reader. All or nothing."""
        def change():
            for e in events:
                if not isinstance(e, dict):
                    raise CommandError("Each event must be a JSON object.")
                if "player" in e and not (isinstance(e["player"], str) and 0 < len(e["player"]) <= 100):
                    raise CommandError("player must be a short piece of text.")
                for name in ("spot", "hand"):
                    if name in e and type(e[name]) is not int:
                        raise CommandError(f"{name} must be a whole number.")
                self._emit(e)
        self._transaction(change, f"{len(events)} event{'s' * (len(events) != 1)}")

    # Commands ---------------------------------------------------------
    def command(self, text: str) -> str:
        """Follow one typed line and say what was understood. Raises CommandError."""
        parts = [p.split() for p in re.split(r"[,;]", text) if p.strip()]
        if not parts:
            return ""
        if any(_VERBS.get(p[0].lower()) == "undo" for p in parts):
            if len(parts) > 1 or len(parts[0]) > 1:
                raise CommandError("Type undo on its own line. Repeat it to go back further.")
            return self.undo()

        def change():
            seen = self.seen.copy()
            said, betting = [], False
            for p in parts:
                # "b 1 10, 2 5" means two bets, unless spot 2 has one already and the 5 is its card.
                if (betting and len(p) == 2 and p[0].isdigit() and int(p[0]) in self.seats and int(p[0]) not in self.bets
                        and _AMOUNT.fullmatch(p[1])):
                    p = ["b", *p]
                betting = _VERBS.get(p[0].lower()) == "bet"
                said.append(self._statement(p))
            if self.dealing:
                self._replace_round(dealing_order(self.events[self.round_start:]))
            limit = 4 * self.rules.decks
            over = [r for r, n in self.seen.items() if r != "?" and n > limit and n > seen[r]]
            said += [f"Check: {self.seen[r]} cards of rank {r} in a {self.rules.decks}-deck shoe, which has {limit}. "
                     "Was there a typo or a shuffle?" for r in over]
            return " ".join(s for s in said if s)

        return self._transaction(change, text.strip())

    def _statement(self, words: list[str]) -> str:
        head, rest = words[0].lower().rstrip(":"), words[1:]
        address = _ADDRESS.fullmatch(head)
        if address and rest and _VERBS.get(rest[0].lower()) in _ON_SPOT:
            return getattr(self, "_do_" + _VERBS[rest[0].lower()])([head, *rest[1:]])
        if head in _VERBS:
            return getattr(self, "_do_" + _VERBS[head])(rest)
        if self.bets:
            if address:
                return self._do_hit(words) if rest else self._need_cards(head)
            if _CARDS.fullmatch(head):
                raise CommandError(f"Whose card is that? Start with a spot number or d for the dealer, "
                                   f"or type c {' '.join(words)} to count it only.")
        elif _CARDS.fullmatch(head):
            return self._do_loose(words)
        elif address:
            raise CommandError(f"No bets are down. Bet first, for example: b {address[1]} 10")
        close = difflib.get_close_matches(head, [v for v in _VERBS if len(v) > 2], 1)
        raise CommandError(f"Do not know {words[0]!r}. " + (f"Did you mean {close[0]}?" if close else "Type help."))

    def _need_cards(self, where):
        raise CommandError(f"Which card? For example: {where} K")

    def _card(self, rank: str, to, hand: int | None = None):
        e = {"type": "card", "to": to}
        if rank != "?":
            e["rank"] = rank
        if hand is not None:
            e["hand"] = hand
        self._emit(e)

    def _deal(self):
        if not self.bets:
            raise CommandError("No bets are down. Bet first, for example: b 1 10")
        if not self.dealing:
            self._emit({"type": "deal_start", "round": self.tracker.round + 1})

    def _find(self, word: str | None) -> tuple[int, int, Hand]:
        m = _ADDRESS.fullmatch((word or "").lower().rstrip(":"))
        if not m:
            raise CommandError("Which spot? Give its number, for example: stand 1")
        spot = int(m[1])
        if not self.bets:
            raise CommandError(f"No bets are down. Bet first, for example: b {spot} 10")
        if spot not in self.bets:
            raise CommandError(f"Spot {spot} has no bet this round. Bets are on {', '.join(map(str, sorted(self.bets)))}.")
        self._deal()
        split = (spot, 1) in self.hands
        if split and not m[2]:
            raise CommandError(f"Spot {spot} is split. Say which hand: {spot}a or {spot}b.")
        hand = ord(m[2]) - 97 if m[2] else 0
        if (spot, hand) not in self.hands:
            raise CommandError(f"Spot {spot} has no hand {m[2]}.")
        return spot, hand, self.hands[(spot, hand)]

    def _open_hand(self, word) -> tuple[int, int, Hand]:
        spot, n, hand = self._find(word)
        drawn = hand.doubled and len(hand.cards) >= 3
        if hand.total > 21 or hand.surrendered or hand.stood or drawn:
            raise CommandError(f"Spot {word} is finished ({' '.join(hand.cards)}, {hand.note or hand.total}). "
                               "Use undo if that is wrong.")
        return spot, n, hand

    def _two_cards(self, word, what) -> tuple[int, int, Hand]:
        spot, n, hand = self._open_hand(word)
        if len(hand.cards) != 2 or hand.doubled:
            raise CommandError(f"Spot {word} needs exactly two cards to {what}; it has {len(hand.cards)}.")
        return spot, n, hand

    def _action(self, spot, hand, action):
        self._emit({"type": "action", "player": self.seats[spot], "spot": spot, "hand": hand, "action": action})

    def _draw(self, word, cards):
        for c in cards:
            spot, n, hand = self._open_hand(word)
            if len(hand.cards) >= 2 and not hand.doubled:
                self._action(spot, n, "hit")
            self._card(c, spot, n)

    def _do_bet(self, args):
        if self.dealing:
            raise CommandError("Cards are already out. Type end to finish this round, or undo.")
        if len(args) == 1 and args[0].isdigit() and int(args[0]) in self.seats:
            raise CommandError(f"Is {args[0]} a spot or an amount? Give both, b {args[0]} 10, or say b all {args[0]}")
        if len(args) == 1:
            pairs = [(str(s), args[0]) for s in sorted(self.seats)]
        elif args and args[0].lower() == "all" and len(args) == 2:
            pairs = [(str(s), args[1]) for s in sorted(self.seats)]
        elif args and len(args) % 2 == 0:
            pairs = list(zip(args[::2], args[1::2]))
        else:
            raise CommandError("Give a spot and an amount, for example: b 1 10")
        for spot, amount in pairs:
            m = _AMOUNT.fullmatch(amount)
            if not spot.isascii() or not spot.isdigit() or int(spot) not in self.seats:
                raise CommandError(f"There is no spot {spot}. Spots are {', '.join(map(str, sorted(self.seats)))}.")
            if not m or float(m[1]) <= 0:
                raise CommandError(f"{amount!r} is not a bet amount.")
            value = float(m[1])
            self._emit({"type": "bet", "player": self.seats[int(spot)], "spot": int(spot),
                        "amount": int(value) if value.is_integer() else value})
        return "Bets: " + ", ".join(f"{self.seats[s]} {a:g}" for s, a in sorted(self.bets.items())) + "."

    def _do_same(self, args):
        bets = [w for s, a in self.last_bets.items() if s in self.seats for w in (str(s), f"{a:.2f}")]
        if not bets:
            raise CommandError("There are no earlier bets to repeat.")
        return self._do_bet(bets)

    def _do_loose(self, args):
        cards = parse_cards(args)
        if not cards:
            self._need_cards("c")
        if self.bets:
            self._deal()
        for c in cards:
            self._card(c, "burn")
        n = len(cards)
        return f"Counted {n} card{'s' * (n != 1)}, no spot: {' '.join(cards)}."

    def _do_dealer(self, args):
        cards = parse_cards(args)
        if not cards:
            self._need_cards("d")
        self._deal()
        for c in cards:
            self._card(c, "dealer")
        return ""

    def _do_insurance(self, args):
        if not args:
            self._find(None)
        for word in args:
            spot, _, _ = self._find(word)
            if self.dealer.cards[:1] != ["A"]:
                raise CommandError("Insurance is only offered when the dealer shows an ace. Enter it first: d A")
            if spot in self.insured:
                raise CommandError(f"Spot {spot} already has insurance.")
            self._emit({"type": "insurance", "player": self.seats[spot], "spot": spot})
        return ""

    def _do_hit(self, args):
        cards = parse_cards(args[1:])
        if not cards:
            self._find(args[0] if args else None)
            self._need_cards(args[0])
        self._draw(args[0], cards)
        return ""

    def _do_stand(self, args):
        if not args:
            self._find(None)
        for word in args:
            spot, n, hand = self._open_hand(word)
            if len(hand.cards) < 2:
                raise CommandError(f"Spot {word} does not have two cards yet.")
            self._action(spot, n, "stand")
        return ""

    def _do_double(self, args):
        spot, n, _ = self._two_cards(args[0] if args else None, "double")
        cards = parse_cards(args[1:])
        if len(cards) > 1:
            raise CommandError("A doubled hand gets one card.")
        self._action(spot, n, "double")
        self._draw(args[0], cards)
        return "" if cards else f"Spot {args[0]} doubles. Its card next: {args[0]} 5"

    def _do_split(self, args):
        spot, n, hand = self._two_cards(args[0] if args else None, "split")
        cards = parse_cards(args[1:])
        if hand.values[0] != hand.values[1]:
            raise CommandError(f"Spot {args[0]} is not a pair ({' '.join(hand.cards)}).")
        if len(cards) > 2:
            raise CommandError("Give at most one card for each new hand, then use 1a and 1b.")
        self._action(spot, n, "split")
        new = max(h for s, h in self.hands if s == spot)
        for c, h in zip(cards, (n, new)):
            self._card(c, spot, h)
        return f"Spot {spot} is now hands {spot}{chr(97 + n)} and {spot}{chr(97 + new)}."

    def _do_surrender(self, args):
        spot, n, hand = self._two_cards(args[0] if args else None, "surrender")
        if hand.from_split:
            raise CommandError("A split hand cannot surrender.")
        self._action(spot, n, "surrender")
        return ""

    def _missing(self) -> str | None:
        for (spot, _), hand in sorted(self.hands.items()):
            if len(hand.cards) < 2 or (hand.doubled and len(hand.cards) < 3):
                return f"Spot {spot} is short of cards"
        live = any(h.total <= 21 and not h.surrendered and not h.natural for h in self.hands.values())
        if not self.dealer.cards:
            return "The dealer has no cards"
        if live and self.dealer.total < 17 and not self.dealer.unread:
            return f"The dealer has only {self.dealer.total}"
        return None

    def _with_stands(self) -> list[dict]:
        """This round's events with the stands that were left unsaid."""
        events = self.events[self.round_start:]
        if self.dealer.natural:
            return events
        for (spot, n), hand in self.hands.items():
            split_aces = hand.from_split and hand.cards[:1] == ["A"]
            if (len(hand.cards) < 2 or hand.total >= 21 or hand.stood or hand.doubled or hand.surrendered
                    or split_aces):
                continue
            stand = {"type": "action", "player": self.seats[spot], "spot": spot, "hand": n, "action": "stand"}
            at = len(events)
            if hand.from_split:
                at = 1 + max(i for i, e in enumerate(events) if e["type"] in ("card", "action")
                             and e.get("to", e.get("spot")) == spot and e.get("hand", 0) == n)
            events.insert(at, stand)
        return dealing_order(events)

    def _do_end(self, args):
        if not self.dealing:
            raise CommandError("No cards have been dealt this round.")
        if args and args[0].lower() not in ("anyway", "!"):
            raise CommandError("Type end, or end anyway if some cards were not seen.")
        missing = self._missing()
        if missing and not args:
            raise CommandError(f"{missing}. Add the cards, or type end anyway.")
        self._replace_round(self._with_stands())
        self._emit({"type": "round_end"})
        last = self.tracker.history[-1]

        def result(p):
            net = last["net"].get(p, 0)
            return f"{p} wins {net:g}" if net > 0 else f"{p} loses {-net:g}" if net < 0 else f"{p} even"
        return f"Round {last['round'] + 1}: " + ", ".join(map(result, last["bets"])) + "."

    def _do_shuffle(self, args):
        if self.dealing:
            raise CommandError("A round is under way. Type end first, or undo.")
        bets = [e for e in self.events[self.round_start:] if e["type"] == "bet"]
        self._emit({"type": "shuffle"})
        for e in bets:
            self._emit(e)
        return "New shoe. The count is 0."

    def _do_seat(self, args):
        if self.bets:
            raise CommandError("Change seats between rounds, before the bets.")
        if len(args) < 2 or not re.fullmatch(r"[1-9]", args[0]):
            raise CommandError("Give a spot from 1 to 9 and a name, for example: seat 2 Anna")
        spot, name = int(args[0]), " ".join(args[1:])[:40]
        old = self.seats.get(spot)
        if old == name:
            return f"{name} is already at spot {spot}."
        if old and list(self.seats.values()).count(old) == 1:
            self._emit({"type": "player_left", "player": old})
        self._emit({"type": "player_joined", "player": name, "spot": spot})
        return f"{name} is at spot {spot}."

    def _do_count(self, args):
        c = self.tracker.count
        return (f"Running count {round(c.running, 1):+g}, true count {c.true_count:+.1f}, "
                f"{c.cards_dealt} cards out, {c.decks_remaining:.2f} decks left.")

    def _do_help(self, args):
        return HELP

    # Display ----------------------------------------------------------
    def snapshot(self) -> dict:
        """The table right now, as plain data."""
        c = self.tracker.count

        def show(hand):
            return {"cards": hand.cards, "total": hand.total if hand.cards and not hand.unread else None,
                    "note": hand.note}
        return {
            "running": c.running, "true_count": c.true_count, "decks_remaining": c.decks_remaining,
            "cards_dealt": c.cards_dealt, "shoe": self.tracker.shoe, "dealing": self.dealing,
            "round": self.tracker.round + (0 if self.dealing else 1),
            "dealer": show(self.dealer),
            "spots": [{"spot": s, "player": p, "bet": self.bets.get(s), "unread": p in self.unread, "insured": s in self.insured,
                       "hands": [show(h) for (hs, _), h in sorted(self.hands.items()) if hs == s and h.cards]}
                      for s, p in sorted(self.seats.items())],
            "can_undo": self.can_undo, "recent": [label for *_, label in self._undo[-8:]],
        }


def open_table(rules: Rules | None, players: int | list[str], save=None) -> ManualTable:
    """A new table, or the one in `save` if that file already has a session."""
    if save and Path(save).exists() and Path(save).stat().st_size:
        return ManualTable(events=list(read_jsonl(save)))
    return ManualTable(rules, players)


def save_events(table: ManualTable, path) -> None:
    """Replace the file in one step, so a crash never leaves half a session."""
    temporary = f"{path}.tmp"
    write_jsonl(table.events, temporary)
    os.replace(temporary, path)


def state_word(a: Assessment, min_hands: int) -> str:
    if a.alert:
        return f"{alert_word(a.level)}, {a.flag}"
    if a.poor_feed and not a.can_alert:
        return f"cannot judge ({'the big bets often could not be read' if a.big_unread else 'the feed has faults'})"
    if not a.can_alert:
        return f"early (needs {min_hands} rounds)"
    if a.score >= WATCH_LINE or a.second_hand:
        return "watch"
    if a.poor_feed:
        return f"cannot judge ({'the big bets often could not be read' if a.big_unread else 'the feed has faults'})"
    return "no sign" if a.enough_evidence else "early (not enough shoes yet)"


def _status(table: ManualTable) -> str:
    s = table.snapshot()
    parts = [f"count {round(s['running'], 1):+g}  true {s['true_count']:+.1f}  decks {s['decks_remaining']:.1f}"]
    for spot in s["spots"]:
        if spot["bet"]:
            hands = " / ".join(" ".join([*h["cards"], f"({h['note'] or h['total'] or '?'})"]) for h in spot["hands"])
            parts.append(f"{spot['spot']} {spot['player']} bet {spot['bet']:g} {hands}".rstrip())
    if s["dealer"]["cards"]:
        parts.append(f"dealer {' '.join(s['dealer']['cards'])} ({s['dealer']['total'] or '?'})")
    return "  " + "  |  ".join(parts)


def run(rules: Rules | None = None, players: int | list[str] = 2, save=None, detector: Detector | None = None) -> None:
    """Terminal manual entry. Ends on `quit`, Ctrl-D or Ctrl-C."""
    detector = detector or Detector.load()
    table = open_table(rules, players, save)
    print(f"{table.rules.decks} decks. " + ", ".join(f"spot {s}: {p}" for s, p in sorted(table.seats.items()))
          + ". Type help for commands.")
    if table.tracker.history:
        print(f"Continuing {save}: {len(table.tracker.history)} rounds so far, with the rules and players saved there.")
    print(_status(table))
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.lower() in ("quit", "exit", "q!"):
            break
        rounds = len(table.tracker.history)
        try:
            said = table.command(line)
            if save:
                save_events(table, save)
        except CommandError as err:
            print(f"  ! {err}")
            continue
        except OSError as err:
            print(f"  ! The line was taken but could not be saved: {err}. The next line tries again.")
            continue
        if said:
            print("  " + said.replace("\n", "\n  "))
        if len(table.tracker.history) > rounds:
            for player in seen_betting(table.tracker):
                a = detector.assess(table.tracker.logs[player], table.rules)
                print(f"  {player}: {a.points}{' of 100' if a.points != 'no score' else ''} (alert at {ALERT_LINE:.0f}), "
                      f"{a.hands} hands, {state_word(a, detector.min_hands)}")
                for reason in a.reasons if a.alert or a.score >= WATCH_LINE else ():
                    print(f"    - {reason}")
        print(_status(table))
    if save:
        print(f"Saved in {save}.")
