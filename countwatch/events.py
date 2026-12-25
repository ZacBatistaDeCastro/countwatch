"""The event format: the one contract between any reader and the detector.

A reader can be the simulator, a person typing, or a camera pipeline. Each
event is a JSON object; a recording is one event per line (JSONL).

type            fields
--------------  -----------------------------------------------------------
table_open      table, rules (see rules.Rules.to_dict), recording?
                                                       recording is an id that stays the
                                                       same however often it is saved
shuffle         only?                                  a new shoe starts; the count resets. only is true
                                                       when it is known that the cards were not shuffled
                                                       again before the next shuffle event
mid_shoe_start  cards_gone?                            recording begins, or resumes
                                                       after a gap, inside a shoe
player_joined   player, spot
player_left     player
bet             player, spot, amount, confidence?,     sent before deal_start. unsure is true when chips were
                unsure?                                seen and the amount is only the likeliest one. Such a
                                                       bet is scored, but never makes or clears a winner
deal_start      round, unread?                         bets are closed. unread lists players
                                                       whose bet was seen but not read
card            rank | probs | neither, to, hand?, confidence?
insurance       player, spot                           only when a bet is made
action          player, spot, action, hand?,           hit stand double split surrender. One read with
                confidence?                            less than 0.8 is not held against the player
round_end       net?, unread?                          net is {player: chips won or lost}. unread lists
                                                       players whose stake changed to one not read
truth           players, date?                         last line of a test game: {player: "counter" or
                                                       "ordinary"}. Only `trial` reads it, never the score

card.to is "dealer", "burn" or a spot number. card.rank is one of
A 2 3 4 5 6 7 8 9 T J Q K. card.probs maps ranks to probabilities. A card that
was seen but could not be read has neither; send it anyway. card.hand numbers split hands from 0.
Confidence and probabilities run from 0 to 1.
`t` (seconds) is optional on every event.

`player` is an identity the casino supplies (seat tracking, loyalty card, or an
operator). The format does not include names or faces.
"""

from __future__ import annotations

import json
from typing import Iterable, Iterator

from .count import RANK_INDEX

REQUIRED = {
    "table_open": ("rules",),
    "shuffle": (),
    "mid_shoe_start": (),
    "player_joined": ("player", "spot"),
    "player_left": ("player",),
    "bet": ("player", "spot", "amount"),
    "deal_start": ("round",),
    "card": ("to",),
    "insurance": ("player", "spot"),
    "action": ("player", "spot", "action"),
    "round_end": (),
    "truth": ("players",),
}
ACTIONS = ("hit", "stand", "double", "split", "surrender")


def _number(x, low: float, high: float) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and low <= x <= high


def validate(event: dict) -> dict:
    """Raise ValueError if an event is malformed, otherwise return it."""
    if not isinstance(event, dict):
        raise ValueError("an event must be a JSON object")
    kind = event.get("type")
    if not isinstance(kind, str) or kind not in REQUIRED:
        raise ValueError(f"unknown event type {kind!r}")
    missing = [f for f in REQUIRED[kind] if f not in event]
    if missing:
        raise ValueError(f"{kind} event is missing {', '.join(missing)}")
    if "player" in REQUIRED[kind] and not isinstance(event["player"], str):
        raise ValueError(f"{kind}.player must be text")
    for name in ("spot", "hand"):
        if event.get(name) is not None and type(event[name]) is not int or name in REQUIRED[kind] and event[name] is None:
            raise ValueError(f"{kind}.{name} must be a whole number")
    if kind == "table_open":
        if not isinstance(event.get("recording", ""), str):
            raise ValueError("table_open.recording must be text")
        if not isinstance(event["rules"], dict):
            raise ValueError("table_open.rules must be an object")
    if kind == "shuffle" and not isinstance(event.get("only", False), bool):
        raise ValueError("shuffle.only must be true or false")
    if kind == "mid_shoe_start" and event.get("cards_gone") is not None and not _number(event["cards_gone"], 0, 416):
        raise ValueError("mid_shoe_start.cards_gone must be between 0 and 416")
    if kind == "round_end" and event.get("net") is not None:
        net = event["net"]
        if not isinstance(net, dict) or not all(_number(v, -1e12, 1e12) for v in net.values()):
            raise ValueError("round_end.net must give each player a number")
    if kind in ("deal_start", "round_end"):
        unread = event.get("unread", [])
        if not isinstance(unread, list) or not all(isinstance(p, str) for p in unread):
            raise ValueError(f"{kind}.unread must be a list of players")
    if kind == "card":
        if not isinstance(event.get("probs") or {}, dict):
            raise ValueError("card.probs must map ranks to probabilities")
        ranks = list(event.get("probs") or {})
        if event.get("rank") is not None:
            ranks.append(event["rank"])
        for r in ranks:
            if str(r).upper() not in RANK_INDEX:
                raise ValueError(f"unknown rank {r!r}")
        if event["to"] not in ("dealer", "burn") and type(event["to"]) is not int:
            raise ValueError("card.to must be 'dealer', 'burn' or a spot number")
        if not all(_number(p, 0, 1) for p in (event.get("probs") or {}).values()):
            raise ValueError("card.probs must be between 0 and 1")
    if kind == "truth":
        if not isinstance(event["players"], dict) or not all(t in ("counter", "ordinary") for t in event["players"].values()):
            raise ValueError("truth.players must say counter or ordinary for each player")
        if not isinstance(event.get("date", ""), str):
            raise ValueError("truth.date must be text")
    if event.get("confidence") is not None and not _number(event["confidence"], 0, 1):
        raise ValueError("confidence must be between 0 and 1")
    if kind == "bet" and not (_number(event["amount"], 0, 1e9) and event["amount"] > 0):
        raise ValueError("bet.amount must be a positive number")
    if kind == "bet" and not isinstance(event.get("unsure", False), bool):
        raise ValueError("bet.unsure must be true or false")
    if kind == "action" and event["action"] not in ACTIONS:
        raise ValueError(f"unknown action {event['action']!r}")
    return event


def write_jsonl(events: Iterable[dict], path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, separators=(",", ":")) + "\n")


def read_jsonl(path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield validate(json.loads(line))
                except ValueError as err:
                    raise ValueError(f"{path}, line {n}: {err}") from None
