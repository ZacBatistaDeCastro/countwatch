"""Builds labelled sessions: simulate tables, corrupt the feed, extract features."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from .errors import ErrorModel, inject
from .features import features
from .players import SOLO_KINDS, make_player, random_ordinary
from .rules import PRESETS, Rules
from .sim import Seat, Table
from .tracker import run

# How often each rule set appears in training. Favourable games are weighted
# up because that is where counters go.
RULE_MIX = {"vegas_6d_s17": 0.35, "strip_6d_h17": 0.15, "vegas_6d_h17": 0.05, "favourable_6d_deep": 0.15,
            "vegas_8d_h17": 0.1, "favourable_2d_s17": 0.1, "vegas_2d_h17": 0.1}


@dataclass
class Session:
    kind: str
    group: str
    preset: str
    X: np.ndarray            # features after each round played
    rounds: np.ndarray       # table round of each line, counted from first sight
    wagered: float
    net: float
    base: float


def simulate(kind: str | None, seed: int, preset: str | None = None, errors: ErrorModel | None = None,
             rounds: int | None = None, companions: int | None = None, player_kw: dict | None = None,
             rules: Rules | None = None):
    """One table with a player of interest and some ordinary company.

    `kind` None picks a random ordinary player. Returns (table, events, seat).
    """
    rng = random.Random(seed)
    preset = preset or rng.choices(list(RULE_MIX), list(RULE_MIX.values()))[0]
    if rules is None:
        rules = PRESETS[preset]
        # Dealers do not place the cut card in the same spot every time.
        rules = rules.with_(penetration=min(0.9, max(0.5, rng.gauss(rules.penetration, 0.03))))
    player = make_player(kind, rng, rules, **(player_kw or {})) if kind else random_ordinary(rng, rules)
    others = rng.choice([0, 1, 2, 2, 3, 4]) if companions is None else companions
    if player.kind in ("back_counter", "team_big_player"):
        others = max(others, 1)
    length = rounds or rng.randrange(60, 401)
    join = rng.randrange(0, 25) if others else 0
    seats = [Seat("P1", player, join, join + length)]
    for i in range(others):
        j = rng.randrange(0, 60) if i else 0
        seats.append(Seat(f"P{i + 2}", random_ordinary(rng, rules), j))
    table = Table(rules, seats, rng)
    events = table.run(join + length)
    if errors and not errors.clean:
        events = list(inject(events, errors, random.Random(seed ^ 0x5EED)))
    return table, events, seats[0], preset


def session(kind: str | None, seed: int, **kw) -> Session | None:
    table, events, seat, preset = simulate(kind, seed, **kw)
    log = run(events).logs.get("P1")
    if log is None or not log.rows:
        return None
    X, idx = features(log, table.rules.decks)
    return Session(seat.player.kind, seat.player.group, preset, X.astype(np.float32), idx + 1,
                   seat.wagered, seat.net, seat.player.base)


def training_errors(rng: random.Random) -> ErrorModel:
    """Half the training feeds are clean, half have camera errors."""
    if rng.random() < 0.5:
        return ErrorModel()
    return ErrorModel(rng.uniform(0, 0.05), rng.uniform(0, 0.05), rng.uniform(0, 0.10),
                      rng.choice([1, 1, 2]))


def mixed_job(seed: int) -> Session | None:
    """One random training session: ordinary or solo counter, equal odds."""
    rng = random.Random(seed * 7919 + 13)
    kind = rng.choice(SOLO_KINDS) if rng.random() < 0.5 else None
    if kind and rng.random() < 0.06:
        kind = "full_cover"
    return session(kind, seed, errors=training_errors(rng))


def ordinary_job(seed: int) -> Session | None:
    """An ordinary player on a perfect feed. Camera errors hide false alarms, so
    lines set on faulty feeds would be too low for a good camera."""
    return session(None, seed)
