"""What a playing mistake costs, as a share of the bet.

Worked out from the rules alone, for a shoe so large that dealt cards change
nothing. The dealer has already looked for a blackjack.
"""

from __future__ import annotations

from functools import lru_cache

from .rules import Rules

CARDS = {**{v: 1 / 13 for v in (2, 3, 4, 5, 6, 7, 8, 9, 11)}, 10: 4 / 13}
INSURANCE = 0.012            # share of the bet that insurance loses for each true count below 3
CLOSE_PLAY = 0.01            # the same for a close play, for each true count on the wrong side of its index


def _add(total: int, soft: bool, card: int) -> tuple[int, bool]:
    total, aces = total + card, soft + (card == 11)
    while total > 21 and aces:
        total, aces = total - 10, aces - 1
    return total, aces > 0


@lru_cache(None)
def _dealer(total: int, soft: bool, h17: bool, first: bool = False) -> dict[int, float]:
    """Chance of each final total. 22 is a bust."""
    if total > 21:
        return {22: 1.0}
    if total > 17 or total == 17 and not (soft and h17):
        return {total: 1.0}
    barred = {10: 11, 11: 10}.get(total) if first else None      # no blackjack under the upcard
    left = 1 - CARDS.get(barred, 0.0)
    ends: dict[int, float] = {}
    for card, p in CARDS.items():
        if card != barred:
            for end, q in _dealer(*_add(total, soft, card), h17).items():
                ends[end] = ends.get(end, 0.0) + p / left * q
    return ends


@lru_cache(None)
def _stand(total: int, up: int, h17: bool) -> float:
    if total > 21:
        return -1.0
    return sum(p * (end == 22 or total > end) - p * (end != 22 and total < end)
               for end, p in _dealer(up, up == 11, h17, True).items())


@lru_cache(None)
def _hit(total: int, soft: bool, up: int, h17: bool) -> float:
    value = 0.0
    for card, p in CARDS.items():
        t, s = _add(total, soft, card)
        value += p * (-1.0 if t > 21 else max(_stand(t, up, h17), _hit(t, s, up, h17) if t < 21 else -1.0))
    return value


def _double(total: int, soft: bool, up: int, h17: bool) -> float:
    return 2 * sum(p * _stand(_add(total, soft, card)[0], up, h17) for card, p in CARDS.items())


@lru_cache(None)
def _split(card: int, up: int, h17: bool, das: bool) -> float:
    value = 0.0
    for other, p in CARDS.items():
        t, s = _add(card, card == 11, other)
        best = _stand(t, up, h17)
        if card != 11:              # split aces get one card each
            best = max(best, _hit(t, s, up, h17), _double(t, s, up, h17) if das else -2.0)
        value += p * best
    return 2 * value


def worth(letter: str, total: int, soft: bool, pair: int, up: int, rules: Rules) -> float:
    """What a play earns on average, in bets, when everything after it is played well."""
    h17 = rules.dealer_hits_soft_17
    if letter == "R":
        return -0.5
    if letter == "P":
        return _split(pair, up, h17, rules.double_after_split) if pair else -2.0
    if letter == "S":
        return _stand(total, up, h17)
    return (_double if letter == "D" else _hit)(total, soft, up, h17)


def cost(letter: str, best: str, total: int, soft: bool, pair: int, up: int, rules: Rules) -> float:
    """What it costs to play `letter` where basic strategy says `best`."""
    return max(worth(best, total, soft, pair, up, rules) - worth(letter, total, soft, pair, up, rules), 0.0)
