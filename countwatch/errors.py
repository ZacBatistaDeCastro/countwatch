"""Camera error injection: corrupts a clean event stream the way vision does."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Iterator

# Which ranks look alike. Tens and court cards mostly get confused with each
# other, which does not move the count; the rest can.
LOOKALIKES = {
    "A": "4J", "2": "37", "3": "28", "4": "A5", "5": "63", "6": "89", "7": "2A", "8": "639",
    "9": "68T", "T": "9JQK", "J": "QKT", "Q": "KJT", "K": "QJT",
}
FACES = set("TJQK")


@dataclass(frozen=True)
class ErrorModel:
    card_miss: float = 0.0        # card never reported at all
    card_misread: float = 0.0     # reported as another rank
    bet_error: float = 0.0        # bet amount wrong
    face_miss_bias: float = 1.0   # how many times likelier a court card is missed
    lookalike: float = 0.7        # share of misreads that go to a similar rank
    confused: str = ""            # "T7": tens read as sevens, as one card design did in tests
    confused_rate: float = 1.0
    doubled: str = ""             # ranks that are sometimes counted twice
    doubled_rate: float = 0.0

    @property
    def clean(self) -> bool:
        return not (self.card_miss or self.card_misread or self.bet_error or self.confused or self.doubled)


def misread_bet(amount: float, rng: random.Random) -> float:
    """One chip too many or few, or the wrong colour for the stack."""
    if rng.random() < 0.75:
        chip = 5 if amount < 50 else 25 if amount < 500 else 100
        return max(chip, amount + rng.choice([-chip, chip]))
    return max(1.0, amount * rng.choice([0.2, 0.5, 2, 5]))


def inject(events: Iterable[dict], model: ErrorModel, rng: random.Random) -> Iterator[dict]:
    if model.clean:
        yield from events
        return
    ranks = "A23456789TJQK"
    for e in events:
        kind = e["type"]
        if kind == "card" and e.get("rank"):
            rank = e["rank"]
            miss = model.card_miss * (model.face_miss_bias if rank in FACES else 1)
            if rng.random() < miss:
                continue
            if rng.random() < model.card_misread:
                pool = LOOKALIKES[rank] if rng.random() < model.lookalike else ranks.replace(rank, "")
                e = {**e, "rank": rng.choice(pool)}
            if model.confused and rank == model.confused[0] and rng.random() < model.confused_rate:
                e = {**e, "rank": model.confused[1]}
            if model.doubled and rank in model.doubled and rng.random() < model.doubled_rate:
                yield e
        elif kind == "bet" and rng.random() < model.bet_error:
            e = {**e, "amount": misread_bet(e["amount"], rng)}
        yield e
