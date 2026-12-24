"""Count engine: running count, true count, decks remaining."""

from __future__ import annotations

import math

import numpy as np

RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K")
RANK_INDEX = {r: i for i, r in enumerate(RANKS)}
RANK_INDEX["10"] = RANK_INDEX["T"]
VALUES = (11, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10)
HI_LO = (-1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1)

# Depth is floored here so one misread near the end of a shoe cannot send the
# true count to infinity.
MIN_DECKS_REMAINING = 0.25
TAG_VARIANCE = 40 / 52


def rank_index(rank: str) -> int:
    try:
        return RANK_INDEX[rank.upper()]
    except (KeyError, AttributeError):
        raise ValueError(f"unknown rank {rank!r}") from None


def expected_tag(rank: str | None = None, probs: dict[str, float] | None = None,
                 confidence: float = 1.0) -> float:
    """Expected Hi-Lo tag of a card.

    `probs` maps ranks to probabilities, so a card that is 40% king, 35% queen
    and 20% jack counts as almost exactly -1. A bare rank with a confidence
    below 1 puts the remainder on an unknown card, whose expected tag is 0.
    A card seen but not read has no rank and contributes 0.
    """
    if probs:
        total = sum(probs.values())
        if total <= 0:
            return 0.0
        return sum(p * HI_LO[rank_index(r)] for r, p in probs.items()) / max(total, 1.0)
    if rank is None:
        return 0.0
    return HI_LO[rank_index(rank)] * confidence


def information(rank: str | None = None, probs: dict[str, float] | None = None,
                confidence: float = 1.0) -> float:
    """How much of a card was really read: 1 for certain, 0 for unread.

    A doubtful card moves the depth by less, for the reason given in
    CountEngine. The measure is the share of the tag's variance explained.
    """
    if not probs:
        return confidence ** 2
    total = max(sum(probs.values()), 1.0)
    square = sum(p * HI_LO[rank_index(r)] ** 2 for r, p in probs.items()) / total
    square += (1 - sum(probs.values()) / total) * TAG_VARIANCE
    return min(max(1 - (square - expected_tag(probs=probs) ** 2) / TAG_VARIANCE, 0.0), 1.0)


TAGS = np.array(HI_LO, float)


class DeckCheck:
    """Compares the ranks that were read with what a shuffled shoe can give.

    Every rank makes up one card in thirteen, and in a shoe that is dealt most
    of the way the share read cannot stray far from that. Six decks hold 24
    aces, so a feed that reports 32 is wrong whatever happened at the table.
    A rank is left alone until chance can no longer explain it, so a feed that
    reads well is not touched.
    """

    SURE = 4.0          # standard deviations that chance is allowed

    def __init__(self, decks: int):
        self.cards = 52 * decks
        self.seen, self.var = np.zeros(13), 0.0     # finished shoes

    def close_shoe(self, tally: np.ndarray) -> None:
        self.seen, self.var = self.seen + tally, self.var + self._variance(tally.sum())

    def _variance(self, n: float) -> float:
        # The longer a shoe runs, the less chance is left. That is only trusted
        # to the depth shoes are dealt to, as beyond it a shuffle may have been missed.
        left = max(1 - n / self.cards, 0.25) if n <= self.cards else 1.0
        return n * 12 / 169 * left

    def surplus(self, tally: np.ndarray, sure: float = SURE) -> np.ndarray:
        """Cards of each rank too many (or too few), 0 where it may be chance."""
        seen = self.seen + tally
        x = seen - seen.sum() / 13
        chance = self.var + self._variance(tally.sum()) + 0.25
        return np.where(x * x > sure ** 2 * chance, x, 0.0)

    def tags(self, tally: np.ndarray) -> np.ndarray:
        """What a card read as each rank is worth to the count.

        A surplus of sevens with a shortage of tens means that some "sevens"
        were tens, so a seven counts for part of a ten. A surplus with no
        matching shortage is cards that were not there, or came from anywhere,
        and is worth nothing. A shortage with no surplus is cards never seen,
        spread over all the others.
        """
        x = self.surplus(tally)
        over, short = x.clip(0), (-x).clip(0)
        if not x.any():
            return TAGS
        seen = np.maximum(self.seen + tally, 1.0)
        source = short @ TAGS / max(short.sum(), over.sum())
        unseen = short @ TAGS * max(1 - over.sum() / max(short.sum(), 1e-9), 0) / seen.sum()
        return TAGS + over / seen * (source - TAGS) + unseen


class CountEngine:
    """Hi-Lo count for one shoe. Call `see` per card and `shuffle` per shoe.

    Cards that were seen but not read do not advance the depth used for the
    true count. That is deliberate: if h of the cards are hidden, the best
    estimate of the running count shrinks by exactly the factor that the
    remaining decks do, so running / (decks we have not read) is unbiased.
    The same argument covers a shoe joined part way through.
    """

    def __init__(self, decks: int):
        if decks < 1:
            raise ValueError("decks must be positive")
        self.decks = decks
        self.check = DeckCheck(decks)
        self.tags = TAGS
        self.tally = [0.0] * 13
        self.shuffle()

    def shuffle(self, cards_gone: int = 0) -> None:
        """Start a shoe. `cards_gone` is for one joined after dealing began."""
        self.check.close_shoe(np.array(self.tally))
        self.tally = [0.0] * 13       # cards read of each rank
        self.cards_read = 0.0
        self.cards_unread = float(cards_gone)

    def see(self, rank: str | None = None, probs: dict[str, float] | None = None,
            confidence: float = 1.0) -> None:
        if rank is None and not probs:
            self.cards_unread += 1
            return
        if probs:
            total = max(sum(probs.values()), 1.0)
            for r, p in probs.items():
                self.tally[rank_index(r)] += p / total
        else:
            self.tally[rank_index(rank)] += confidence
        known = information(rank, probs, confidence)
        self.cards_read += known
        self.cards_unread += 1 - known

    def recheck(self) -> bool:
        """Bring the tags up to date with the deck check. True if they changed."""
        old, self.tags = self.tags, self.check.tags(np.array(self.tally))
        return old is not self.tags

    @property
    def running(self) -> float:
        return float(self.tags @ self.tally)

    @property
    def cards_dealt(self) -> int:
        return round(self.cards_read + self.cards_unread)

    @property
    def decks_remaining(self) -> float:
        """Decks physically left in the shoe."""
        return max(self.decks - self.cards_dealt / 52, 0.0)

    @property
    def true_count(self) -> float:
        return self.running / self.decks_unread

    @property
    def decks_unread(self) -> float:
        return max(self.decks - self.cards_read / 52, MIN_DECKS_REMAINING)

    @property
    def true_count_floor(self) -> int:
        return math.floor(self.true_count)
