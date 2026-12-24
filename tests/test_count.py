"""Count engine against shoes worked by hand and against simulation."""

import random

import numpy as np
import pytest

from countwatch.count import HI_LO, RANKS, CountEngine, expected_tag

TAG = {**dict.fromkeys("23456", 1), **dict.fromkeys("789", 0), **dict.fromkeys("TJQKA", -1)}


# Worked by hand. Each line is (decks, [(cards, running count, true count)]).
#
# Shoe 1, 6 decks
#   5 6 K 2 9 3      +1 +1 -1 +1  0 +1   RC  3   6 cards   3 / (6 - 6/52  = 306/52)  = 156/306  = 0.5098
#   4 4 A 7 2 5      +1 +1 -1  0 +1 +1   RC  6  12 cards   6 / (300/52)              = 312/300  = 1.0400
#   T J Q K 8 A      -1 -1 -1 -1  0 -1   RC  1  18 cards   1 / (294/52)              = 52/294   = 0.1769
# Shoe 2, 2 decks
#   K Q A T J A      six at -1           RC -6   6 cards  -6 / (98/52)               = -312/98  = -3.1837
#   9 8 7 9 2 T      0 0 0 0 +1 -1       RC -6  12 cards  -6 / (92/52)               = -312/92  = -3.3913
#   6 5 4 3 2 6 5 4  eight at +1         RC +2  20 cards   2 / (84/52)               = 104/84   = 1.2381
# Shoe 3, 1 deck
#   2 3 4 5 6 7 8 9  five +1, three 0    RC  5   8 cards   5 / (44/52)               = 260/44   = 5.9091
#   2 3 4 5 6        five +1             RC 10  13 cards  10 / (39/52)               = 520/39   = 13.3333
#   T T J Q K A A K  eight at -1         RC  2  21 cards   2 / (31/52)               = 104/31   = 3.3548
# Shoe 4, 8 decks
#   A A A 2 7 T      -1 -1 -1 +1 0 -1    RC -3   6 cards  -3 / (410/52)              = -156/410 = -0.3805
WORKED = [
    (6, [("56K293", 3, 156 / 306), ("44A725", 6, 312 / 300), ("TJQK8A", 1, 52 / 294)]),
    (2, [("KQATJA", -6, -312 / 98), ("98792T", -6, -312 / 92), ("65432654", 2, 104 / 84)]),
    (1, [("23456789", 5, 260 / 44), ("23456", 10, 520 / 39), ("TTJQKAAK", 2, 104 / 31)]),
    (8, [("AAA27T", -3, -156 / 410)]),
]


@pytest.mark.parametrize("decks,steps", WORKED)
def test_worked_shoes(decks, steps):
    c = CountEngine(decks)
    dealt = 0
    for cards, running, true in steps:
        for r in cards:
            c.see(r)
        dealt += len(cards)
        assert c.running == running
        assert c.true_count == pytest.approx(true)
        assert c.decks_remaining == pytest.approx(decks - dealt / 52)


def test_tags():
    assert dict(zip(RANKS, HI_LO)) == TAG
    assert expected_tag("10") == expected_tag("t") == -1
    with pytest.raises(ValueError):
        expected_tag("1")


@pytest.mark.parametrize("decks", [1, 2, 6, 8])
def test_full_shoe_sums_to_zero(decks):
    cards = list(RANKS) * 4 * decks
    random.Random(decks).shuffle(cards)
    c = CountEngine(decks)
    for r in cards:
        c.see(r)
    assert c.running == 0 and c.true_count == 0 and c.decks_remaining == 0


def test_probability_tags():
    assert expected_tag(probs={"K": .40, "Q": .35, "J": .20}) == pytest.approx(-0.95)
    assert expected_tag(probs={"K": 40, "Q": 35, "J": 25}) == pytest.approx(-1)      # unnormalised weights
    assert expected_tag(probs={"6": .5, "8": .5}) == pytest.approx(0.5)
    assert expected_tag(probs={"4": .5, "A": .5}) == pytest.approx(0)
    assert expected_tag("5", confidence=0.6) == pytest.approx(0.6)
    assert expected_tag() == expected_tag(probs={}) == expected_tag(probs={"K": 0.0}) == 0


def test_unread_cards_and_mid_shoe_start():
    c = CountEngine(6)
    c.shuffle(cards_gone=104)
    for r in "23456":
        c.see(r)
    c.see()
    assert (c.running, c.cards_read, c.cards_unread, c.cards_dealt) == (5, 5, 105, 110)
    assert c.decks_remaining == pytest.approx((312 - 110) / 52)
    assert c.true_count == pytest.approx(5 * 52 / 307)      # as if the other 105 were still in the shoe
    c.shuffle()
    assert (c.running, c.cards_dealt) == (0, 0)


def test_true_count_stays_finite_when_the_shoe_is_overrun():
    c = CountEngine(1)
    for _ in range(60):
        c.see("5")
    assert c.true_count == 60 / 0.25 and c.decks_remaining == 0


def hidden_card_trial(decks, dealt, hidden, trials=40000, seed=1):
    """Slope of the real true count on the engine's, and on the naive version.

    An unbiased estimate has slope 1. The naive version divides the partial
    running count by the decks physically left.
    """
    rng = np.random.default_rng(seed)
    shoe = np.repeat(HI_LO, 4 * decks)
    size, read = len(shoe), dealt - hidden
    full = np.empty(trials)
    part = np.empty(trials)
    for i in range(trials):
        out = rng.permutation(shoe)[:dealt]
        full[i], part[i] = out.sum(), out[:read].sum()    # which cards are hidden is random
    truth = full / ((size - dealt) / 52)
    ours, naive = part / ((size - read) / 52), part / ((size - dealt) / 52)
    return [(truth * x).mean() / (x * x).mean() for x in (ours, naive)] + [(truth - ours).mean()]


@pytest.mark.parametrize("decks,dealt,hidden", [(6, 200, 60), (2, 60, 20), (8, 250, 150)])
def test_ignoring_unread_cards_is_unbiased(decks, dealt, hidden):
    ours, naive, bias = hidden_card_trial(decks, dealt, hidden)
    assert ours == pytest.approx(1, abs=0.03)
    assert abs(bias) < 0.05
    assert naive < 0.9       # dividing by the decks physically left overstates the count


def test_doubtful_cards_give_an_unbiased_true_count():
    """Each rank is right with probability 0.8, otherwise random, and reported with confidence 0.8."""
    rng = np.random.default_rng(3)
    shoe = np.repeat(np.arange(13), 24)
    est, truth = [], []
    for _ in range(4000):
        out = rng.permutation(shoe)[:156]
        seen = np.where(rng.random(156) < 0.8, out, rng.integers(0, 13, 156))
        c = CountEngine(6)
        for r in seen:
            c.see(RANKS[r], confidence=0.8)
        est.append(c.true_count)
        truth.append(np.take(HI_LO, out).sum() / 3)
    est, truth = np.array(est), np.array(truth)
    assert (est * truth).mean() / (est * est).mean() == pytest.approx(1, abs=0.08)
