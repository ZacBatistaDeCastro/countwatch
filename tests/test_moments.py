"""The moments a player raises, sits down or leaves."""

import numpy as np
import pytest

from countwatch.features import _lingering, phantom_counts
from countwatch.moments import _now_and_then, moment_evidence, moments
from countwatch.strategies import PHANTOMS, recent_counts
from countwatch.tracker import BET, DEPTH, PLAYED, SHOE, TC


def table(rng, shoes=6, rounds=19):
    """Rounds of a six-deck game with a true count that wanders as in a shuffled shoe. Nobody has bet yet."""
    a = np.zeros((shoes * rounds, 9))
    a[:, SHOE] = np.repeat(np.arange(shoes), rounds)
    a[:, DEPTH] = np.tile(np.arange(rounds) * 12, shoes)
    a[:, TC] = phantom_counts(a[:, DEPTH], a[:, SHOE], 6)[:, rng.integers(100, 256)]
    return a


def evidence(a):
    return moment_evidence(a, 6, phantom_counts(a[:, DEPTH], a[:, SHOE], 6)[:, :PHANTOMS], recent_counts(a, 6),
                           _lingering(a[:, TC] * (6 - a[:, DEPTH] / 52), a[:, SHOE]))


def bursts(a, start):
    """Bets 25, and 200 for five rounds each time `start` says so."""
    left = 0
    a[:, PLAYED] = 1
    for t in range(len(a)):
        left = 5 if not left and start(t) else max(left - 1, 0)
        a[t, BET] = 200 if left else 25
    return a


def visits(a, sit, leave):
    here = False
    for t in range(len(a)):
        here = not leave(t) if here else sit(t)
        a[t, PLAYED], a[t, BET] = here, 100 * here
    return a


def test_what_counts_as_a_moment():
    a = np.zeros((8, 9))
    a[:, SHOE] = [0, 0, 0, 0, 0, 1, 1, 1]
    a[:, BET] = [25, 25, 100, 100, 0, 0, 25, 0]
    a[:, PLAYED] = a[:, BET] > 0
    raised, sat, left, grew, stayed = moments(a)
    assert raised.tolist() == [-1, 0, 1, -1, -1, -1, -1, -1]     # nobody can raise from a big bet, or without one
    assert sat.tolist() == [-1, -1, -1, -1, -1, -1, 1, -1]       # the first round of a shoe tells nothing
    assert left.tolist() == [-1, 0, 0, 0, 1, -1, -1, 1]
    assert grew.tolist() == [-1, 0, 1, -1, -1, -1, -1, -1]       # 100 is four times the small bet of 25
    assert stayed.tolist() == [-1, -1, -1, 1, -1, -1, 0, -1]


def test_big_bets_show_a_counter_whose_small_raises_are_hunches():
    """Goes up a little after small cards whatever the count, and far only when the count agrees."""
    counter, ordinary = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        a = table(rng, 10)
        hunch = rng.random(len(a)) < 0.4
        a[:, PLAYED] = 1
        for good, found in ((a[:, TC] >= 1.5, counter), (rng.permutation(a[:, TC] >= 1.5), ordinary)):
            a[:, BET] = 25 * np.where(hunch, np.where(good, 6, 2.5), np.where(good, 2.5, 1))
            found.append(evidence(a)[-1, 0])
    assert np.median(counter) > 3
    # Luck takes about 2 ordinary players in 100 past 4, so one of the twelve may.
    assert np.median(ordinary) < 0.5 and sorted(ordinary)[-2] < 3


def test_bursts_that_start_on_the_count_show_and_others_do_not():
    counter, ordinary = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        a = table(rng, 10)
        counter.append(evidence(bursts(a.copy(), lambda t: a[t, TC] >= 2))[-1, 0])
        ordinary.append(evidence(bursts(a.copy(), lambda t: rng.random() < 0.06))[-1, 0])
    assert np.median(counter) > 3
    assert np.median(ordinary) < 0.5 and max(ordinary) < 4


def test_sitting_down_on_the_count_shows_even_with_a_flat_bet():
    counter, ordinary = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        a = table(rng, 10)
        counter.append(evidence(visits(a.copy(), lambda t: a[t, TC] >= 1.5, lambda t: a[t, TC] < 0.5))[-1, 1])
        ordinary.append(evidence(visits(a.copy(), lambda t: rng.random() < 0.15, lambda t: rng.random() < 0.15))[-1, 1])
    assert np.median(counter) > 3
    assert np.median(ordinary) < 0.5 and max(ordinary) < 4


def test_someone_who_always_plays_gets_nothing_from_coming_and_going():
    a = table(np.random.default_rng(1))
    a[:, PLAYED], a[:, BET] = 1, 50
    assert evidence(a)[:, 1].max() < 1


@pytest.mark.parametrize("n", [1, 20, 60])
def test_later_rounds_never_change_earlier_numbers(n):
    rng = np.random.default_rng(3)
    a = bursts(table(rng), lambda t: rng.random() < 0.1)
    assert np.allclose(evidence(a)[:n], evidence(a[:n]), atol=1e-9)


def test_raising_at_random_is_no_evidence_however_often_it_happens():
    """Any amount from 25 to 400. Such a player raises on a third of the rounds, more often than any counter's rare raises."""
    lucky = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        a = table(rng, 10)
        a[:, PLAYED], a[:, BET] = 1, 25 * rng.integers(1, 17, len(a))
        lucky.append(evidence(a)[:, 0].max())
    assert np.mean(np.array(lucky) > 2) <= 0.1 and max(lucky) < 5


def test_the_rate_of_acting_for_no_reason_is_learned():
    did = np.array([1, -1, 0, 0, 1])
    kept = {}
    first, rest = _now_and_then(did[:2], kept, "x"), _now_and_then(did[2:], kept, "x")
    assert np.allclose(np.r_[first, rest], np.log(np.cumprod([0.5 / 5, 1, 4.5 / 6, 5.5 / 7, 1.5 / 8])))
