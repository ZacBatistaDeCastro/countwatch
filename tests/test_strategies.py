"""The search for a money-making strategy behind the bets."""

import numpy as np
import pytest

from countwatch import generate
from countwatch.features import PHANTOMS as COLUMNS
from countwatch.features import F, features, phantom_counts
from countwatch.strategies import PHANTOMS, load_bank, strategy_evidence
from countwatch.tracker import BET, DEPTH, SHOE, SPOTS, TC, PlayerLog, run


def session(kind, seed, rounds=120):
    table, events, _, _ = generate.simulate(kind, seed, rounds=rounds)
    return run(events).logs["P1"], table.rules.decks


def evidence(log, decks):
    rows = np.asarray(log.rows, float)
    return strategy_evidence(log, decks, phantom_counts(rows[:, DEPTH], rows[:, SHOE], decks)[:, :PHANTOMS])


def cut(log, n):
    return PlayerLog(log.player, log.rows[:n], [d for d in log.decisions if d.row < n], [c for c in log.choices if c[0] < n])


def test_strategies_are_probabilities():
    bank = load_bank()
    assert np.allclose(bank.blur.sum(axis=1), 1, atol=1e-4)
    for chance in (bank.two, bank.go):
        assert (chance > 0).all() and (chance < 1).all()
    assert (np.diff(bank.ramp, axis=0) >= -1e-6).all()      # nobody bets less on a better count


@pytest.mark.parametrize("kind,seed", [("counter_cover", 91_000_001), ("counter_1_8", 91_000_002), (None, 91_000_003)])
def test_later_rounds_never_change_earlier_numbers(kind, seed):
    log, decks = session(kind, seed)
    whole = evidence(log, decks)
    for n in (15, 40, 77):
        assert np.allclose(whole[:n], evidence(cut(log, n), decks), atol=1e-9)


def test_bets_on_another_count_are_not_explained():
    """The same bets, scored against the real count and against a shoe that was never dealt."""
    real, fake = [], []
    for seed in range(91_000_010, 91_000_022):
        log, decks = session("counter_1_8", seed, 150)
        X, _ = features(log, decks)
        real.append(X[-1, F["strategy"]])
        rows = np.asarray(log.rows, float)
        other = phantom_counts(rows[:, DEPTH], rows[:, SHOE], decks)[:, COLUMNS - 1]
        rows[:, TC] = other
        fake.append(evidence(PlayerLog(log.player, rows.tolist(), [], log.choices), decks)[-1, 0])
    assert np.median(real) > 3
    assert np.median(fake) < 1


def test_flat_bettor_has_no_strategy():
    log, decks = session("counter_1_8", 91_000_030)
    rows = np.asarray(log.rows, float)
    rows[:, BET], rows[:, SPOTS] = np.where(rows[:, BET] > 0, 25, 0), np.where(rows[:, SPOTS] > 0, 1, 0)
    e = evidence(PlayerLog(log.player, rows.tolist(), [], log.choices), decks)[-1]
    assert e[1:].min() < 1


def test_random_bets_within_a_range_are_a_habit():
    """Many different amounts, no repeats to learn from: still the player's own way of betting."""
    rng = np.random.default_rng(4)
    counter, random = [], []
    for seed in range(91_000_040, 91_000_046):
        log, decks = session("counter_1_8", seed, 120)
        counter.append(evidence(log, decks)[-1, 2])
        rows = np.asarray(log.rows, float)
        played = rows[:, BET] > 0
        rows[played, BET] = 5 * np.round(rng.uniform(25, 100, played.sum()) / 5)
        rows[:, SPOTS] = played
        random.append(evidence(PlayerLog(log.player, rows.tolist(), [], log.choices), decks)[-1, 2])
    assert np.median(counter) > 5
    assert max(random) < -5
