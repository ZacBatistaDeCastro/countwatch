"""The score must stay simple enough to work out by hand."""

import json

import numpy as np
import pytest

from countwatch.detector import ALERT_LINE, EVIDENCE, MODEL_PATH, WATCH_LINE, Detector, disagreement, evidence, hunch_doubt, maybe_hunch
from countwatch.features import NAMES
from countwatch.tracker import PLAYED

DET = Detector.load()


def hand(watched=100, **values):
    x = np.zeros((1, len(NAMES)))
    for name, value in {"log_hands": np.log(watched), "log_watched": np.log(watched), **values}.items():
        x[0, NAMES.index(name)] = value
    return x


def test_score_is_the_weighted_sum_in_the_file():
    w = json.loads(MODEL_PATH.read_text())["weights"]
    x = hand(z_bets=2, z_bets_lingering=1, z_money=1.5, z_money_older=1.7, z_presence=1, insurance_llr=0.5, plays_llr=1, basic_errors=0.02)
    by_hand = 2 * w["bets"] + 1.5 * w["money"] + w["presence"] + 1.5 * w["decisions"] + 0.2 * w["mistakes"]
    assert DET.logit(x)[0] == pytest.approx(by_hand)      # at 100 rounds the allowance is zero
    assert DET.logit(hand(watched=50, z_bets=2))[0] < DET.logit(hand(z_bets=2))[0]


def test_every_kind_of_evidence_points_the_right_way():
    w = dict(zip(EVIDENCE, DET.weights))
    assert w.pop("mistakes") < 0 and all(v > 0 for v in w.values())


def test_money_that_recent_cards_explain_does_not_count():
    assert DET.logit(hand(z_money=3, z_money_older=0.5))[0] == DET.logit(hand(z_money=0.5, z_money_older=0.5))[0]


def test_bets_that_a_lingering_hunch_explains_do_not_count():
    score = lambda **v: DET.logit(hand(**v))[0]
    assert score(z_bets=4, z_bets_lingering=0) == score(z_bets=1.25, z_bets_lingering=0)
    assert score(z_bets=4, z_bets_lingering=3) == score(z_bets=4, z_bets_lingering=9)      # small losses are ignored


def test_a_lingering_hunch_goes_up_in_steps_and_all_the_way_down():
    from countwatch.features import _lingering
    count = np.array([0, 5, 10, 10, 10, 10, 5, 0, 8, 8], float)
    small, large = _lingering(count, np.array([0] * 8 + [1] * 2)).T
    assert list(small[:6]) == [0, 1, 2, 3, 3, 3] and list(small[6:8]) == [1.5, 0]      # stays up a while, the slow memory longest
    assert (large <= small).all() and (small[8:] == 0).all()                              # a new shoe starts over


def test_a_hunch_lowers_the_score_and_adds_a_caution():
    same = dict(z_bets=3, over_chance=2, over_habit=2)
    assert DET.logit(hand(**same, over_hunch=-3))[0] < DET.logit(hand(**same, over_hunch=-1))[0] < DET.logit(hand(**same, over_hunch=1))[0]
    assert maybe_hunch(hand(over_hunch=-1)[0]) and not maybe_hunch(hand(over_hunch=1)[0])


def test_what_recent_cards_cannot_explain_clears_a_hunch():
    """A counter who bets like a hunch player still follows older cards with some bets, or the count with some plays."""
    recent = EVIDENCE.index("recent")
    held = lambda **v: evidence(hand(over_hunch=-15, **v))[0, recent]
    assert held() == -4 and held(z_bets_older=1.5) == -4 and held(insurance_llr=1) == -4
    assert held(z_bets_older=3) == held(insurance_llr=2, plays_llr=1) == 0
    assert -4 < held(z_bets_older=2) < held(z_bets_older=2.5) < 0
    assert held(insurance_llr=-6, z_bets_older=1) == -4          # plays against the count never make a hunch worse


def test_a_counter_who_bets_like_a_hunch_player_is_told_apart():
    """Same shoes, same feeling for the last few rounds. The counter goes high only when the whole shoe agrees."""
    from dataclasses import replace

    from countwatch import generate
    from countwatch.features import _recent_cards, features
    from countwatch.tracker import BET, SHOE, TC, run
    doubt = {"hunch": [], "counter": []}
    for seed in range(6):
        table, events, *_ = generate.simulate("flat", seed, rounds=150)
        log = run(events).logs["P1"]
        rows = np.array(log.rows, float)
        feeling = (_recent_cards(rows[:, TC], rows[:, SHOE])[:, 0] / 1.5).clip(0, 1)
        good = ((rows[:, TC] - 1) / 2.5).clip(0, 1)
        for who, bet in (("hunch", 1 + 7 * feeling), ("counter", 1 + 1.5 * feeling + 9 * good * (0.35 + 0.65 * feeling))):
            rows[:, BET] = 10 * np.round(bet)
            X, _ = features(replace(log, rows=rows.tolist(), decisions=[]), table.rules.decks)
            doubt[who].append(hunch_doubt(X[-1:])[0])
    assert np.mean(doubt["hunch"]) > 0.8 and np.mean(doubt["counter"]) < 0.4, doubt


def test_disagreement_splits_the_rounds():
    """Count +3 built up long ago, then a poor round; and count 0 that has just jumped up from -3."""
    row = lambda tc, bet, shoe: [1, bet, tc, 0, shoe, 1, 0, 1, 0]
    rows = np.array([row(0, 10, 0), row(4, 10, 0), row(3.5, 10, 0), row(3, 10, 0), row(2, 80, 0), row(0, 10, 1), row(-3, 10, 1), row(0, 20, 1)], float)
    shoe, lately = disagreement(rows)
    assert 80 in shoe and list(lately) == [20]


def test_joining_and_leaving_needs_the_right_moments():
    """Being there in the good rounds is only evidence while the moments of sitting down and leaving agree."""
    from countwatch.detector import reasons
    away, lucky, follows = hand(), hand(z_presence=3, comes_and_goes=-0.5), hand(z_presence=3, comes_and_goes=0.5)
    assert DET.logit(lucky)[0] == pytest.approx(DET.logit(away)[0])
    assert DET.logit(follows)[0] > DET.logit(away)[0]
    assert DET.logit(hand(z_presence=-1, comes_and_goes=-0.5))[0] < DET.logit(away)[0]      # it still counts against
    rows = np.ones((20, 9))
    rows[::2, PLAYED] = 0
    said = [any("stays out when it is bad" in r for r in reasons(x[0], rows)) for x in (lucky, follows)]
    assert said == [False, True]



def test_no_single_chance_match_is_enough():
    """Two standard deviations on everything about bets is not an alert."""
    assert DET.score(hand(z_bets=2, basic_errors=0.03))[0] < ALERT_LINE


def test_no_reasons_beside_a_low_score():
    import random
    from countwatch.players import make_player
    from countwatch.rules import PRESETS
    from countwatch.sim import Seat, Table
    from countwatch.tracker import run
    quiet = 0
    for seed in range(40):
        rng = random.Random(seed)
        table = Table(PRESETS["vegas_6d_s17"], [Seat("P1", make_player("random", rng, PRESETS["vegas_6d_s17"]))], rng)
        a = DET.assess(run(table.run(60)).logs["P1"], 6)
        if max(a.scores) < WATCH_LINE:
            quiet += 1
            assert a.reasons == []
    assert quiet > 30
