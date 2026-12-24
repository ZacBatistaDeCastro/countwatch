"""The score must stay simple enough to work out by hand."""

import json

import numpy as np
import pytest

from countwatch.detector import ALERT_LINE, EVIDENCE, MODEL_PATH, WATCH_LINE, Detector
from countwatch.features import NAMES

DET = Detector.load()


def hand(watched=100, **values):
    x = np.zeros((1, len(NAMES)))
    for name, value in {"log_hands": np.log(watched), "log_watched": np.log(watched), **values}.items():
        x[0, NAMES.index(name)] = value
    return x


def test_score_is_the_weighted_sum_in_the_file():
    w = json.loads(MODEL_PATH.read_text())["weights"]
    x = hand(z_bets=2, z_money=1.5, z_presence=1, insurance_llr=0.5, plays_llr=1, basic_errors=0.02)
    by_hand = 2 * w["bets"] + 1.5 * w["money"] + w["presence"] + 1.5 * w["decisions"] + 0.2 * w["mistakes"]
    assert DET.logit(x)[0] == pytest.approx(by_hand)      # at 100 rounds the allowance is zero
    assert DET.logit(hand(watched=50, z_bets=2))[0] < DET.logit(hand(z_bets=2))[0]


def test_every_kind_of_evidence_points_the_right_way():
    w = dict(zip(EVIDENCE, DET.weights))
    assert w.pop("mistakes") < 0 and all(v > 0 for v in w.values())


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
