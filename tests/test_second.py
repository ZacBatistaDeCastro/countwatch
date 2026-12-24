import numpy as np

from countwatch.detector import ALERT_LINE, SECOND_NOTE, WATCH_LINE, Detector
from countwatch.features import features
from countwatch.generate import simulate
from countwatch.manual import state_word
from countwatch.monitor import LiveMonitor
from countwatch.second import inputs
from countwatch.tracker import run

DET = Detector.load()


def session(kind, seed, rounds=100):
    table, events, _, _ = simulate(kind, seed, rounds=rounds)
    return table.rules.decks, events, run(events).logs["P1"]


def test_marks_counters_the_score_misses_but_never_alerts():
    seen = [DET.assess(log, decks) for decks, _, log in (session("full_cover", 600 + i) for i in range(30))]
    extra = [a for a in seen if a.second_hand and max(a.scores) < ALERT_LINE]
    assert extra
    for a in extra:
        assert not a.alert and a.alert_hand is None and SECOND_NOTE in a.reasons
        assert state_word(a, DET.min_hands) == "watch"


def test_never_looks_ahead():
    decks, _, log = session("counter_cover", 700)
    X, idx = features(log, decks)
    whole = DET.second.forward(inputs(log.rows, X, idx, decks))
    cut = 60
    part = DET.second.forward(inputs(log.rows[:cut], X[idx < cut], idx[idx < cut], decks))
    np.testing.assert_allclose(whole[:cut], part, atol=1e-5)


def test_speaks_only_when_the_score_is_worth_watching():
    spoke = 0
    for seed in range(800, 806):
        decks, _, log = session("counter_1_12", seed)
        X, idx = features(log, decks)
        said = DET.second_opinion(log.rows, X, idx, decks)
        assert (DET.score(X)[said] >= WATCH_LINE).all()
        spoke += said.any()
    assert spoke >= 4


def test_live_alerts_come_from_the_score_alone():
    for seed in (601, 609):
        decks, events, log = session("full_cover", seed)
        live = LiveMonitor()
        raised = [a.hands for e in events for a in live.feed(e) if a.player == "P1"]
        assert raised == [k + 1 for k in np.flatnonzero(DET.score(features(log, decks)[0]) >= ALERT_LINE)[:1]]
