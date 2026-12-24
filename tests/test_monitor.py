"""End to end: events in, scores, warnings and wording out."""

import random

import numpy as np
import pytest

from countwatch.detector import ALERT_LINE, HUNCH_NOTE, Detector
from countwatch.events import read_jsonl
from countwatch.features import NAMES
from countwatch.monitor import LiveMonitor, replay
from countwatch.players import make_player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table

RULES = PRESETS["vegas_6d_s17"]


def table(*kinds, seed=5, rounds=200):
    rng = random.Random(seed)
    return Table(RULES, [Seat(f"P{i + 1}", make_player(k, rng, RULES)) for i, k in enumerate(kinds)], rng).run(rounds)


def test_sample_counter_is_flagged_and_company_is_not():
    result = replay(read_jsonl("data/samples/counter_1_8.jsonl"))
    assert [p for p, v in result["players"].items() if v["alert"]] == ["P1"]
    assert "times as much when the cards favour" in result["players"]["P1"]["reasons"][0]
    assert not any(v["alert"] for v in replay(read_jsonl("data/samples/ordinary_table.jsonl"))["players"].values())


def test_live_and_replay_agree():
    events = table("counter_1_12", "martingale", rounds=120)
    live, alerts = LiveMonitor(), []
    for e in events:
        alerts += live.feed(e)
    result = replay(events)["players"]
    for p, a in live.latest.items():
        assert a.scores == result[p]["scores"]
    assert {a.player for a in alerts} == {p for p, v in result.items() if v["alert"]}


def test_no_alert_before_the_minimum():
    det = Detector.load()
    x = np.zeros((1, len(NAMES)))
    x[0, :3] = 9
    x[0, NAMES.index("log_hands")] = x[0, NAMES.index("log_watched")] = np.log(det.min_hands - 1)
    assert det.score(x)[0] < ALERT_LINE
    x[0, NAMES.index("log_watched")] = np.log(det.min_hands)
    assert det.score(x)[0] >= ALERT_LINE


def test_short_session_is_not_reported_as_enough():
    assert not replay(table("flat", rounds=30))["players"]["P1"]["enough_evidence"]
    assert replay(table("flat", rounds=300))["players"]["P1"]["enough_evidence"]


def test_missed_shuffle_is_reported_once_per_shoe():
    events = table("flat", "flat", "flat", rounds=60)
    assert replay(events)["warnings"] == []
    shuffles = [i for i, e in enumerate(events) if e["type"] == "shuffle"]
    del events[shuffles[1]]
    result = replay(events)
    assert len(result["warnings"]) == 1
    # Rounds after the cut card are shown but no longer scored.
    assert result["players"]["P1"]["hands"] < len(result["rounds"])


def test_recent_card_hunches_often_carry_a_caution():
    noted = flagged = 0
    for seed in range(60):
        p = replay(table("card_memory", "flat", seed=seed, rounds=250))["players"]["P1"]
        flagged += p["alert"]
        noted += p["alert"] and HUNCH_NOTE in p["reasons"]
    if flagged < 3:
        pytest.skip("too few flagged to judge")
    assert noted / flagged >= 0.4


@pytest.mark.parametrize("lost", ["deal_start", "round_end"])
def test_missing_round_markers_are_repaired_and_reported(lost):
    events = table("counter_1_8", "flat", rounds=80)
    whole = replay(events)["players"]["P1"]
    broken = replay([e for e in events if e["type"] != lost])
    assert len(broken["warnings"]) >= 1
    assert abs(broken["players"]["P1"]["hands"] - whole["hands"]) <= 12
    assert broken["players"]["P1"]["score"] == pytest.approx(whole["score"], abs=15)


def test_restarted_feed_keeps_earlier_alerts():
    live = LiveMonitor()
    for e in read_jsonl("data/samples/counter_1_8.jsonl"):
        live.feed(e)
    assert "P1" in live.alerted
    live.feed({"type": "table_open", "rules": RULES.to_dict()})
    assert [a.player for a in live.past_alerts] == ["P1"]


@pytest.mark.parametrize("bad", [
    {"type": "bet", "player": "A", "spot": 1, "amount": float("inf")},
    {"type": "bet", "player": "A", "spot": 1, "amount": float("nan")},
    {"type": "card", "to": 1, "rank": "5", "confidence": 1.5},
    {"type": "card", "to": 1, "probs": {"5": -0.2, "K": 0.4}},
])
def test_impossible_readings_are_refused(bad):
    from countwatch.events import validate
    with pytest.raises(ValueError):
        validate(bad)
