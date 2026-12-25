"""End to end: events in, scores, warnings and wording out."""

import random

import numpy as np
import pytest

from countwatch.detector import ALERT_LINE, FADED_NOTE, HUNCH_NOTE, Detector
from countwatch.events import read_jsonl
from countwatch.features import NAMES
from countwatch.monitor import LiveMonitor, replay
from countwatch.players import make_player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.tracker import run

RULES = PRESETS["vegas_6d_s17"]


def table(*kinds, seed=5, rounds=200, rules=RULES):
    rng = random.Random(seed)
    return Table(rules, [Seat(f"P{i + 1}", make_player(k, rng, rules)) for i, k in enumerate(kinds)], rng).run(rounds)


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
    if flagged < 5:             # a share of three or four people says nothing
        pytest.skip("too few flagged to judge")
    assert noted / flagged >= 0.4


def test_an_alert_that_fades_says_so():
    """Same evidence at the alert, then an explanation by recent cards: the alert stays on record, with a note."""
    det, events = Detector.load(), table("counter_1_8", "flat", rounds=150)
    log = run(events).logs["P1"]
    a = det.assess(log, 6)
    assert a.alert and a.scores[-1] >= ALERT_LINE and FADED_NOTE not in a.reasons
    det.score = lambda X, whole=det.score: np.where(np.arange(len(X)) < len(X) - 5, whole(X), 10.0)
    b = det.assess(log, 6)
    assert b.alert and FADED_NOTE in b.reasons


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


def deep_shoes(only, **rules):
    """Two shoes dealt to about 90%, read by a table that thinks 60% is the shuffle point."""
    events = table("counter_1_12", "flat", rounds=110, rules=RULES.with_(penetration=.9))
    events = events[:[i for i, e in enumerate(events) if e["type"] == "shuffle"][2]]
    return [{**e, "rules": {**e["rules"], "penetration": .6, **rules}} if e["type"] == "table_open"
            else {**e, "only": True} if only and e["type"] == "shuffle" else e for e in events]


def test_rounds_beyond_the_shuffle_point_are_counted_out_loud():
    result = replay(deep_shoes(False))
    lost = sum(not r["scored"] for r in result["rounds"])
    assert lost > 5
    assert result["left_out"].startswith(f"{lost} of {len(result['rounds'])} rounds are left out")
    share = float(result["left_out"].split("--dealt ")[1].split(")")[0])
    assert .85 <= share <= .95
    again = replay(deep_shoes(False, penetration=share))        # the value it names does put it right
    assert all(r["scored"] for r in again["rounds"]) and again["left_out"] == ""


def test_rounds_are_scored_when_no_shuffle_can_have_been_missed():
    known, right = replay(deep_shoes(True)), replay(deep_shoes(False, penetration=.9))
    assert all(r["scored"] for r in known["rounds"]) and not known["warnings"]
    assert known["players"]["P1"]["score"] == right["players"]["P1"]["score"]
    assert "scored all the same" in known["left_out"]


def test_no_shoe_holds_more_cards_than_its_decks():
    result = replay(deep_shoes(True, decks=4))
    assert not all(r["scored"] for r in result["rounds"])
    assert "number of decks" in result["left_out"] and "number of decks" in result["warnings"][0]["text"]


def unread_after(events, player, hands):
    """The same recording, but from the player's hand number `hands` on, the bet is seen and can't be read."""
    seen, late = 0, False
    for e in events:
        if e["type"] == "bet" and e["player"] == player:
            seen += 1
            late = seen > hands
            if late:
                continue
        if e["type"] == "deal_start" and late:
            e = {**e, "unread": [player]}
        yield e


def test_a_player_whose_bets_were_mostly_unread_is_not_cleared():
    events = table("flat", "flat", rounds=30)
    a = replay(unread_after(events, "P1", 4))["players"]
    assert a["P1"]["hands"] == 4 and len(a["P1"]["unread"]) == 26 and a["P1"]["poor_feed"] and not a["P1"]["enough_evidence"]
    assert a["P2"]["unread"] == [] and not a["P2"]["poor_feed"]
    none = replay(unread_after(events, "P1", 0))["players"]["P1"]          # never judged at all, but still listed
    assert none["hands"] == 0 and len(none["unread"]) == 30 and none["poor_feed"]
    assert not replay(unread_after(events, "P1", 20))["players"]["P1"]["poor_feed"]


def test_unread_bets_do_not_hide_an_alert():
    events = table("counter_1_8", "flat", rounds=400)
    a = replay(unread_after(events, "P1", 150))["players"]["P1"]
    assert a["alert"] and a["poor_feed"]


def hide_bets(events, player, hidden):
    """The same recording, but bets of `player` for which `hidden(amount)` is true are seen and can't be read."""
    late = False
    for e in events:
        if e["type"] == "bet" and e["player"] == player:
            late = hidden(e["amount"])
            if late:
                continue
        if e["type"] == "deal_start" and late:
            e = {**e, "unread": [player]}
        yield e


def test_a_counter_whose_big_bets_cannot_be_read_is_not_cleared():
    judged = cleared = 0
    for seed in range(12):
        events = table("counter_1_8", "flat", seed=seed, rounds=300)
        low = min(e["amount"] for e in events if e["type"] == "bet" and e["player"] == "P1")
        p = replay(hide_bets(events, "P1", lambda x: x >= 2 * low))["players"]
        judged += p["P1"]["big_unread"] and p["P1"]["poor_feed"]
        cleared += not p["P1"]["alert"] and p["P1"]["enough_evidence"]
        assert not p["P2"]["big_unread"] and p["P2"]["enough_evidence"]
    assert judged >= 10 and cleared <= 1


def unsure(events, player, which):
    """The same recording, but bets of `player` for which `which(amount)` is true are only the likeliest amount."""
    return [{**e, "unsure": True} if e["type"] == "bet" and e["player"] == player and which(e["amount"]) else e for e in events]


def test_an_unsure_bet_counts_for_the_score_but_clears_nobody():
    flat, counter = table("flat", "flat", rounds=300), table("counter_1_8", "flat", rounds=400)
    plain, guessed = replay(counter)["players"]["P1"], replay(unsure(counter, "P1", lambda x: True))["players"]["P1"]
    assert guessed["scores"] == plain["scores"] and guessed["alert_hand"] == plain["alert_hand"] and plain["alert"]
    assert len(guessed["unsure"]) == guessed["hands"] and guessed["unread"] == []
    assert replay(flat)["players"]["P1"]["enough_evidence"]
    p = replay(unsure(flat, "P1", lambda x: True))["players"]
    assert p["P1"]["poor_feed"] and not p["P1"]["enough_evidence"] and p["P2"]["enough_evidence"]


def test_guesses_alone_never_name_a_player_and_some_only_keep_the_note_back():
    named = 0
    for seed in range(6):
        events = table("counter_1_8", "flat", seed=seed, rounds=300)
        low = min(e["amount"] for e in events if e["type"] == "bet" and e["player"] == "P1")
        named += "counting and beating the house" in replay(events)["players"]["P1"]["flags"]
        p = replay(unsure(events, "P1", lambda x: True))["players"]["P1"]
        assert not {"counting and beating the house", "counting but not beating the house"} & set(p["flags"]) and p["full_hand"] is None
        assert "counting but not beating the house" not in replay(unsure(events, "P1", lambda x: x == low))["players"]["P1"]["flags"]
    assert named >= 3


def test_bets_missed_by_chance_still_let_a_player_be_cleared():
    cleared = 0
    for seed in range(12):
        chance = random.Random(seed)
        p = replay(hide_bets(table("flat", "flat", seed=seed, rounds=300), "P1", lambda x: chance.random() < 0.3))["players"]["P1"]
        cleared += p["enough_evidence"]
    assert cleared >= 10


def test_reasons_in_words_name_the_big_bets(tmp_path, capsys):
    from countwatch.__main__ import main
    from countwatch.events import write_jsonl
    for seed in range(12):
        events = table("counter_1_8", "flat", seed=seed, rounds=300)
        low = min(e["amount"] for e in events if e["type"] == "bet" and e["player"] == "P1")
        hidden = list(hide_bets(events, "P1", lambda x: x >= 2 * low))
        p = replay(hidden)["players"]["P1"]
        if p["big_unread"] and p["score"] < 50 and not p["second_hand"] and not p["alert"]:
            break
    else:
        pytest.skip("none of them stayed below the watch line")
    write_jsonl(hidden, tmp_path / "s.jsonl")
    main(["score", str(tmp_path / "s.jsonl")])
    assert "cannot judge, the big bets often could not be read" in capsys.readouterr().out


def test_no_number_is_printed_for_a_player_who_cannot_be_judged(tmp_path, capsys):
    from countwatch.__main__ import main
    from countwatch.events import write_jsonl
    write_jsonl(hide_bets(table("flat", "flat", rounds=60), "P1", lambda x: True), tmp_path / "s.jsonl")
    main(["score", str(tmp_path / "s.jsonl")])
    said = capsys.readouterr().out
    assert "P1: no score (alert line 80), judged on 0 of 60 hands" in said and "P2: score " in said
    main(["trial", str(tmp_path / "s.jsonl"), "--truth", "P1=counter,P2=ordinary", "--file", str(tmp_path / "r.json")])
    said = capsys.readouterr().out
    assert "counter: could not be judged after 60 hands, no alert" in said and "still counts as a miss" in said and "Counters caught: 0 of 1" in said
    main(["case", str(tmp_path / "c.json"), str(tmp_path / "s.jsonl"), "--who", "P1=anna,P2=ben"])
    said = capsys.readouterr().out
    assert "nothing is added for P1. None of 60 bets could be read" in said and "added a visit for ben" in said


def test_live_printouts_mention_a_player_whose_bet_was_unread(capsys):
    from types import SimpleNamespace
    from contextlib import nullcontext
    from countwatch.monitor import seen_betting
    run_ = pytest.importorskip("countwatch.camera.run")
    from countwatch.manual import ManualTable
    t = ManualTable(events=list(hide_bets(table("flat", "flat", rounds=30), "P1", lambda x: True)))
    seen = seen_betting(t.tracker)
    assert seen["P1"] is None and seen["P2"] > 0
    run_.report(SimpleNamespace(table=t, lock=nullcontext(), detector=Detector.load()), 1.0, set())
    said = capsys.readouterr().out
    assert "P1 bet unread at true count" in said and "no score, cannot judge" in said and "P2 bet " in said
