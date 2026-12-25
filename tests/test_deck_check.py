"""Checks on the feed itself: impossible decks and a dealer who breaks the rules."""

import random

import numpy as np
import pytest

from countwatch.count import RANKS, TAGS, CountEngine, DeckCheck
from countwatch.detector import Detector
from countwatch.errors import ErrorModel
from countwatch.features import F, features
from countwatch.generate import simulate
from countwatch.monitor import replay
from countwatch.tracker import CHECK, HAND_SLIP, TC, Tracker, run


def feed(c, seed, reads, cards):
    shoe = list(RANKS) * 4 * c.decks
    random.Random(seed).shuffle(shoe)
    c.shuffle()
    for r in shoe[:cards]:
        for seen in reads(r):
            c.see(seen)
        c.recheck()
    return sum(TAGS[RANKS.index(r)] for r in shoe[:cards])


def test_a_good_feed_is_left_alone():
    touched = 0
    for seed in range(200):
        c = CountEngine(6)
        for k in range(3):
            true = feed(c, 1000 * seed + k, lambda r: r, 234)
        touched += c.tags is not TAGS
        assert c.tags is not TAGS or c.running == true
    assert touched <= 2


def test_tens_read_as_sevens_no_longer_push_the_count_up():
    plain = fixed = 0.0
    for seed in range(20):
        c = CountEngine(2)
        for k in range(4):
            true = feed(c, 1000 * seed + k, lambda r: "7" if r == "T" else r, 78)
        plain += abs(TAGS @ np.array(c.tally) - true)
        fixed += abs(c.running - true)
    assert plain / 20 > 5 and fixed / 20 < 2


def test_more_aces_than_the_shoe_holds():
    c = CountEngine(6)
    true = feed(c, 5, lambda r: "AA" if r == "A" else r, 260)
    assert c.tally[0] > 24
    assert abs(c.running - true) < abs(TAGS @ np.array(c.tally) - true) / 2
    x = DeckCheck(6).surplus(np.array(c.tally))
    assert x[0] > 8 and not x[1:].any()


def test_cards_never_seen_are_allowed_for():
    c = CountEngine(6)
    for k in range(6):
        true = feed(c, k, lambda r: "" if r == "K" else r, 234)
    assert abs(c.running - true) < 5 < TAGS @ np.array(c.tally) - true


def dealer(cards, player=("T", "8"), h17=False):
    t = Tracker()
    t.feed({"type": "table_open", "table": "t", "rules": {"decks": 6, "dealer_hits_soft_17": h17}})
    t.feed({"type": "bet", "player": "P1", "spot": 1, "amount": 10})
    t.feed({"type": "deal_start", "round": 1})
    for r in player:
        t.feed({"type": "card", "rank": r, "to": 1})
    for r in cards:
        t.feed({"type": "card", "rank": r, "to": "dealer"})
    t.feed({"type": "round_end"})
    return t.logs["P1"].rows[-1][CHECK]


@pytest.mark.parametrize("cards,kw,expect", [
    ("T7", {}, 0), ("T6", {}, 1), ("T62", {}, 0), ("T72", {}, 1), ("A6", {}, 0), ("A62", {}, 1),
    ("A6", {"h17": True}, 1), ("A62", {"h17": True}, 0), ("T6", {"player": "T6T"}, 0),
    ("T6", {"player": "AK"}, 0), ("T", {}, -1), ("T6", {"player": "T"}, -1)])
def test_dealer_check(cards, kw, expect):
    assert dealer(cards, **kw) == expect


def test_dealer_never_slips_on_a_perfect_feed_and_often_on_a_poor_one():
    good, bad = [], []
    for seed in range(6):
        for errors, out in ((None, good), (ErrorModel(0.05, 0.05), bad)):
            out += [r[CHECK] for r in run(simulate(None, seed, errors=errors, rounds=150)[1]).logs["P1"].rows]
    assert good.count(1) == 0 and good.count(-1) < 0.05 * len(good)
    assert 0.06 < bad.count(1) / len(bad) < 0.16


def test_counter_survives_a_deck_whose_tens_read_as_sevens():
    caught = before = 0
    det = Detector.load()
    for seed in range(10):
        t, events, *_ = simulate("counter_1_8", 40 + seed, rounds=200)
        events = [{**e, "rank": "7"} if e.get("rank") == "T" else e for e in events]
        tracker = run(events)
        log = tracker.logs["P1"]
        caught += det.assess(log, t.rules.decks).alert
        for row, seen in zip(log.rows, (tracker.seen[int(r[6])] for r in log.rows)):
            row[TC] = float(seen @ TAGS)
            row[CHECK] = 0
        before += det.assess(log, t.rules.decks).alert
    assert caught >= 9 > before + 2


def test_mistakes_made_by_the_camera_are_forgiven_but_never_all():
    k, charged, blamed = F["basic_errors"], [], []
    for seed in range(12):
        t, events, *_ = simulate("counter_1_8", seed, rounds=200, errors=ErrorModel(0.05, 0.05))
        log = run(events).logs["P1"]
        charged.append(features(log, t.rules.decks)[0][-1, k])
        for r in log.rows:
            r[CHECK] = 0
        blamed.append(features(log, t.rules.decks)[0][-1, k])
    assert sum(charged) < 0.6 * sum(blamed) and min(charged) > 0


def test_staff_are_told_about_a_poor_feed():
    _, events, *_ = simulate("flat", 9, rounds=200, errors=ErrorModel(0.12, 0.12))
    result = replay(events)
    assert any("Cards are being read badly" in w["text"] for w in result["warnings"])
    assert result["players"]["P1"]["poor_feed"] and not result["players"]["P1"]["enough_evidence"]
    _, events, *_ = simulate("flat", 9, rounds=200)
    result = replay(events)
    assert result["warnings"] == [] and not result["players"]["P1"]["poor_feed"]


def hand(cards, *acts):
    """One round where the dealer is read well and the player holds `cards`, with actions between them."""
    t = Tracker()
    t.feed({"type": "bet", "player": "P1", "spot": 1, "amount": 10})
    t.feed({"type": "deal_start", "round": 1})
    t.feed({"type": "card", "rank": "T", "to": "dealer"})
    for r in cards[:2]:
        t.feed({"type": "card", "rank": r, "to": 1})
    rest = list(cards[2:])
    for act in acts:
        t.feed({"type": "action", "player": "P1", "spot": 1, "hand": 0, "action": act})
        if act != "stand" and rest:
            t.feed({"type": "card", "rank": rest.pop(0), "to": 1})
    t.feed({"type": "card", "rank": "9", "to": "dealer"})
    t.feed({"type": "round_end"})
    return t.logs["P1"].rows[-1][CHECK]


@pytest.mark.parametrize("cards,acts,odd", [
    ("T6", ["stand"], False), ("T65", ["hit", "stand"], False), ("65T", ["double"], False),
    ("T6", ["hit"], True), ("T", ["stand"], True), ("54", ["stand"], True), ("T95", ["hit"], True),
    ("T6T5", ["hit", "hit"], True), ("T6", [], False)])
def test_player_cards_that_do_not_fit_the_play(cards, acts, odd):
    assert (hand(cards, *acts) == HAND_SLIP) == odd


def test_nobody_is_cleared_on_misread_player_cards():
    """The dealer is read well here, so only the player's own cards can show the fault."""
    rng = random.Random(0)
    _, events, *_ = simulate("counter_1_8", 21, rounds=200, companions=0)
    events = [{**e, "rank": rng.choice(RANKS)} if e["type"] == "card" and e["to"] == 1 and rng.random() < 0.25 else e
              for e in events]
    result = replay(events)["players"]["P1"]
    assert result["poor_feed"] and not result["enough_evidence"]


def test_a_wrong_number_of_decks_clears_nobody():
    _, events, *_ = simulate("flat", 5, rounds=300, preset="vegas_6d_s17")
    events[0] = {**events[0], "rules": {**events[0]["rules"], "decks": 3}}
    result = replay(events)
    assert "number of decks" in result["warnings"][0]["text"]
    assert result["players"]["P1"]["poor_feed"] and not result["players"]["P1"]["enough_evidence"]
