"""Tracker: money, timing of the count, rows for rounds sat out, bad input."""


import numpy as np
import pytest

from countwatch.count import HI_LO, RANK_INDEX
from countwatch.features import features
from countwatch.generate import simulate
from countwatch.players import ALL_KINDS
from countwatch.rules import PRESETS, Rules
from countwatch.tracker import BET, DEPTH, OUTCOME, PLAYED, ROUND, SHOE, SPOTS, TC, Tracker, run

RULES = Rules()


def cards(text, to):
    return [{"type": "card", "rank": r, "to": to} for r in text]


def hand(player_cards, dealer, amount=100, before=(), after=(), rules=RULES):
    """One player, one round, dealt in table order."""
    p, d = player_cards, dealer
    ev = [{"type": "table_open", "rules": rules.to_dict()}, {"type": "shuffle"},
          {"type": "bet", "player": "A", "spot": 1, "amount": amount}, {"type": "deal_start", "round": 0}]
    ev += cards(p[0], 1) + cards(d[0], "dealer") + cards(p[1], 1) + list(before) + list(after)
    return ev + cards(d[1:], "dealer") + [{"type": "round_end"}]


def act(name, h=0):
    return {"type": "action", "player": "A", "spot": 1, "hand": h, "action": name}


def net(events):
    t = run(events, strict=True)
    row = t.logs["A"].rows[-1]
    return row[OUTCOME] * row[BET]


@pytest.mark.parametrize("preset", PRESETS)
def test_money_matches_the_simulator_round_by_round(preset):
    for i, kind in enumerate(ALL_KINDS):
        if kind in ("back_counter", "team_big_player") and preset == "favourable_1d":
            continue        # rarely gets to play; covered by the other presets
        table, events, _, _ = simulate(kind, 40 + i, preset=preset, rounds=80, companions=3)
        t = run(events, strict=True)
        for s in table.seats:
            rows = t.logs[s.player_id].rows if s.player_id in t.logs else []
            assert sum(r[BET] for r in rows) == s.wagered
            assert sum(r[BET] * r[OUTCOME] for r in rows) == pytest.approx(s.net)
            assert sum(r[PLAYED] for r in rows) == s.rounds_played


@pytest.mark.parametrize("mine,dealer,after,expect", [
    ("AK", "9T", (), 150), ("AK", "AT", (), 0), ("AK", "TA", (), 0), ("TT", "AK", (), -100),
    ("TT", "9T", (act("stand"),), 100), ("T9", "9T", (act("stand"),), 0), ("T8", "9T", (act("stand"),), -100),
    ("T8", "6TT", (act("stand"),), 100), ("T6", "6TT", (act("hit"), *cards("T", 1)), -100),
    ("65", "6T4", (act("double"), *cards("T", 1)), 200), ("65", "6T5", (act("double"), *cards("2", 1)), -200),
    ("T6", "TT", (act("surrender"),), -50),
    ("55A", "TT", (act("hit"), *cards("A", 1), act("stand")), 100),        # three-card 21 pays even money
])
def test_settlement(mine, dealer, after, expect):
    assert net(hand(mine[:2], dealer, after=after)) == pytest.approx(expect)


def test_split_hands_settle_separately():
    # 8 8 against 6: first hand 8 T stands, second 8 3 doubles for 21. Dealer 6 T 3 = 19.
    after = [act("split"), *cards("T", 1), act("stand"), {**cards("3", 1)[0], "hand": 1}, act("double", 1),
             {**cards("T", 1)[0], "hand": 1}]
    assert net(hand("88", "6T3", after=after)) == -100 + 200
    # Split aces with a ten make 21, not a blackjack.
    after = [act("split"), *cards("T", 1), {**cards("5", 1)[0], "hand": 1}]
    assert net(hand("AA", "6T3", after=after)) == 100 - 100


def test_insurance():
    ins = ({"type": "insurance", "player": "A", "spot": 1},)
    assert net(hand("T9", "AK", before=ins)) == 0
    assert net(hand("T9", "A8", before=ins, after=(act("stand"),))) == -50
    assert net(hand("AK", "AK", before=ins)) == 100


@pytest.mark.parametrize("seed", range(4))
def test_count_before_the_deal_excludes_the_round(seed):
    """Recount every row from the raw events, stopping at deal_start."""
    table, events, _, _ = simulate(None, seed, companions=3, rounds=150)
    running = read = 0
    expect = {}
    for e in events:
        if e["type"] == "shuffle":
            running = read = 0
        elif e["type"] == "card":
            running += HI_LO[RANK_INDEX[e["rank"]]]
            read += 1
        elif e["type"] == "deal_start":
            expect[e["round"]] = (running / max(table.rules.decks - read / 52, 0.25), read)
    for log in run(events).logs.values():
        for r in log.rows:
            assert (r[TC], r[DEPTH]) == pytest.approx(expect[r[ROUND]])


def test_back_counting_rows():
    """Rounds dealt before the first bet in a shoe, and after leaving, are recorded as not played."""
    def rnd(n, players):
        bets = [{"type": "bet", "player": p, "spot": s, "amount": 10} for p, s in players]
        body = [c for _, s in players for c in cards("T9", s)]
        return bets + [{"type": "deal_start", "round": n}] + body + cards("TT", "dealer") + [{"type": "round_end"}]

    B, W = ("B", 1), ("W", 2)
    ev = ([{"type": "shuffle"}] + rnd(0, [B]) + rnd(1, [B]) + rnd(2, [B, W]) + rnd(3, [B])
          + [{"type": "shuffle"}] + rnd(4, [B]) + [{"type": "shuffle"}] + rnd(5, [W]))
    logs = run(ev, RULES).logs
    # W: two rounds watched, one played, one sat out; the shoe he never bet in leaves no rows.
    assert [(r[PLAYED], r[ROUND], r[SHOE]) for r in logs["W"].rows] == [
        (0, 0, 1), (0, 1, 1), (1, 2, 1), (0, 3, 1), (1, 5, 3)]
    assert [r[ROUND] for r in logs["B"].rows] == [0, 1, 2, 3, 4]
    assert [r[DEPTH] for r in logs["W"].rows] == [0, 4, 8, 14, 0]


def test_two_spots_are_one_row():
    ev = [{"type": "shuffle"}] + [{"type": "bet", "player": "A", "spot": s, "amount": 50} for s in (1, 5)]
    ev += [{"type": "deal_start", "round": 0}] + cards("TT", 1) + cards("T7", 5) + cards("T9", "dealer")
    row, = run(ev + [{"type": "round_end"}], RULES).logs["A"].rows
    assert (row[BET], row[SPOTS], row[OUTCOME]) == (100, 2, 0)


@pytest.mark.parametrize("kind,seed", [("counter_1_8", 1), ("back_counter", 4), ("tilter", 3), ("counter_cover", 6),
                                       ("martingale", 7), ("team_big_player", 14)])
def test_features_do_not_look_ahead(kind, seed):
    """Features for a round are the same whether or not later rounds are in the stream."""
    table, events, _, _ = simulate(kind, seed, companions=3, rounds=120)
    decks = table.rules.decks
    full = {p: features(log, decks) for p, log in run(events).logs.items()}
    ends = [i for i, e in enumerate(events) if e["type"] == "round_end"]
    for cut in ends[3::17]:
        # Cut straight after a round, and also part way into the next one.
        for stop in (cut + 1, cut + 9):
            for p, log in run(events[:stop]).logs.items():
                X, idx = features(log, decks)
                assert np.array_equal(idx, full[p][1][:len(idx)])
                np.testing.assert_allclose(X, full[p][0][:len(X)], rtol=1e-6, atol=1e-6)


# -- input a camera or a tired operator could produce ------------------------
def test_unknown_things_are_rejected_when_strict():
    t = Tracker(RULES)
    for bad in ({"type": "nonsense"}, {}, {"type": "bet", "player": "A", "spot": 1, "amount": 0},
                {"type": "card", "rank": "1", "to": 1}, {"type": "card", "rank": "5", "to": "floor"},
                {"type": "action", "player": "A", "spot": 1, "action": "fold"}, {"type": "bet", "player": "A"}):
        with pytest.raises(ValueError):
            t.feed(bad)


def test_out_of_order_events_do_not_crash():
    t = Tracker(RULES)
    assert t.feed(act("hit")) is None                          # action for a hand nobody has
    assert t.feed({"type": "round_end"}) is None               # round_end without a deal
    assert t.history == [] and t.logs == {}
    for e in [{"type": "player_left", "player": "Z"}, {"type": "insurance", "player": "Q", "spot": 3},
              act("split"), *cards("5", 1), act("double")]:
        t.feed(e)
    assert t.count.running == 1


def test_round_with_no_cards_or_no_dealer_card():
    bet = {"type": "bet", "player": "A", "spot": 1, "amount": 100}
    start, end = {"type": "deal_start", "round": 0}, {"type": "round_end"}
    assert net([{"type": "shuffle"}, bet, start, end]) == 0
    assert net([{"type": "shuffle"}, bet, start, *cards("T9", 1), end]) == 0
    assert net([{"type": "shuffle"}, bet, start, *cards("T9", 1), cards("T", "dealer")[0],
                {"type": "card", "to": "dealer"}, end]) == 0       # dealer hole card seen but not read
    assert net([{"type": "shuffle"}, bet, start, *cards("T95", 1), end]) == -100       # a bust needs no dealer


def test_shuffle_in_the_middle_of_a_round_drops_that_round():
    ev = hand("T9", "TT")
    ev.insert(-2, {"type": "shuffle"})
    assert run(ev).logs["A"].rows == []


def test_strategy_mistakes_are_counted():
    good = run(hand("T6", "6TT", after=(act("stand"),))).logs["A"]
    bad = run(hand("T6", "6TT", after=(act("hit"), *cards("T", 1)))).logs["A"]
    assert good.choices == [(0, True)] and bad.choices == [(0, False)]


# -- bugs --------------------------------------------------------------------
def test_insurance_count_is_the_one_at_the_time_of_the_offer():
    # Offer: T 5 A on the felt, running count -1. Three small hit cards follow.
    ev = hand("T5", "A7", after=(act("hit"), *cards("2", 1), act("hit"), *cards("2", 1), act("stand")))
    d, = [d for d in run(ev).logs["A"].decisions if d.name == "insurance"]
    assert d.tc == pytest.approx(-1 / (6 - 3 / 52))


def test_dealer_with_a_missed_card_is_not_a_player_win():
    assert net(hand("T8", "T", after=(act("stand"),))) == 0            # hole card never reported


def test_a_hand_with_a_missed_card_is_not_judged():
    ev = [e for e in hand("T7", "6TT", after=(act("stand"),))]
    ev.remove(cards("T", 1)[0])
    assert run(ev).logs["A"].choices == []


def test_bets_placed_during_the_shuffle_survive():
    ev = hand("T9", "TT")
    ev[1], ev[2] = ev[2], ev[1]
    assert run(ev).logs["A"].rows


def test_split_on_one_spot_leaves_surrender_open_on_the_other():
    ev = [{"type": "shuffle"}] + [{"type": "bet", "player": "A", "spot": s, "amount": 50} for s in (1, 2)]
    ev += [{"type": "deal_start", "round": 0}] + cards("88", 1) + cards("T6", 2) + cards("T", "dealer")
    ev += [act("split"), *cards("T", 1), act("stand"), {**cards("T", 1)[0], "hand": 1}, act("stand", 1),
           {**act("surrender"), "spot": 2}, {"type": "round_end"}]
    assert [ok for _, ok in run(ev, RULES).logs["A"].choices][-1]


def test_no_resplit_aces_is_not_a_mistake():
    rules = RULES.with_(resplit_aces=False)
    ev = hand("AA", "6TT", after=(act("split"), *cards("A", 1), act("stand"), {**cards("9", 1)[0], "hand": 1}),
              rules=rules)
    assert all(ok for _, ok in run(ev).logs["A"].choices)


def test_lone_player_sessions_are_played():
    assert all(simulate("flat", s, companions=0)[2].rounds_played for s in range(5))
