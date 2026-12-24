import itertools
import json

import pytest

from countwatch import manual
from countwatch.count import RANKS
from countwatch.events import read_jsonl
from countwatch.manual import CommandError, ManualTable, dealing_order, open_table, save_events
from countwatch.rules import PRESETS
from countwatch.tracker import BET, OUTCOME


def play(*lines, **kw):
    t = ManualTable(PRESETS["home_2d"], **kw)
    for line in lines:
        t.command(line)
    return t


def last_net(t):
    return t.tracker.history[-1]["net"]


def test_full_deck_ends_at_zero():
    t = ManualTable(PRESETS["home_2d"].with_(decks=1))
    for rank in RANKS:
        t.command(" ".join(["10" if rank == "T" else rank.lower()] * 4))
    assert t.tracker.count.running == 0
    assert t.tracker.count.cards_dealt == 52
    assert t.tracker.count.decks_remaining == 0


def test_count_only_updates_the_count():
    t = play("K 7 2 A")
    assert t.tracker.count.running == -1
    t.command("23456")
    assert t.tracker.count.running == 4


def test_worked_round():
    # P1: K 6, hits 5 for 21. P2: 8 8 split; 8 3 doubles and draws 9 (20), 8 T is 18.
    # Dealer: A 9 is 20. P1 wins 10. P2 pushes 50, loses 25, loses 12.50 insurance.
    t = play("b 1 10 2 25", "1 K 6, 2 8 8, d A", "ins 2", "1 5", "split 2 3 10", "dd 2a 9", "d 9", "end")
    assert last_net(t) == {"P1": 10, "P2": -37.5}
    p1, p2 = t.tracker.logs["P1"].rows[0], t.tracker.logs["P2"].rows[0]
    assert (p1[BET], p1[OUTCOME]) == (10, 1.0)
    assert (p2[BET], p2[OUTCOME]) == (25, -1.5)
    # K6 5 88 A 3T 9 9: -1+1+1 +0+0 -1 +1-1 +0 +0
    assert t.tracker.count.running == 0


@pytest.mark.parametrize("cards, net", [
    ("1 A K, d 9 9", 15), ("1 A K, d A K", 0), ("1 K K, d A K", -10), ("1 K 6 K, d 6", -10),
    ("1 K 9, d K 9", 0), ("1 5 6, dd 1 K, d K 7", 20), ("1 K 6, sur 1, d K", -5), ("1 K 8, d 6 K K", 10),
])
def test_outcomes(cards, net):
    assert last_net(play("b 1 10", cards, "end")) == {"P1": net}


def test_typing_order_does_not_matter():
    a = play("b 10", "1 K 6 4, 2 9 7, d 6 K 5", "end")
    b = play("b 10", "d 6 K 5", "2 9 7", "1 K 6 4", "end")
    assert a.events[1:] == b.events[1:]
    kinds = [(e["type"], e.get("to", e.get("spot"))) for e in a.events if e["type"] in ("card", "action")]
    assert kinds == [("card", 1), ("card", 2), ("card", "dealer"), ("card", 1), ("card", 2),
                     ("action", 1), ("card", 1), ("action", 1), ("action", 2), ("card", "dealer"), ("card", "dealer")]


def test_implied_stand_is_judged_at_the_right_count():
    # 16 against a 10: standing is the high-count option. The count after the deal is -3, the hole card is not in it.
    t = play("b 1 10", "d K 7, 1 K 6", "end")
    d, = t.tracker.logs["P1"].decisions
    assert (d.name, d.high) == ("16v10", True)
    assert d.tc == pytest.approx(-1 / (2 - 3 / 52))


def test_same_repeats_bets_and_two_spots_add_up():
    t = play("seat 2 P1", "b 1 10 2 15", "1 K 9, 2 K 9, d K 8", "end", "same")
    assert t.bets == {1: 10, 2: 15}
    assert t.tracker.history[-1]["bets"] == {"P1": 25}


def test_shuffle_keeps_bets_already_down():
    t = play("K K", "b 1 10", "shuffle")
    assert t.tracker.count.running == 0
    t.command("1 K 9, d K 8")
    t.command("end")
    assert last_net(t) == {"P1": 10}


def test_undo_goes_back_one_line_at_a_time():
    t = ManualTable(PRESETS["home_2d"])
    lines = ["5 5", "b 1 10 2 20", "1 K 6, 2 8 8", "d 6 K", "1 2", "split 2 3 K", "end anyway", "shuffle", "same"]
    before = []
    for line in lines:
        before.append((list(t.events), t.snapshot()["running"], dict(t.bets), len(t.tracker.history)))
        t.command(line)
    for events, running, bets, rounds in reversed(before):
        t.command("undo")
        assert t.events == events
        assert (t.snapshot()["running"], t.bets, len(t.tracker.history)) == (running, bets, rounds)
    with pytest.raises(CommandError, match="Nothing to undo"):
        t.command("undo")


@pytest.mark.parametrize("setup, line, hint", [
    ([], "1 K 7", "No bets"), ([], "b 7 10", "no spot 7"), ([], "b 1 0", "not a bet"), ([], "b 1 nan", "not a bet"),
    ([], "b 1", "spot or an amount"), ([], "b", "Give"), ([], "shufle", "shuffle"), ([], "K Z", "Cannot read"),
    ([], "end", "No cards"), ([], "same", "no earlier"), ([], "c", "Which card"), ([], "d", "Which card"),
    (["b 1 10"], "K 7", "Whose card"), (["b 1 10"], "2 K", "no bet"), (["b 1 10"], "1", "Which card"),
    (["b 1 10"], "stand", "Which spot"), (["b 1 10"], "hit", "Which spot"), (["b 1 10"], "ins", "Which spot"),
    (["b 1 10", "1 K 6"], "end", "dealer has no cards"), (["b 1 10", "1 K 6"], "ins 1", "ace"),
    (["b 1 10", "1 K 6"], "split 1", "not a pair"), (["b 1 10", "1 K 6"], "b 1 20", "already out"),
    (["b 1 10", "1 K 6"], "shuffle", "under way"), (["b 1 10", "1 K 6 9"], "1 2", "finished"),
    (["b 1 10", "1 K 6 2"], "dd 1", "two cards"), (["b 1 10", "1 8 8", "split 1"], "1 5", "1a or 1b"),
    (["b 1 10", "1 K 6"], "1 5 5 K 2", "finished"), (["b 1 10", "1 K 6"], "undo 3", "own line"),
])
def test_mistakes_are_explained_and_change_nothing(setup, line, hint):
    t = play(*setup)
    before = list(t.events)
    with pytest.raises(CommandError, match=hint):
        t.command(line)
    assert t.events == before


def test_nothing_typed_can_crash_it():
    words = ["", ",", "b", "1", "2a", "1b", "K", "10", "?", "d", "dd", "split", "end", "anyway", "undo", "ins",
             "\u00b2", "\u0661", "all", "-5", "seat", "same", "shuffle", "sur", "\x00", "999"]
    t = play("b 1 10")
    for line in itertools.product(words, repeat=3):
        try:
            t.command(" ".join(line))
        except CommandError:
            pass
        if len(t.events) > 60:
            t = play("b 1 10")


def test_impossible_shoe_is_pointed_out():
    t = ManualTable(PRESETS["home_2d"].with_(decks=1))
    assert "Check" not in t.command("K K K K")
    assert "5 cards of rank K" in t.command("K")


def test_bad_events_are_refused_as_a_whole():
    t = ManualTable(PRESETS["home_2d"])
    before = list(t.events)
    good = {"type": "bet", "player": "P1", "spot": 1, "amount": 5}
    for bad in (7, {"type": "nope"}, {"type": "card", "to": 1, "rank": "X"}, {"type": "bet", "player": [], "spot": 1, "amount": 5},
                {"type": "bet", "player": "P1", "spot": [], "amount": 5}, {"type": "table_open", "rules": 3},
                {"type": "card", "to": 1, "probs": 4}):
        with pytest.raises(CommandError):
            t.add_events([good, bad])
        assert t.events == before
    t.add_events([good])
    assert t.bets == {1: 5}


def test_save_and_continue(tmp_path):
    path = tmp_path / "night.jsonl"
    t = play("b 1 10", "1 K 9, d K 8", "end", "b 1 20", "1 5")
    save_events(t, path)
    assert list(read_jsonl(path)) == t.events
    again = open_table(None, 5, path)
    assert again.snapshot()["running"] == t.snapshot()["running"]
    again.command("1 6, d 6 K 9")
    again.command("end")
    assert last_net(again) == {"P1": 20}


def test_dealing_order_is_stable():
    t = play("b 10", "2 8 8, 1 K 6 5, d A", "split 2 3 K", "2b 2", "d 9")
    tail = t.events[t.round_start:]
    assert dealing_order(tail) == tail


@pytest.mark.parametrize("players", [0, 10, ["A", "A"], [""]])
def test_bad_player_lists(players):
    with pytest.raises(ValueError):
        ManualTable(players=players)


def test_terminal_session(tmp_path, monkeypatch, capsys):
    path = tmp_path / "s.jsonl"
    lines = iter(["help", "b 1 10", "oops", "1 K 9, d K 8", "end", "count", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    manual.run(PRESETS["home_2d"], ["Ann", "Bo"], path)
    out = capsys.readouterr().out
    assert "Ann wins 10" in out and "Ann: score" in out and "! Do not know 'oops'" in out
    assert json.loads(path.read_text().splitlines()[-1]) == {"type": "round_end"}


def test_bets_may_be_listed_with_commas():
    t = ManualTable(players=2)
    assert t.command("b 1 10, 2 5") == "Bets: P1 10. Bets: P1 10, P2 5."
    t.command("b 10, 2 5")                      # both have a bet, so the 5 is a card
    assert t.bets == {1: 10, 2: 10} and t.hands[(2, 0)].cards == ["5"]
