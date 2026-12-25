import random

from dataclasses import replace
import numpy as np
import pytest

from countwatch import edge
from countwatch.__main__ import main
from countwatch.casefile import CaseFile
from countwatch.dashboard import session_data
from countwatch.detector import ALERT_LINE, Detector
from countwatch.edge import (BEATING, EARLY, LEVEL, LOSING, NO_RULES, Edge, alert_word, flag, house_edge, names,
                             player_edge)
from countwatch.events import write_jsonl
from countwatch.features import F, features
from countwatch.monitor import LiveMonitor
from countwatch.players import make_player
from countwatch.rules import EDGE_RULES, PRESETS, Rules, named_rules
from countwatch.sim import Seat, Table
from countwatch.tracker import PlayerLog, Tracker, run

RULES = Rules(resplit_aces=False, late_surrender=False)


def visit(bet, rounds=300, mistakes=0.0, seed=3, warm=0.0):
    """A visit where `bet(count)` says how much is bet each round. `warm` shifts every count."""
    rng, rows, choices = np.random.default_rng(seed), [], []
    for i in range(rounds):
        depth = 16 * (i % 14)
        if depth == 0:
            running = 0.0
        t = running / (6 - depth / 52) + warm
        stake = bet(t)
        rows.append([float(stake > 0), stake, t, depth, i // 14, 0.0, i, float(stake > 0), 0])
        if stake:
            choices.append((i, bool(rng.random() >= mistakes)))
        running += rng.normal(0, 3.4)
    return PlayerLog("P1", rows, [], choices, [(i, 0.1) for i, ok in choices if not ok])


def ramp(spread, start=1):
    return lambda t: 25 * float(np.clip(1 + (t - start) / 3 * (spread - 1), 1, spread))


def test_house_edge_matches_the_books():
    assert house_edge(RULES) == pytest.approx(0.0041, abs=1e-4)
    assert house_edge(PRESETS["vegas_6d_h17"]) == pytest.approx(0.0061, abs=2e-4)
    assert house_edge(RULES.with_(blackjack_pays=1.2)) - house_edge(RULES) == pytest.approx(0.0136, abs=2e-4)


def test_flat_bets_lose_the_house_edge():
    e = player_edge(visit(lambda t: 25), RULES)
    assert -0.9 < e.percent < -0.3 and flag(e) != BEATING
    assert e.per_hour == pytest.approx(70 * 25 * e.percent / 100, rel=0.01)


def test_a_wide_spread_beats_the_house_and_a_narrow_one_does_not():
    wide, narrow = (player_edge(visit(ramp(s)), RULES) for s in (12, 1.5))
    assert wide.percent > 0.3 and flag(wide) == BEATING
    assert narrow.percent < 0 and flag(narrow) != BEATING


def test_the_same_counting_can_lose_to_a_worse_table_or_to_mistakes():
    good = player_edge(visit(ramp(8)), RULES).percent
    assert player_edge(visit(ramp(8)), RULES.with_(blackjack_pays=1.2)).percent < good - 1
    assert player_edge(visit(ramp(8), mistakes=0.15), RULES).percent < good - 0.8


def test_sitting_out_bad_counts_is_worth_money():
    stays, leaves = visit(lambda t: 25), visit(lambda t: 25 if t >= 1 else 0)
    assert player_edge(leaves, RULES).percent > player_edge(stays, RULES).percent + 0.5


def test_losing_is_not_said_before_good_counts_were_seen():
    cold = visit(lambda t: 25, rounds=40, warm=-6)
    assert flag(player_edge(cold, RULES)) == EARLY


def test_winnings_tonight_do_not_matter():
    log = visit(ramp(8))
    before = player_edge(log, RULES)
    for r in log.rows:
        r[5] = 1.0
    assert player_edge(log, RULES) == before


def test_more_hands_mean_a_surer_answer():
    short, long = (player_edge(visit(ramp(6), rounds=n), RULES).percent_error for n in (60, 600))
    assert long < short


def test_nothing_is_said_after_a_few_rounds():
    assert player_edge(visit(ramp(8), rounds=5), RULES) is None and flag(None) == EARLY


def test_the_size_of_a_chip_does_not_change_the_answer():
    log, big = visit(ramp(8)), visit(lambda t: 100 * ramp(8)(t))
    a, b = player_edge(log, RULES), player_edge(big, RULES)
    assert a.percent == pytest.approx(b.percent, abs=0.01) and b.per_hour == pytest.approx(100 * a.per_hour, rel=0.01)
    assert {BEATING, LOSING, EARLY} >= {flag(a), flag(b)}


# Joined to the score ------------------------------------------------

def scored(kind="counter_1_12", rules=PRESETS["vegas_6d_s17"], seed=7, rounds=200):
    rng = random.Random(seed)
    return run(Table(rules, [Seat("P1", make_player(kind, rng, rules))], rng).run(rounds), rules)


def chances(monkeypatch, *by_round):
    """Give every round this chance of beating the house instead of working it out. The last one holds from then on."""
    def fake(log, rules, count_plays=0.0, count_insurance=0.0):
        c = by_round[min(len(log.rows) - 1, len(by_round) - 1)]
        return Edge(1.0 if c >= 0.5 else -1.0, 0.5, 10.0, 5.0, c)
    monkeypatch.setattr(edge, "player_edge", fake)


def said(monkeypatch, *by_round, first=0, n=None):
    chances(monkeypatch, *by_round)
    n = n or len(by_round)
    return [name for name, _ in names(visit(lambda t: 25, rounds=n), RULES, np.zeros((n, 2)), np.arange(n), first)]


def test_the_note_waits_for_ten_rounds_in_a_row(monkeypatch):
    assert said(monkeypatch, *[0.01] * 12) == [EARLY] * 9 + [LOSING] * 3
    assert said(monkeypatch, *[0.01] * 9, 0.3, *[0.01] * 10) == [EARLY] * 19 + [LOSING]        # one doubtful round starts it again
    assert said(monkeypatch, *[0.01] * 30, first=5) == [EARLY] * 9 + [LOSING] * 16            # rounds before the alert don't count
    assert said(monkeypatch, 0.9, *[0.01] * 10, 0.9) == [BEATING] + [EARLY] * 9 + [LOSING, BEATING]     # a full alert never waits


def test_the_wait_is_in_rounds_not_hands(monkeypatch):
    chances(monkeypatch, 0.01)
    log = visit(lambda t: 25, rounds=12)
    assert [n for n, _ in names(log, RULES, np.zeros((2, 2)), np.array([0, 11]), 0)] == [EARLY, LOSING]


def test_each_kind_of_evidence_reaches_the_edge_under_its_own_name(monkeypatch):
    t = scored()
    log, det, seen = t.logs["P1"], Detector.load(), []
    X, idx = features(log, 6)
    monkeypatch.setattr(edge, "player_edge", lambda *_, count_plays, count_insurance: seen.append((count_plays, count_insurance)))
    det.named(log, t.rules, X, idx, len(idx))
    assert seen[-1] == (X[-1, F["plays_llr"]], X[-1, F["insurance_llr"]]) and seen[-1][0] != seen[-1][1]


def test_a_live_table_and_a_finished_recording_give_the_same_names():
    whole = scored("counter_1_4")
    log, det = whole.logs["P1"], Detector.load()
    X, idx = features(log, 6)
    once = det.named(log, whole.rules, X, idx, 40)
    log.memo.clear()
    for k in (40, 41, 60, 61, len(idx)):
        part = PlayerLog("P1", log.rows[:idx[k - 1] + 1], log.decisions, log.choices, log.slips, memo=log.memo)
        assert det.named(part, whole.rules, X[:k], idx[:k], 40) == once[:k - 39]
    # A count that is corrected later makes every round be looked at again.
    log.rows = [[*r[:2], -r[2], *r[3:]] for r in log.rows]
    turned = det.named(log, whole.rules, X, idx, 40)
    log.memo.clear()
    assert turned == det.named(log, whole.rules, X, idx, 40) != once


def test_a_winning_counter_is_a_full_alert_and_the_same_play_at_a_worse_table_is_a_note():
    det, t = Detector.load(), scored()
    a = det.assess(t.logs["P1"], t.rules)
    assert (a.flag, a.level) == (BEATING, "alert") and a.edge["percent"] > 0 and a.full_hand >= a.alert_hand
    assert len(a.flags) == a.hands - a.alert_hand + 1 and any("wins about" in r for r in a.reasons)
    t = scored(rules=PRESETS["vegas_6d_s17"].with_(blackjack_pays=1.0))
    b = det.assess(t.logs["P1"], t.rules)
    assert (b.flag, b.level) == (LOSING, "note") and any("loses about" in r for r in b.reasons)
    # The note takes nothing away from the record.
    assert b.alert and b.alert_hand and b.strong and b.scores[-1] == b.score >= ALERT_LINE


def test_without_the_tables_rules_an_alert_stays_an_alert_and_says_what_is_missing():
    det, t = Detector.load(), scored(rules=PRESETS["vegas_6d_s17"].with_(blackjack_pays=1.0))
    known = det.assess(t.logs["P1"], t.rules)
    for rules in (6, Rules(assumed=True)):
        a = det.assess(t.logs["P1"], rules)
        assert (a.flag, a.level, a.edge, a.full_hand) == (NO_RULES, "alert", None, a.alert_hand)
        assert any("rules are missing" in r for r in a.reasons) and a.scores == known.scores


def test_no_alert_has_no_name():
    t = scored("flat")
    a = Detector.load().assess(t.logs["P1"], t.rules)
    assert not a.alert and (a.flag, a.level, a.full_hand, a.edge, a.flags) == (None, None, None, None, [])


def test_rules_are_known_only_if_the_table_gave_all_that_matter():
    def opened(rules):
        t = Tracker()
        assert t.rules.assumed
        t.feed({"type": "table_open", "rules": rules})
        return t.rules
    full = PRESETS["strip_6d_h17"].to_dict()
    assert opened(full) == PRESETS["strip_6d_h17"]
    assert not opened({k: full[k] for k in EDGE_RULES}).assumed
    for k in EDGE_RULES:
        assert opened({n: v for n, v in full.items() if n != k}).assumed
    assert opened(named_rules(None).to_dict()).assumed and not opened(named_rules("home_2d").to_dict()).assumed


def test_every_name_has_a_level_and_a_word():
    assert set(LEVEL) == {BEATING, LOSING, EARLY, NO_RULES}
    assert [alert_word(LEVEL[n]) for n in (BEATING, EARLY, LOSING)] == ["ALERT", "KEEP WATCHING", "NOTE"]


def test_the_live_monitor_speaks_again_when_an_alert_becomes_a_full_one(monkeypatch):
    chances(monkeypatch, *[0.3] * 120, 0.9)
    live, heard = LiveMonitor(), []
    rules = PRESETS["vegas_6d_s17"]
    rng = random.Random(7)
    for e in Table(rules, [Seat("P1", make_player("counter_1_12", rng, rules))], rng).run(200):
        heard += live.feed(e)
    assert [a.level for a in heard] == ["watch", "alert"] and heard[0].flag == EARLY and live.alerted["P1"] is heard[0]


def test_the_case_file_keeps_the_alert_and_the_note(tmp_path, monkeypatch):
    det, t = Detector.load(), scored()
    chances(monkeypatch, *[0.9] * 100, 0.01)
    a = det.assess(t.logs["P1"], t.rules)
    assert a.level == "note"
    book = CaseFile(tmp_path / "case.json")
    assert book.add("anna", t.logs["P1"], 6, "2027-01-15", a)
    quiet = scored("flat", seed=6)
    book.add("anna", quiet.logs["P1"], 6, "2027-01-16", det.assess(quiet.logs["P1"], quiet.rules))
    book.save()
    lines = CaseFile(tmp_path / "case.json").report()[0]["alerts"]
    assert len(lines) == 1 and lines[0].startswith(f"2027-01-15: NOTE, over the alert line at hand {a.alert_hand}, {LOSING}")
    assert f"It was a full alert at hand {a.full_hand}" in lines[0]


def test_old_case_files_still_open(tmp_path):
    book, t = CaseFile(tmp_path / "case.json"), scored()
    book.add("anna", t.logs["P1"], 6)
    del book.people["anna"][0]["alert"]
    assert book.report()[0]["alerts"] == []


def test_the_page_gets_a_level_and_a_line_for_each_hand():
    t = scored(rules=PRESETS["vegas_6d_s17"].with_(blackjack_pays=1.0))
    data = session_data(t, Detector.load())
    p = data["players"][0]
    said = [data["reason_text"][i] for i in p["reason_log"][-1]]
    assert len(p["levels"]) == len(p["flags"]) == p["hands"] - p["alert_hand"] + 1 and p["levels"][-1] == "note"
    assert said == p["reasons"]


def test_the_command_line_marks_rules_nobody_gave(tmp_path, capsys):
    out = tmp_path / "s.jsonl"
    rules = named_rules(None)
    rng = random.Random(7)
    write_jsonl(Table(rules, [Seat("P1", make_player("counter_1_12", rng, rules))], rng).run(200), out)
    main(["score", str(out)])
    printed = capsys.readouterr().out
    assert "ALERT, over the alert line" in printed and "rules are missing" in printed


def test_no_note_while_the_big_bets_are_the_unread_ones(monkeypatch):
    chances(monkeypatch, 0.01)
    log = visit(lambda t: 25, rounds=40)
    log.rows = [r for i, r in enumerate(log.rows) if i % 10]
    n = len(log.rows)
    ask = lambda: [name for name, _ in names(log, RULES, np.zeros((n, 2)), np.arange(n), 0)]
    assert ask()[-1] == LOSING
    for r in log.rows:
        r[2] = 0.0
    log.missed = [[i, 3.0] for i in range(0, 40, 10)]
    assert LOSING in ask()[:18] and set(ask()[18:]) == {EARLY}


def test_the_edge_is_worked_out_as_if_unsure_bets_were_unread():
    log = visit(ramp(8), mistakes=.05)
    plays, unsure = np.zeros((300, 2)), set(range(5, 300, 6))
    log.unsure, few = sorted(unsure), PlayerLog("P1", log.rows, log.decisions, log.choices, log.slips, unsure=[7, 100])
    left = PlayerLog("P1", [r for r in log.rows if r[6] not in unsure], missed=[[r[6], r[2]] for r in log.rows if r[6] in unsure])
    sure = [int(r[6]) for r in left.rows]
    left.choices, left.slips = ([(sure.index(i), what) for i, what in kind if i not in unsure] for kind in (log.choices, log.slips))
    left.decisions = [replace(d, row=sure.index(d.row)) for d in log.decisions if d.row not in unsure]
    assert left.slips and len(left.slips) < len(log.slips)       # a mistake stays with its own round, whatever was left out before it
    told, want = names(log, RULES, plays, np.arange(300), 299)[-1], names(left, RULES, plays[:len(left.rows)], np.arange(len(left.rows)), len(left.rows) - 1)[-1]
    assert told == want and told[0] == BEATING and told[1] != player_edge(few, RULES)
    log.unsure = list(range(5, 300, 3))                                                 # with one in three guessed the others still speak
    assert names(log, RULES, plays, np.arange(300), 299)[-1][0] == names(few, RULES, plays, np.arange(300), 299)[-1][0] == BEATING


def test_one_guessed_bet_is_enough_to_keep_the_note_back():
    log = visit(ramp(2), mistakes=.1)
    ask = lambda: [name for name, _ in names(log, RULES, np.zeros((300, 2)), np.arange(300), 199)]
    assert LOSING in ask()
    log.unsure = [250]
    assert LOSING in ask()[:50] and set(ask()[51:]) == {EARLY}


def test_the_page_follows_when_the_big_bets_go_unread():
    t = scored("flat")
    log = t.logs["P1"]
    good = [r for r in log.rows if r[2] >= 1.5][:30]
    log.rows = [r for r in log.rows if r not in good]
    log.missed, log.unread = [[int(r[6]), r[2]] for r in good], [int(r[6]) for r in good]
    log.choices, log.decisions = [], []
    p = session_data(t, Detector.load())["players"][0]
    assert p["hidden"][0] == [int(good[2][6]), 1] and p["big_unread"] == bool(p["hidden"][-1][1])
