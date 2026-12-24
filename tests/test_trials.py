"""Real sessions: counted once, never mixed with simulated figures, never rounded into a boast."""

import json
import re
from pathlib import Path

import pytest

from countwatch import dashboard, trials
from countwatch.__main__ import DEMO, DEMO_TRUTH, main
from countwatch.events import read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
TRUTH = {"P1": "ordinary", "P2": "ordinary", "P3": "counter", "P4": "ordinary", "P5": "ordinary"}
AS_TEXT = ",".join(f"{k}={v}" for k, v in TRUTH.items())


def test_a_session_added_twice_counts_once():
    new = trials.score(DEMO, TRUTH)
    rows = trials.add(trials.add([], new), trials.score(DEMO, TRUTH))
    s = trials.summary(rows)
    assert (s["sessions"], s["counter"]["players"], s["counter"]["alerted"]) == (1, 1, 1)
    assert (s["ordinary"]["players"], s["ordinary"]["alerted"]) == (4, 0)


def test_one_of_one_is_not_a_hundred_percent():
    low, high = trials.interval(1, 1)
    assert low < 0.25 and high == 1
    assert trials.interval(0, 4)[1] > 0.4


def test_everyone_needs_a_known_answer():
    with pytest.raises(ValueError, match="everyone"):
        trials.score(DEMO, {"P3": "counter"})
    with pytest.raises(ValueError, match="truth"):
        trials.parse_truth("P1=maybe")


def game(tmp_path, change=lambda e: e, players="counter_1_8,flat", rounds=100):
    main(["simulate", str(tmp_path / "g.jsonl"), "--players", players, "--rules", "favourable_2d_s17", "--rounds", str(rounds)])
    write_jsonl([x for x in map(change, read_jsonl(tmp_path / "g.jsonl")) if x], tmp_path / "g.jsonl")
    return tmp_path / "g.jsonl"


def test_a_name_typed_at_the_table_is_never_stored(tmp_path):
    path = game(tmp_path, lambda e: {**e, "player": "Anna Smith"} if e.get("player") == "P1" else e)
    rows = trials.score(path, {"Anna Smith": "counter", "P2": "ordinary"})
    assert "Anna" not in json.dumps(rows) and {r["seat"] for r in rows} == {"Player 1", "Player 2"}


def test_a_miss_caused_by_a_faulty_feed_still_counts(tmp_path):
    seen = []

    def one_shuffle(e):
        if e["type"] == "shuffle":
            seen.append(e)
            return e if len(seen) == 1 else None
        return e
    s = trials.summary(trials.score(game(tmp_path, one_shuffle), {"P1": "counter", "P2": "ordinary"}))
    assert s["too_short"] == 0 and s["counter"]["players"] == 1 and s["counter"]["alerted"] == 0


def test_a_player_whose_bets_were_never_read_still_counts(tmp_path):
    def unread(e):
        if e["type"] == "bet" and e["player"] == "P1":
            return None
        return {**e, "unread": ["P1"]} if e["type"] == "deal_start" else e
    path = game(tmp_path, unread)
    counter = trials.score(path, {"P1": "counter", "P2": "ordinary"})[0]
    assert counter["cannot_judge"] and counter["watched"] >= 90 and counter["alert_hand"] is None
    deals = dashboard.replay_data(path)["deals"]
    assert all(["bet", 1, "P1", None] in steps for steps in deals)


def test_a_file_that_is_not_a_results_file(tmp_path):
    (tmp_path / "x.json").write_text('{"sessions": [{"truth": "counter"}]}')
    with pytest.raises(ValueError, match="not a results file"):
        trials.load(tmp_path / "x.json")


def test_misses_count_and_short_sessions_are_left_out(tmp_path):
    events, short = list(read_jsonl(DEMO)), []
    for e in events:
        short.append(e)
        if sum(x["type"] == "round_end" for x in short) == 10:
            break
    write_jsonl(short, tmp_path / "short.jsonl")
    s = trials.summary(trials.score(tmp_path / "short.jsonl", TRUTH))
    assert s["too_short"] == 5 and s["counter"] == {"players": 0, "alerted": 0, "range": None}
    row = {**trials.score(DEMO, TRUTH)[2], "alert_hand": None, "cannot_judge": True}
    assert trials.summary([row])["counter"]["alerted"] == 0 and trials.summary([row])["counter"]["players"] == 1


def test_command_and_results_file_hold_no_cards_or_names(tmp_path, capsys):
    out = tmp_path / "real.json"
    main(["trial", str(DEMO), "--truth", AS_TEXT, "--file", str(out)])
    assert "Counters caught: 1 of 1" in capsys.readouterr().out
    assert set(json.loads(out.read_text())["sessions"][0]) == {
        "session", "seat", "truth", "date", "entry", "decks", "hands", "watched", "score", "alert_hand", "review_first",
        "cannot_judge", "version"}
    session = json.loads(out.read_text())["sessions"][0]["session"]
    main(["trial", "--remove", session, "--file", str(out)])
    assert "No real sessions yet" in capsys.readouterr().out


def test_simulated_figures_match_the_tables():
    s = json.loads(dashboard.SIMULATED.read_text())
    tables = (ROOT / "results" / "tables.md").read_text()
    caught = tables.split("## Caught in a typical session")[1].split("##")[0]
    hands = tables.split("## Hands needed")[1].split("##")[0]
    for label, value, spread, median in s["types"]:
        assert f"| {label} | {value}% ({spread}) |" in caught
        assert median is None or f"| {label} | {median} |" in hands
    for label, value, spread in s["ordinary"]:
        assert re.search(rf"\| {re.escape(label)} \| [\d,]+ \| {value}% \({spread}\) \|", tables)
    assert f"**{s['caught']:.1f}% ({s['caught_range']})**" in tables and f"**{s['strong_caught']}% " in tables
    assert f"Alert line: {s['false_alarms']}% ({s['false_range']}) of {s['ordinary_sessions']:,}" in tables
    assert f"Strong evidence line: {s['strong_false']}%" in tables


def test_replayed_cards_match_the_count():
    data = dashboard.replay_data(DEMO, DEMO_TRUTH, demo=True)
    assert len(data["deals"]) == len(data["rounds"]) == 80
    tag = {**dict.fromkeys("23456", 1), **dict.fromkeys("789", 0), **dict.fromkeys("TJQKA", -1)}
    count, shoe = 0, None
    for steps, r in zip(data["deals"], data["rounds"]):
        if r["shoe"] != shoe:
            count, shoe = 0, r["shoe"]
        cards = [s for s in steps if s[0] == "card"]
        count += sum(tag[c[3]] for c in cards)
        assert cards[-1][4] == r["running"] == count
        assert {s[2]: s[3] for s in steps if s[0] == "bet"} == r["bets"]


def test_evidence_bars_add_up_to_the_alert():
    data = dashboard.replay_data(DEMO)
    for p in data["players"]:
        for parts, needed, score, hand in zip(p["parts"], p["needed"], p["scores"], range(1, 100)):
            if hand >= data["min_hands"] and abs(sum(parts) - needed) > 0.05:
                assert (sum(parts) > needed) == (score >= data["alert_line"])


def test_published_demo_is_up_to_date():
    """docs/index.html is the page visitors open. Remake it: python -m countwatch demo --out docs/index.html"""
    data = dashboard.replay_data(DEMO, DEMO_TRUTH, demo=True)
    page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    template = dashboard.PAGE.read_text(encoding="utf-8").split(dashboard.SLOT)
    assert page.startswith(template[0]) and page.endswith(template[1])
    embedded = json.loads(page[len(template[0]):-len(template[1])])
    assert embedded["rounds"] == json.loads(json.dumps(data["rounds"]))
    assert embedded["results"] == json.loads(json.dumps(dashboard.results_data()))
