"""The recorder page (docs/record.html): the same game tapped in gives the same events and the same scores."""

import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from countwatch import trials
from countwatch.events import read_jsonl, write_jsonl
from countwatch.players import make_player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table

PAGE = Path(__file__).resolve().parents[1] / "docs" / "record.html"
node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")


def core() -> str:
    return re.search(r"/\* core:start.*?/\* core:end \*/", PAGE.read_text(encoding="utf-8"), re.S)[0]


def record(tmp_path, game: dict) -> list[dict]:
    """What the page saves for these taps."""
    script = tmp_path / "run.js"
    script.write_text(core() + "\nprocess.stdout.write(fileOf(JSON.parse(require('fs').readFileSync(0, 'utf8'))));", encoding="utf-8")
    done = subprocess.run(["node", str(script)], input=json.dumps(game), capture_output=True, text=True, check=True)
    (tmp_path / "game.jsonl").write_text(done.stdout, encoding="utf-8")
    return list(read_jsonl(tmp_path / "game.jsonl"))


def setup(rules, players=2) -> dict:
    return {"id": "abc", "players": players, "decks": rules.decks, "unit": 5, "h17": rules.dealer_hits_soft_17,
            "surrender": rules.late_surrender}


def taps_for(events: list[dict]) -> list[list]:
    """The taps a person would make for a simulated game."""
    taps, shuffles, i, down, before = [], 0, 0, set(), set()
    while i < len(events):
        e, kind = events[i], events[i]["type"]
        if kind == "shuffle":
            shuffles += 1
            taps += [["shuffle"]] if shuffles > 1 else []
        elif kind == "bet":
            taps.append(["bet", e["spot"], e["amount"]])
            down.add(e["spot"])
        elif kind == "deal_start":
            end = next(j for j in range(i, len(events)) if events[j]["type"] == "round_end")
            rnd = events[i + 1:end]
            taps += [["bet", s, 0] for s in before - down] + [["deal"]]      # last round's bets stay until changed
            before, down = down, set()
            dealt = 2 * len({c["to"] for c in rnd if c["type"] == "card" and c["to"] != "dealer"}) + 1
            up = next(c["rank"] for c in rnd if c["type"] == "card" and c["to"] == "dealer")
            hidden = [c["rank"] for c in rnd if c["type"] == "card" and c["to"] == "dealer"][1:2]
            asked = False
            for n, c in enumerate(rnd):
                if n >= dealt and not asked and c["type"] != "insurance":
                    asked = True
                    taps += [["insured"]] if up == "A" else []
                    if up in "ATJQK":
                        taps.append(["peek", {up, *hidden} & set("TJQK") != set() and "A" in {up, *hidden}])
                if c["type"] == "card":
                    taps.append(["card", c["rank"]])
                elif c["type"] == "insurance":
                    taps.append(["insure", c["spot"]])
                elif c["action"] != "hit":          # tapping a card is the hit
                    taps.append([c["action"]])
            i = end
        i += 1
    return taps


def plain(events: list[dict]) -> list[dict]:
    keep = ("type", "player", "spot", "amount", "round", "to", "rank", "hand", "action")
    out = [{k: e[k] for k in keep if k in e} for e in events if e["type"] not in ("table_open", "player_joined", "truth")]
    return [{**e, "hand": e.get("hand", 0)} if e["type"] in ("card", "action") else e for e in out]


@node
@pytest.mark.parametrize("name,seed", [("home_2d", 1), ("home_2d", 7), ("vegas_2d_h17", 3), ("vegas_6d_s17", 9)])
def test_a_tapped_game_is_the_game_that_was_played(tmp_path, name, seed):
    rules, rng = PRESETS[name].with_(burn_cards=0), random.Random(seed)
    seats = [Seat("P1", make_player("counter_1_8", rng, rules)), Seat("P2", make_player("martingale", rng, rules))]
    seats[0].player.two_spots_at = None         # the page has one spot for each player
    truth = Table(rules, seats, rng).run(150)
    truth = [e for e in truth if e["type"] != "player_left"]
    got = record(tmp_path, {"setup": setup(rules), "taps": taps_for(truth), "date": "2027-01-10",
                            "truth": {"P1": "counter", "P2": "ordinary"}})
    a, b = plain(truth), plain(got)
    for n, (x, y) in enumerate(zip(a, b)):
        assert x == y, f"event {n}"
    assert len(a) == len(b)
    # Same game, same scores, and the answers come from the file itself.
    write_jsonl([{**truth[0], "rules": got[0]["rules"]}, *truth[1:]], tmp_path / "sim.jsonl")
    want = trials.score(tmp_path / "sim.jsonl", {"P1": "counter", "P2": "ordinary"})
    have = trials.score(tmp_path / "game.jsonl")
    assert [r["score"] for r in have] == [r["score"] for r in want] and have[0]["date"] == "2027-01-10"


@node
def test_unread_cards_and_a_round_left_open(tmp_path):
    taps = [["bet", 1, 5], ["deal"], ["card", "?"], ["card", "6"], ["card", "9"], ["card", "K"], ["bust"], ["card", "?"],
            ["deal"], ["card", "5"]]
    got = record(tmp_path, {"setup": setup(PRESETS["home_2d"], 1), "taps": taps, "truth": {}, "date": ""})
    assert got[-1]["type"] == "round_end" and sum(e["type"] == "deal_start" for e in got) == 1
    assert [e.get("rank") for e in got if e["type"] == "card"] == [None, "6", "9", "K", None]
    with pytest.raises(ValueError, match="say what everyone"):
        trials.score(tmp_path / "game.jsonl")


def test_the_recorder_shows_no_count_and_no_score():
    text = PAGE.read_text(encoding="utf-8")
    assert not re.search(r"HI_LO|running count|true count|fetch\(|XMLHttp|https?://", text)


def in_node(tmp_path, code: str, data) -> object:
    (tmp_path / "x.js").write_text(core() + "\nconst input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" + code, encoding="utf-8")
    done = subprocess.run(["node", str(tmp_path / "x.js")], input=json.dumps(data), capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


ROUND = [["deal"], ["card", "9"], ["card", "8"], ["card", "9"], ["stand"], ["card", "9"]]       # 18 against 17


@node
def test_corrections_change_one_thing_or_nothing(tmp_path):
    taps = [["bet", 1, 5], *ROUND, ["bet", 1, 10], *ROUND, *ROUND]
    code = """
    const s = input.setup, t = input.taps, ev = x => x && replay(s, x).events;
    const bets = x => ev(x).filter(e => e.type === 'bet').map(e => e.amount);
    const {log} = replay(s, t);
    process.stdout.write(JSON.stringify({
      bet: bets(changeBet(s, t, 0, 1, 40)), last: bets(changeBet(s, t, 2, 1, 40)),
      card: ev(changeCard(s, t, log[1].cards[0].at, '8')).filter(e => e.type === 'card').map(e => e.rank),
      refused: changeCard(s, t, log[1].cards[3].at, '2'),
      shuffles: ev(changeShuffle(s, t, 2)).map(e => e.type).lastIndexOf('shuffle'),
      back: changeShuffle(s, changeShuffle(s, t, 2), 2)}))"""
    out = in_node(tmp_path, code, {"setup": setup(PRESETS["home_2d"], 1), "taps": taps})
    assert out["bet"] == [40, 10, 10] and out["last"] == [5, 10, 40]
    assert out["card"][4] == "8" and out["card"].count("8") == 4
    assert out["refused"] is None               # with a 2 the dealer would have had to draw again
    assert out["shuffles"] > 10 and out["back"] == taps


@node
def test_a_voided_round_counts_its_cards_and_nothing_else(tmp_path):
    taps = [["bet", 1, 5], *ROUND, ["deal"], ["card", "K"], ["card", "?"], ["void"], *ROUND]
    got = record(tmp_path, {"setup": setup(PRESETS["home_2d"], 1), "taps": taps, "truth": {"P1": "counter", "P2": "ordinary"}, "date": ""})
    assert [e.get("rank") for e in got if e.get("to") == "burn"] == ["K", None]
    assert sum(e["type"] == "bet" for e in got) == sum(e["type"] == "round_end" for e in got) == 2
    assert got[-1]["players"] == {"P1": "counter"}      # nobody sat at 2


def test_an_older_save_does_not_replace_the_full_game(tmp_path):
    rows = trials.score(PAGE.parents[1] / "data" / "samples" / "demo.jsonl",
                        {"P1": "ordinary", "P2": "ordinary", "P3": "counter", "P4": "ordinary", "P5": "ordinary"})
    early = [{**r, "hands": 2} for r in rows]
    assert trials.add(rows, early) == rows and trials.add(early, rows) == rows
