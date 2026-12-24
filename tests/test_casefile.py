import random

import numpy as np
import pytest

from countwatch.casefile import CaseFile, _decisions
from countwatch.monitor import LiveMonitor
from countwatch.players import make_player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.tracker import run

RULES = PRESETS["vegas_6d_s17"]


def play(kind, seed, rounds=75):
    rng = random.Random(seed)
    seats = [Seat("P1", make_player(kind, rng, RULES)), Seat("P2", make_player("flat", rng, RULES))]
    return run(Table(RULES, seats, rng).run(rounds)).logs["P1"]


def test_evidence_grows_for_a_counter_and_not_for_a_streak_bettor(tmp_path):
    book = CaseFile(tmp_path / "book.json")
    for v in range(8):
        assert book.add("cover", play("counter_cover", 100 + v), 6)
        assert book.add("streaks", play("martingale", 200 + v), 6)
    book.save()
    first = book.score(book.people["cover"][:1])
    report = {p["person"]: p for p in CaseFile(tmp_path / "book.json").report()}
    assert report["cover"]["score"] > first and report["cover"]["state"] == "strong"
    assert report["streaks"]["state"] == "no alert"


def test_same_recording_is_added_once_and_people_can_be_deleted():
    book, log = CaseFile(), play("flat", 1)
    assert book.add("A", log, 6) and not book.add("A", log, 6)
    assert book.forget("A") and not book.people


def test_always_insuring_never_builds_a_case():
    rng = np.random.default_rng(0)
    visits = [{"decisions": [["insurance", True, tc, 3, False] for tc in rng.normal(0, 2, 10)]} for _ in range(40)]
    assert _decisions(visits)[0] < 0


def test_live_table_survives_a_bad_event():
    live = LiveMonitor()
    live.feed({"type": "bet", "player": "A", "spot": 1, "amount": 50})
    live.feed({"type": "card", "to": 1, "rank": "Z"})
    live.feed({"type": "bet", "player": "A", "spot": 1, "amount": float("inf")})
    assert live.bad_events == 2 and len(live.tracker.warnings) == 1
    with pytest.raises(ValueError):
        LiveMonitor(skip_bad=False).feed({"type": "nonsense"})


def test_a_recording_that_grew_replaces_the_earlier_save():
    rng = random.Random(3)
    events = Table(RULES, [Seat("P1", make_player("counter_1_8", rng, RULES))], rng).run(90)
    ends = [i for i, e in enumerate(events) if e["type"] == "round_end"]
    book = CaseFile()
    for stop in (40, 60, 89):
        assert book.add("A", run(events[:ends[stop] + 1]).logs["P1"], 6)
    assert len(book.people["A"]) == 1 and book.people["A"][0]["hands"] == 90
    assert not book.add("A", run(events[:ends[50] + 1]).logs["P1"], 6)      # an older save changes nothing
    assert book.people["A"][0]["hands"] == 90
    assert book.add("B", run(events[:ends[50] + 1]).logs["P1"], 6)          # nor does it shorten the visit it moves
    assert list(book.people) == ["B"] and book.people["B"][0]["hands"] == 90


def nights(tmp_path):
    """Two evenings, both saved under the reader's default name."""
    from countwatch.__main__ import main
    files = []
    for night, seed in (("mon", 1), ("tue", 2)):
        (tmp_path / night).mkdir()
        files.append(str(tmp_path / night / "camera.jsonl"))
        main(["simulate", files[-1], "--players", "flat", "--rounds", "30", "--seed", str(seed)])
    return main, files


def test_seats_are_not_people(tmp_path, capsys):
    main, files = nights(tmp_path)
    book = tmp_path / "a.json"
    main(["case", str(book), *files])
    assert len(CaseFile(book).people) == 2 and all(p.endswith(":P1") for p in CaseFile(book).people)
    assert "--who" in capsys.readouterr().out
    # Naming them later moves the visits. A corrected name moves them again.
    for name in ("anna", "ben"):
        main(["case", str(book), *files, "--who", f" P1 = {name}"])
        assert {p: len(v) for p, v in CaseFile(book).people.items()} == {name: 2}
    main(["case", str(book), *files])            # adding them again without a name leaves them where they are
    assert {p: len(v) for p, v in CaseFile(book).people.items()} == {"ben": 2}


def test_a_name_that_cannot_be_read_is_refused(tmp_path, capsys):
    main, files = nights(tmp_path)
    with pytest.raises(SystemExit):
        main(["case", str(tmp_path / "a.json"), *files, "--who", "P1:anna"])
    main(["case", str(tmp_path / "a.json"), *files, "--who", "P1=anna,P7=ben"])
    assert "Nobody sat at P7" in capsys.readouterr().out


def test_a_recording_id_survives_a_different_reading():
    """Reading the same film twice can give a different first card."""
    rng = random.Random(3)
    events = Table(RULES, [Seat("P1", make_player("counter_1_8", rng, RULES))], rng).run(60)
    events[0] = {**events[0], "recording": "film1"}
    again = [dict(e) for e in events]
    next(e for e in again if e["type"] == "card" and e["to"] != "burn")["rank"] = "7"
    book = CaseFile()
    book.add("A", run(events).logs["P1"], 6)
    book.add("A", run(again).logs["P1"], 6)
    assert len(book.people["A"]) == 1
