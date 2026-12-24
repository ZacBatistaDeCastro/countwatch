import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_cards as ec  # noqa: E402

SAMPLES = ROOT / "data" / "samples"


def one(true, seen):
    return ec.evaluate({"1": list(true)}, {"1": list(seen)})["shoes"][0]


def test_one_early_miss_is_one_miss():
    deck = [r for r in ec.RANKS for _ in range(8)]
    random.Random(1).shuffle(deck)
    deck[2] = "5"
    r = one(deck, deck[:2] + deck[3:])
    assert (r["missed"], r["misread"], r["extra"], r["correct"]) == (1, 0, 0, 103)
    assert r["final_count_error"] == r["max_count_error"] == -1
    # wrong from the missed 5 to the end; a neighbouring 5 may be the one called missed
    assert r["cards_with_wrong_count"] in range(100, 103)


def test_hand_worked_mix():
    # true 5 K 9 2 A 7 / seen 5 Q 9 A 7 7: K read as Q, 2 missed, one 7 too many
    assert ec.align(list("5K92A7"), list("5Q9A77"))[:5] == [
        ("5", "5"), ("K", "Q"), ("9", "9"), ("2", None), ("A", "A")]
    r = one("5K92A7", "5Q9A77")
    assert (r["missed"], r["misread"], r["misread_changed_count"], r["extra"]) == (1, 1, 0, 1)
    assert (r["max_count_error"], r["final_count_error"], r["cards_with_wrong_count"]) == (-1, -1, 3)


def test_misread_that_changes_the_tag_and_cancels():
    # 5 read as 9 (count one low), later K read as 8 (one high): final error 0
    r = one("53K2", "9382")
    assert (r["misread"], r["misread_changed_count"]) == (2, 2)
    assert (r["max_count_error"], r["final_count_error"], r["cards_with_wrong_count"]) == (-1, 0, 2)


def test_unread_swap_and_empty():
    r = one("5K", "?K")
    assert (r["unread"], r["misread"], r["missed"], r["final_count_error"]) == (1, 0, 0, -1)
    r = one("9K2A", "92KA")
    assert (r["missed"], r["extra"], r["misread"], r["final_count_error"]) == (1, 1, 0, 0)
    assert one("5K", "")["missed"] == 2
    assert ec.evaluate({}, {"9": ["5"]})["totals"]["extra"] == 1


def test_upper_bound():
    # One-sided 95%. With no errors the exact answer is 1 - 0.05 ** (1 / n).
    assert ec.upper_bound(0, 300) == pytest.approx(1 - 0.05 ** (1 / 300), abs=1e-9)
    assert 0.0099 < ec.upper_bound(0, 300) < 0.0100
    assert ec.upper_bound(5, 100) == pytest.approx(0.10225, abs=1e-4)      # published tables: 10.2%
    assert ec.upper_bound(3, 3) == 1.0 and ec.upper_bound(0, 0) == 1.0


def test_csv_reading(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("Shoe, Order, Rank, Suit\n1,2,10,h\n1,1,k,s\n2,1,T,\n")
    assert ec.load_csv(f) == {"1": ["K", "T"], "2": ["T"]}
    for bad, why in (("shoe,rank\n1,K\n", "order"), ("shoe,order,rank\n1,1,X\n", "line 2"),
                     ("shoe,order,rank\n1,1,K\n1,1,Q\n", "two cards"), ("shoe,order,rank\n1,1,?\n", "rank")):
        f.write_text(bad)
        with pytest.raises(ValueError, match=why):
            ec.load_csv(f)


def test_event_file(tmp_path):
    f = tmp_path / "a.jsonl"
    events = [{"type": "shuffle"}, {"type": "card", "to": "burn"}, {"type": "card", "to": 1, "rank": "10"},
              {"type": "card", "to": 1, "probs": {"K": 0.3, "5": 0.7}}, {"type": "shuffle"},
              {"type": "card", "to": "dealer"}]
    f.write_text("\n".join(map(json.dumps, events)))
    assert ec.load_events(f) == {"1": ["T", "5"], "2": ["?"]}


def test_command_line_on_the_samples(capsys):
    files = [str(SAMPLES / "true_cards.csv"), str(SAMPLES / "detected_cards.csv")]
    ec.main([*files, "--decks", "2", "--json"])
    said = capsys.readouterr()
    t = json.loads(said.out)["totals"]
    assert said.err == "" and t["cards"] == 312
    assert t["cards"] == t["correct"] + t["missed"] + t["unread"] + t["misread"]
    assert min(t["missed"], t["unread"], t["misread"], t["extra"]) > 0
    ec.main(files)
    assert "312 true cards in 3 shoe(s)" in capsys.readouterr().out
    assert ec.log_problems({"1": ["K"] * 9}, 2) and not ec.log_problems({"1": ["K"] * 8}, 2)
