"""Camera error injection: the stated rates, and nothing else touched."""

import copy
import random
from collections import Counter

import pytest

from countwatch.count import HI_LO, RANK_INDEX
from countwatch.errors import LOOKALIKES, ErrorModel, inject, misread_bet
from countwatch.generate import simulate


@pytest.fixture(scope="module")
def events():
    out = []
    for seed in range(12):
        out += simulate(None, seed, preset="vegas_6d_s17", rounds=200, companions=3)[1]
    return out


def ranks(events):
    return Counter(e["rank"] for e in events if e["type"] == "card")


def test_clean_model_changes_nothing(events):
    assert list(inject(events, ErrorModel(), random.Random(1))) == events


def test_miss_rate_and_face_bias(events):
    before = ranks(events)
    after = ranks(inject(events, ErrorModel(card_miss=0.05, face_miss_bias=2), random.Random(1)))
    for group, rate in (("TJQK", 0.10), ("A23456789", 0.05)):
        n = sum(before[r] for r in group)
        lost = 1 - sum(after[r] for r in group) / n
        assert lost == pytest.approx(rate, abs=4 * (rate / n) ** 0.5)


def test_misreads(events):
    source = copy.deepcopy(events)
    out = list(inject(events, ErrorModel(card_misread=0.10), random.Random(1)))
    assert events == source                      # the clean stream is not modified
    assert len(out) == len(events)
    cards = [(a["rank"], b["rank"]) for a, b in zip(events, out) if a["type"] == "card"]
    wrong = [(a, b) for a, b in cards if a != b]
    assert len(wrong) / len(cards) == pytest.approx(0.10, abs=0.01)
    near = sum(b in LOOKALIKES[a] for a, b in wrong) / len(wrong)
    assert 0.7 < near < 0.85                     # 70% by design plus chance hits among the random ones
    moved = sum(HI_LO[RANK_INDEX[a]] != HI_LO[RANK_INDEX[b]] for a, b in wrong) / len(wrong)
    assert 0.25 < moved < 0.55                   # share of misreads that shift the count
    assert all(a == b for a, b in zip(events, out) if a["type"] != "card")


def test_lookalikes_are_other_ranks():
    assert set(LOOKALIKES) == set("A23456789TJQK")
    for r, like in LOOKALIKES.items():
        assert r not in like and set(like) <= set(LOOKALIKES)


def test_bet_errors(events):
    out = list(inject(events, ErrorModel(bet_error=0.2), random.Random(2)))
    pairs = [(a["amount"], b["amount"]) for a, b in zip(events, out) if a["type"] == "bet"]
    assert sum(a != b for a, b in pairs) / len(pairs) == pytest.approx(0.2, abs=0.03)
    rng = random.Random(3)
    assert all(misread_bet(a, rng) > 0 for a in (1, 5, 25, 500, 5000) for _ in range(50))


def test_injection_is_repeatable(events):
    model = ErrorModel(0.05, 0.05, 0.1)
    assert list(inject(events, model, random.Random(9))) == list(inject(events, model, random.Random(9)))


def test_faults_that_lean_one_way(events):
    before = ranks(events)
    after = ranks(inject(events, ErrorModel(confused="T7"), random.Random(1)))
    assert after["T"] == 0 and after["7"] == before["7"] + before["T"]
    after = ranks(inject(events, ErrorModel(doubled="A", doubled_rate=1.0), random.Random(1)))
    assert after["A"] == 2 * before["A"] and after["K"] == before["K"]
