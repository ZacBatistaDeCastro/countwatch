import numpy as np
import pytest

from countwatch.cost import cost, worth
from countwatch.edge import player_edge
from countwatch.rules import Rules
from countwatch.strategy import basic
from countwatch.tracker import Decision, Tracker
from test_edge import RULES, ramp, visit

S17 = Rules()


@pytest.mark.parametrize("letter, total, soft, pair, up, book", [
    ("S", 16, False, 0, 10, -0.540), ("H", 16, False, 0, 10, -0.540), ("D", 11, False, 0, 6, 0.667),
    ("H", 12, False, 0, 2, -0.253), ("S", 20, False, 0, 10, 0.555), ("R", 16, False, 0, 10, -0.5)])
def test_plays_are_worth_what_the_books_say(letter, total, soft, pair, up, book):
    assert worth(letter, total, soft, pair, up, S17) == pytest.approx(book, abs=0.001)


@pytest.mark.parametrize("rules", [S17, S17.with_(dealer_hits_soft_17=True)])
def test_basic_strategy_costs_nothing_and_no_play_beats_it_by_much(rules):
    for up in range(2, 12):
        for total, soft in [(t, False) for t in range(5, 21)] + [(t, True) for t in range(13, 21)]:
            best = basic(total, soft, 0, up, rules, True, False, False)
            assert cost(best, best, total, soft, 0, up, rules) == 0
            assert max(worth(x, total, soft, 0, up, rules) for x in "HSD") - worth(best, total, soft, 0, up, rules) < 0.01


def test_a_gross_mistake_costs_far_more_than_a_close_one():
    assert cost("H", "S", 19, False, 0, 10, S17) > 0.5 > 0.05 > cost("H", "S", 12, False, 0, 4, S17)


def test_the_tracker_notes_what_a_mistake_lost():
    t = Tracker(S17)
    for e in ({"type": "shuffle"}, {"type": "bet", "player": "P1", "spot": 1, "amount": 50}, {"type": "deal_start", "round": 0},
              {"type": "card", "to": 1, "rank": "K"}, {"type": "card", "to": "dealer", "rank": "6"}, {"type": "card", "to": 1, "rank": "4"},
              {"type": "action", "player": "P1", "spot": 1, "action": "hit"}, {"type": "card", "to": 1, "rank": "5"},
              {"type": "action", "player": "P1", "spot": 1, "action": "stand"},
              {"type": "card", "to": "dealer", "rank": "K"}, {"type": "card", "to": "dealer", "rank": "9"}, {"type": "round_end", "round": 0}):
        t.feed(e)
    log = t.logs["P1"]
    assert [ok for _, ok in log.choices] == [False, True]
    assert log.slips == [(0, pytest.approx(cost("H", "S", 14, False, 0, 6, S17)))]


def edge_with(where, mistakes=8, size=0.3):
    """A counter with 8 mistakes, all on rounds where `where(bet)` holds."""
    log = visit(ramp(8))
    log.choices = [(i, True) for i, _ in log.choices]
    log.slips = [(i, size) for i, r in enumerate(log.rows) if where(r[1])][:mistakes]
    return player_edge(log, RULES)


def test_a_mistake_is_charged_at_the_bet_it_was_made_on():
    none, small, big = edge_with(lambda b: False), edge_with(lambda b: b <= 25), edge_with(lambda b: b > 50)
    assert none.percent > small.percent > big.percent + 0.4
    assert big.percent_error > none.percent_error


def insured(when, rounds=300, **evidence):
    log = visit(ramp(8), rounds)
    log.decisions = [Decision(i, "insurance", when(r[2]), r[2], 3) for i, r in enumerate(log.rows) if i % 13 == 0]
    return player_edge(log, RULES, **evidence).percent


def test_insurance_taken_at_bad_counts_is_charged_and_at_good_ones_is_not():
    never, always, by_count = insured(lambda t: False), insured(lambda t: True), insured(lambda t: t >= 3)
    assert always < never - 0.03 and by_count == never


def test_always_insuring_does_not_hide_that_close_plays_follow_the_count():
    """Always insuring is strong evidence against insurance by the count, and none against index plays."""
    always = lambda t: True
    skilled = insured(always, count_plays=6, count_insurance=-24)
    assert skilled > insured(always, count_plays=-6, count_insurance=-24) + 0.1
    assert skilled == insured(always, count_plays=6, count_insurance=0)        # the habit is seen, so nothing is left to guess


def test_the_habit_costs_no_more_than_insurance_does():
    never, always = insured(lambda t: False, count_insurance=-24), insured(lambda t: True, count_insurance=-24)
    assert 0.03 < never - always < 100 * 3 * 0.012 / 13        # less than its price at a count of zero, as good counts win some back


def test_insurance_by_the_count_earns_a_little():
    by_count = lambda t: t >= 3
    assert 0.01 < insured(by_count, count_insurance=6) - insured(by_count, count_insurance=-6) < 0.2


def misjudged(costs, rounds=200):
    """A counter who plays well, apart from plays that seem to have cost this much."""
    log = visit(ramp(8), rounds)
    log.choices = [(i, True) for i in range(rounds)]
    log.slips = [(20 + 9 * k, c) for k, c in enumerate(costs)]
    for i, _ in log.slips:
        log.choices[i] = (i, False)
    return player_edge(log, RULES)


@pytest.mark.parametrize("costs", [[2.6], [1.8, 1.5]])
def test_one_or_two_senseless_plays_may_be_misread_cards_and_cost_little(costs):
    clean, misread = misjudged([]), misjudged(costs)
    assert clean.percent - misread.percent < 0.15 and misread.percent_error < clean.percent_error + 0.15
    assert clean.chance >= 0.5 and misread.chance >= 0.5


def test_many_mistakes_are_a_habit_and_charged_nearly_in_full():
    few, many = misjudged([0.2]), misjudged([0.2] * 14)
    assert misjudged([]).percent - few.percent < 0.03
    assert misjudged([]).percent - many.percent > 0.9 * 100 * 14 * 0.2 / 215
