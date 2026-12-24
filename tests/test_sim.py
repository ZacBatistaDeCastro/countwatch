"""Simulator checks against an independent referee and published figures.

The quick tests run by default. The long measurements quoted in
docs/VERIFICATION.md are reproduced with
    COUNTWATCH_SLOW=1 python -m pytest tests -k slow -s
"""

import math
import os
import random
from collections import Counter as Tally
from collections import defaultdict

import pytest

from countwatch.players import Player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.strategy import with_indices

slow = pytest.mark.skipif(not os.environ.get("COUNTWATCH_SLOW"), reason="set COUNTWATCH_SLOW=1 to run")
POINTS = {**{str(i): i for i in range(2, 10)}, **{c: 10 for c in "TJQK"}, "A": 1}

# House edge in % of the first bet. Wizard of Odds rule-variation effects added
# to the usual 0.43% for 8 decks, S17, DAS, no surrender, no resplit aces.
PUBLISHED = {"vegas_6d_s17": 0.26, "strip_6d_h17": 0.46, "vegas_6d_h17": 0.63, "vegas_8d_h17": 0.65, "favourable_6d_deep": 0.26,
             "favourable_2d_s17": 0.10, "vegas_2d_h17": 0.46, "favourable_1d": 0.18, "home_2d": 0.10}


class Perfect(Player):
    """Flat bettor who plays the strategy table without error."""

    def __init__(self, rng, rules):
        super().__init__(rng, rules, rules.min_bet)
        self.p_error = self.p_insure = self.p_sit = 0
        self.stands_16 = self.sit_after_losses = False
        self.cap = rules.max_bet
        self.log = None

    def bets(self, view):
        self.before = view.count((-1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1)) / view.decks_left
        return super().bets(view)

    def result(self, net, view):
        super().result(net, view)
        if self.log is not None:
            self.log[math.floor(self.before + 0.5)].append(net / self.base)


class IndexPlayer(Perfect):
    def play(self, view, total, soft, pair, up, can_double, can_split, can_surrender):
        tc = view.count((-1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1)) / view.decks_left
        return with_indices(total, soft, pair, up, self.rules, can_double, can_split and pair != 10, can_surrender, tc)

    def insure(self, view, total):
        return view.count((-1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1)) / view.decks_left >= 3


class Monkey(Perfect):
    """Takes any legal action at random, so that every branch gets used."""

    def play(self, view, total, soft, pair, up, can_double, can_split, can_surrender):
        acts = ["H", "S"] + ["D"] * can_double + ["P"] * (4 * can_split) + ["R"] * can_surrender
        return self.rng.choice(acts)

    def insure(self, view, total):
        return self.rng.random() < 0.5

    def bets(self, view):
        return [self.base] * self.rng.choice([1, 2])


def best(cards):
    t = sum(cards)
    return t + 10 if 1 in cards and t <= 11 else t


def referee(events, rules):
    """Replay a stream, assert the rules were kept, return net per player per round."""
    rounds, seen, shoe_cards = [], Tally(), 0
    bets, hands, dealer, insured, phase = {}, {}, [], set(), "bets"
    for e in events:
        kind = e["type"]
        if kind == "shuffle":
            assert phase == "bets"
            seen, shoe_cards = Tally(), 0
        elif kind == "bet":
            assert phase == "bets"
            assert rules.min_bet <= e["amount"] <= rules.max_bet
            bets[e["spot"]] = (e["player"], e["amount"])
        elif kind == "deal_start":
            assert shoe_cards < int(52 * rules.decks * rules.penetration)     # the cut card was not out yet
            phase, hands, dealer, insured = "deal", {(s, 0): [[], 1, "live"] for s in bets}, [], set()    # cards, stake, state
            splits = Tally()
        elif kind == "card":
            seen[e["rank"]] += 1
            shoe_cards += 1
            assert seen[e["rank"]] <= 4 * rules.decks
            c = POINTS[e["rank"]]
            if e["to"] == "dealer":
                if len(dealer) >= 2:
                    t, soft = best(dealer), best(dealer) != sum(dealer)
                    assert t < 17 or (t == 17 and soft and rules.dealer_hits_soft_17)
                dealer.append(c)
            else:
                h = hands[e["to"], e["hand"]]
                assert h[2] == "live" and best(h[0]) < 21
                assert h[1] == 1 or len(h[0]) == 2      # one card on a double
                assert not (splits[e["to"]] and h[0][0] == 1 and len(h[0]) == 2)    # one card on split aces
                h[0].append(c)
        elif kind == "insurance":
            assert dealer == [1] and all(len(h[0]) == 2 for h in hands.values())
            insured.add(e["spot"])
        elif kind == "action":
            spot, h, act = e["spot"], hands[e["spot"], e["hand"]], e["action"]
            assert len(dealer) == 1 and h[2] == "live" and h[1] == 1 and best(h[0]) < 21
            if act == "stand":
                h[2] = "stood"
            elif act == "surrender":
                assert rules.late_surrender and len(h[0]) == 2 and not splits[spot]
                h[2] = "surrendered"
            elif act == "double":
                assert len(h[0]) == 2 and (rules.double_after_split or not splits[spot])
                h[1] = 2
            elif act == "split":
                assert len(h[0]) == 2 and h[0][0] == h[0][1]
                assert rules.resplit_aces or h[0][0] != 1 or not splits[spot]
                splits[spot] += 1
                assert splits[spot] < rules.max_hands
                hands[spot, splits[spot]] = [[h[0].pop()], 1, "live"]
        elif kind == "round_end":
            net = defaultdict(float)
            d, d_bj = best(dealer), len(dealer) == 2 and best(dealer) == 21
            contested = False
            for (spot, _), h in hands.items():
                who, amount = bets[spot]
                t, stake = best(h[0]), amount * h[1]
                assert h[1] == 1 or len(h[0]) == 3
                assert len(h[0]) >= 2
                if h[2] == "surrendered":
                    net[who] -= amount / 2
                elif t > 21:
                    net[who] -= stake
                elif t == 21 and len(h[0]) == 2 and not splits[spot]:
                    net[who] += 0 if d_bj else 1.5 * amount
                elif d_bj:
                    net[who] -= amount
                else:
                    contested = True
                    net[who] += stake * ((d > 21 or t > d) - (d <= 21 and t < d))
            assert d >= 17 or not contested
            for spot in insured:
                who, amount = bets[spot]
                net[who] += amount if d_bj else -amount / 2
            rounds.append((dict(net), dealer, hands))
            bets, phase = {}, "bets"
    return rounds


def table(rules, cls, seats, seed):
    return Table(rules, [Seat(f"P{i}", cls(random.Random(seed * 100 + i), rules)) for i in range(seats)],
                 random.Random(seed))


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("cls", [Monkey, Perfect])
def test_every_round_obeys_the_rules_and_pays_correctly(preset, cls):
    rules = PRESETS[preset]
    t = table(rules, cls, 1 if rules.decks == 1 else 3, 5)
    rounds = referee(t.run(3000), rules)
    assert len(rounds) == 3000
    total = Tally()
    for net, _, _ in rounds:
        total.update(net)
    for s in t.seats:
        assert s.net == pytest.approx(total[s.player_id])


def test_a_full_single_deck_table_does_not_run_out_of_cards():
    """sim.Table.deal would invent cards; the early shuffle keeps sane players clear of that."""
    rules = PRESETS["favourable_1d"]
    referee(table(rules, Perfect, 7, 5).run(5000), rules)


def test_insurance_settlement():
    """Bet 50, insure for 25: +50 on a dealer blackjack, -25 otherwise."""
    class Insurer(Perfect):
        def insure(self, view, total):
            return True

    rules = PRESETS["vegas_6d_s17"]
    t = table(rules, Insurer, 1, 3)
    checked = Tally()
    before = 0
    for _ in range(4000):
        mark = len(t.events)
        t.run(t.round + 1)
        ev = t.events[mark:]
        net, before = t.seats[0].net - before, t.seats[0].net
        if any(e["type"] == "insurance" for e in ev):
            dealer = [POINTS[e["rank"]] for e in ev if e["type"] == "card" and e["to"] == "dealer"]
            mine = [POINTS[e["rank"]] for e in ev if e["type"] == "card" and e["to"] == 1][:2]
            if dealer[1] == 10:          # insured hand breaks even, insured blackjack wins one bet
                assert net == (50 if best(mine) == 21 else 0)
                checked["blackjack"] += 1
            elif best(mine) == 21:
                assert net == 75 - 25
                checked["even"] += 1
    assert checked["blackjack"] > 50 and checked["even"] > 5


def frequencies(rules, rounds, seats, seed=1):
    t = table(rules, Perfect, seats, seed)
    out, cards, naturals, n = Tally(), 0, 0, 0
    while n < rounds:
        t.events = []
        t.run(t.round + 2000)
        for _, dealer, hands in referee([e for e in t.events], rules):
            d_bj = len(dealer) == 2 and best(dealer) == 21
            contested = any(h[2] != "surrendered" and best(h[0]) <= 21 and not (
                best(h[0]) == 21 and len(h[0]) == 2) for h in hands.values())
            if contested or d_bj:
                out["bj" if d_bj else min(best(dealer), 22)] += 1
            naturals += sum(best(h[0]) == 21 and len(h[0]) == 2 and (s, 1) not in hands for (s, k), h in hands.items() if k == 0)
            cards += len(dealer) + sum(len(h[0]) for h in hands.values())
            n += 1
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}, naturals / n / seats, cards / n / (seats + 1), n


def test_dealer_totals_and_blackjack_rate():
    dist, bj, cards, n = frequencies(PRESETS["vegas_6d_s17"], 30000, 5)
    # Six decks, S17, dealer plays out: bust 28.2%, 17 14.5, 18 13.9, 19 13.3, 20 18.0, 21 7.3, blackjack 4.75.
    for key, p in {22: .282, 17: .145, 18: .139, 19: .133, 20: .180, 21: .073, "bj": .0475}.items():
        assert dist[key] == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / n) + 0.004), key
    assert bj == pytest.approx(2 * 24 / 312 * 96 / 311, abs=0.0025)
    assert 2.6 < cards < 2.8


def edge(preset, rounds, seats=5, seed=1, cls=Perfect):
    """House edge in %, its standard error, and player edge by true count."""
    t = table(PRESETS[preset], cls, seats, seed)
    log = defaultdict(list)
    for s in t.seats:
        s.player.log = log
    batch, sums = [], defaultdict(lambda: [0, 0.0, 0.0])
    while t.round < rounds:
        t.events = []
        t.run(t.round + 1000)
        got = 0.0
        k = 0
        for tc, v in log.items():
            a = sums[tc]
            a[0] += len(v)
            a[1] += sum(v)
            a[2] += sum(x * x for x in v)
            got += sum(v)
            k += len(v)
        log.clear()
        batch.append(got / k)
    m = sum(batch) / len(batch)
    se = math.sqrt(sum((x - m) ** 2 for x in batch) / (len(batch) - 1) / len(batch))
    return -100 * m, 100 * se, {k: (100 * v[1] / v[0], 100 * math.sqrt(v[2]) / v[0] * 1.35, v[0]) for k, v in sums.items()}


def test_house_edge_is_roughly_right():
    h, se, by = edge("vegas_6d_s17", 60000)
    assert se < 0.4
    assert abs(h - PUBLISHED["vegas_6d_s17"]) < 4 * se


@slow
@pytest.mark.parametrize("preset", PRESETS)
def test_slow_house_edge(preset):
    h, se, _ = edge(preset, int(os.environ.get("ROUNDS", 1_000_000)), seed=7)
    print(f"\n{preset}: house edge {h:.3f}% +/- {se:.3f}, published about {PUBLISHED[preset]}")
    assert abs(h - PUBLISHED[preset]) < 4 * se + 0.05


@slow
@pytest.mark.parametrize("cls", [Perfect, IndexPlayer])
def test_slow_edge_by_true_count(cls):
    h, se, by = edge("vegas_6d_s17", int(os.environ.get("ROUNDS", 1_000_000)), seed=11, cls=cls)
    print(f"\n{cls.__name__}: house edge {h:.3f}% +/- {se:.3f}")
    for k in range(-6, 8):
        print(f"  TC {k:+d}: player edge {by[k][0]:+.2f}% +/- {by[k][1]:.2f}  ({by[k][2]} hands)")
    pts = [(k, *by[k][:2]) for k in range(-4, 6)]
    w = [1 / s ** 2 for _, _, s in pts]
    mx = sum(a * k for a, (k, _, _) in zip(w, pts)) / sum(w)
    my = sum(a * y for a, (_, y, _) in zip(w, pts)) / sum(w)
    slope = sum(a * (k - mx) * (y - my) for a, (k, y, _) in zip(w, pts)) / sum(a * (k - mx) ** 2 for a, (k, _, _) in zip(w, pts))
    print(f"  slope {slope:.3f}% per count, {my - slope * mx:+.3f}% at zero")
    assert 0.4 < slope < 0.65
