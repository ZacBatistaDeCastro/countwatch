"""Basic strategy and index plays against an independent expected value solver.

The solver below shares no code with countwatch.strategy. It removes the
player's two cards and the dealer's upcard from an N-deck shoe, then draws from
what is left with replacement, conditional on no dealer blackjack. That is
exact to about 0.002 of a bet for two or more decks. `exact_ev` removes every
card as it is drawn and settles the close calls.
"""

from functools import lru_cache

import pytest

from countwatch.rules import PRESETS, Rules
from countwatch.strategy import INDEX_PLAYS, INSURANCE_INDEX, SURRENDER_INDEX, TEN_SPLIT_INDEX, basic, hand_value, with_indices

CARDS = range(1, 11)        # 1 is an ace, 10 is any ten


def shoe(decks, removed=()):
    n = [0] + [4 * decks] * 9 + [16 * decks]
    for c in removed:
        n[c] -= 1
    return tuple(n)


def add(total, soft, c):
    """Add a card to a (total, soft) hand."""
    total += c
    if c == 1 and total <= 11:
        return total + 10, True
    if total > 21 and soft:
        return total - 10, False
    return total, soft


@lru_cache(None)
def dealer(n, up, h17):
    """{final total: probability}, 22 for a bust, given no dealer blackjack."""
    size = sum(n)

    @lru_cache(None)
    def go(total, soft):
        if total > 21:
            return {22: 1.0}
        if total > 17 or (total == 17 and not (soft and h17)):
            return {total: 1.0}
        out = {}
        for c in CARDS:
            for t, p in go(*add(total, soft, c)).items():
                out[t] = out.get(t, 0) + p * n[c] / size
        return out

    bad = 10 if up == 1 else 1 if up == 10 else 0
    out = {}
    for c in CARDS:
        if c != bad:
            for t, p in go(*add(*add(0, False, up), c)).items():
                out[t] = out.get(t, 0) + p * n[c] / (size - (n[bad] if bad else 0))
    return out


class Solver:
    """Expected values for one composition and upcard."""

    def __init__(self, n, up, rules):
        self.n, self.up, self.rules, self.size = n, up, rules, sum(n)
        self.d = dealer(n, up, rules.dealer_hits_soft_17)
        self.memo = {}

    def stand(self, total):
        if total > 21:
            return -1.0
        return sum(p * (1 if t > 21 or t < total else 0 if t == total else -1) for t, p in self.d.items())

    def hit(self, total, soft):
        key = total, soft
        if key not in self.memo:
            ev = 0.0
            for c in CARDS:
                t, s = add(total, soft, c)
                ev += self.n[c] / self.size * (-1.0 if t > 21 else max(self.stand(t), self.hit(t, s)) if t < 21
                                               else self.stand(t))
            self.memo[key] = ev
        return self.memo[key]

    def double(self, total, soft):
        return 2 * sum(self.n[c] / self.size * self.stand(add(total, soft, c)[0]) for c in CARDS)

    def split(self, p, left=2):
        """Two hands, with up to `left` further splits along the way."""
        one = add(0, False, p)
        ev = 0.0
        for c in CARDS:
            t, s = add(*one, c)
            if p == 1:
                v = self.stand(t)
            else:
                v = max(self.stand(t), self.hit(t, s)) if t < 21 else self.stand(t)
                if self.rules.double_after_split and t < 21:
                    v = max(v, self.double(t, s))
            if c == p and left and (p != 1 or self.rules.resplit_aces):
                v = max(v, self.split(p, left - 1))
            ev += self.n[c] / self.size * v
        return 2 * ev

    def options(self, a, b, double=True, split=True, surrender=True):
        t, s = add(*add(0, False, a), b)
        out = {"S": self.stand(t), "H": self.hit(t, s)}
        if double:
            out["D"] = self.double(t, s)
        if split and a == b:
            out["P"] = self.split(a)
        if surrender and self.rules.late_surrender:
            out["R"] = -0.5
        return out


def cell_hands(kind, total):
    """Two-card hands (without tens as aces) that make up a strategy cell."""
    if kind == "pair":
        return [(total, total)]
    if kind == "soft":
        return [(1, total - 11)]
    return [(a, total - a) for a in range(2, 11) if a < total - a <= 10] or [(total // 2, total // 2)]


CELLS = ([("hard", t) for t in range(5, 20)] + [("soft", t) for t in range(13, 21)]
         + [("pair", c) for c in CARDS])


def cell_evs(kind, total, up, rules, removed=(), **allow):
    out, weight = {}, 0
    base = shoe(rules.decks, removed + (up,))
    for a, b in cell_hands(kind, total):
        w = base[a] * base[b]
        n = list(base)
        n[a] -= 1
        n[b] -= 1
        for act, ev in Solver(tuple(n), up, rules).options(a, b, split=kind == "pair", **allow).items():
            out[act] = out.get(act, 0) + w * ev
        weight += w
    return {k: v / weight for k, v in out.items()}


def repo_play(kind, total, up, rules, double=True, surrender=True):
    v = {1: 11}.get(total, total)
    pair = v if kind == "pair" else 0
    t, soft = hand_value([v, v]) if pair else (total, kind == "soft")
    return basic(t, soft, pair, 11 if up == 1 else up, rules, double, bool(pair),
                 surrender and rules.late_surrender)


def disagreements(rules, **allow):
    """Cells where the table's play is not the solver's best: (cell, up, table, best, cost)."""
    out = []
    for kind, total in CELLS:
        for up in CARDS:
            ev = cell_evs(kind, total, up, rules, **allow)
            best = max(ev, key=ev.get)
            mine = repo_play(kind, total, up, rules, **allow)
            if mine != best:
                out.append((f"{kind} {total}", up, mine, best, round(ev[best] - ev[mine], 4)))
    return out


# -- every card removed as it is drawn ---------------------------------------
def exact_ev(a, b, up, rules):
    """EV of S, H, D and P (no resplit) with no replacement anywhere."""
    h17 = rules.dealer_hits_soft_17
    bad = 10 if up == 1 else 1 if up == 10 else 0

    def less(n, c):
        return n[:c] + (n[c] - 1,) + n[c + 1:]

    @lru_cache(None)
    def settle(n, total, soft, first):
        if total > 21:
            return {22: 1.0}
        if not first and (total > 17 or (total == 17 and not (soft and h17))):
            return {total: 1.0}
        size = sum(n) - (n[bad] if first and bad else 0)
        out = {}
        for c in CARDS:
            if n[c] and not (first and c == bad):
                for t, p in settle(less(n, c), *add(total, soft, c), False).items():
                    out[t] = out.get(t, 0) + p * n[c] / size
        return out

    @lru_cache(None)
    def stand(n, total):
        d = settle(n, *add(0, False, up), True)
        return sum(p * (1 if t > 21 or t < total else 0 if t == total else -1) for t, p in d.items())

    def draws(n):
        """Next-card chances given that the hole card is not `bad`."""
        size = sum(n)
        for c in CARDS:
            if not n[c]:
                continue
            p = n[c] / size
            if bad:
                k = n[bad]
                p = k / (size - 1) if c == bad else n[c] * (size - 1 - k) / ((size - 1) * (size - k))
            yield c, p

    @lru_cache(None)
    def hit(n, total, soft):
        ev = 0.0
        for c, p in draws(n):
            t, s = add(total, soft, c)
            m = less(n, c)
            ev += p * (-1.0 if t > 21 else stand(m, t) if t == 21 or (t > 17 and not s)
                       else max(stand(m, t), hit(m, t, s)))
        return ev

    def double(n, total, soft):
        return 2 * sum(p * (-1.0 if (t := add(total, soft, c)[0]) > 21 else stand(less(n, c), t))
                       for c, p in draws(n))

    n = shoe(rules.decks, (a, b, up))
    hand = add(*add(0, False, a), b)
    out = {"S": stand(n, hand[0]), "H": hit(n, *hand), "D": double(n, *hand)}
    if a == b and a != 1:
        ev = 0.0
        for c, p in draws(n):
            t, s = add(*add(0, False, a), c)
            m = less(n, c)
            v = max(stand(m, t), hit(m, t, s) if t < 21 else -1)
            if rules.double_after_split:
                v = max(v, double(m, t, s))
            ev += p * v
        out["P"] = 2 * ev
    return out


# -- the table ----------------------------------------------------------------
H17 = Rules(dealer_hits_soft_17=True)
SHOES = {**{k: PRESETS[k] for k in ("vegas_6d_s17", "vegas_6d_h17", "vegas_8d_h17")}, "6d_h17_ls": H17}
TWO_DECKS = {"2d_s17": PRESETS["favourable_2d_s17"], "2d_h17": PRESETS["vegas_2d_h17"],
             "2d_h17_ls": H17.with_(decks=2)}


def test_the_solver_knows_known_numbers():
    d = dealer(shoe(6, (6,)), 6, False)
    assert d[22] == pytest.approx(0.42, abs=0.01)           # dealer busts about 42% with a six up
    assert dealer(shoe(6, (10,)), 10, False)[20] == pytest.approx(0.37, abs=0.01)
    s = Solver(shoe(6, (10, 6, 10)), 10, Rules())
    assert s.stand(16) == pytest.approx(-0.54, abs=0.01) and s.hit(16, False) == pytest.approx(-0.54, abs=0.01)
    assert Solver(shoe(6, (1, 1, 6)), 6, Rules()).split(1) > 0.6


@pytest.mark.parametrize("name", SHOES)
def test_shoe_games_match_the_solver_in_every_cell(name):
    assert disagreements(SHOES[name]) == []
    assert disagreements(SHOES[name], double=False, surrender=False) == []


@pytest.mark.parametrize("name", TWO_DECKS)
def test_two_deck_games_differ_only_in_close_calls(name):
    """The approximate solver disagrees in a few cells; exact dealing backs the table or shows a dead heat."""
    rules = TWO_DECKS[name]
    cells = disagreements(rules)
    assert {(c, up) for c, up, *_ in cells} <= {("hard 11", 1), ("soft 14", 4), ("soft 17", 2), ("pair 6", 7), ("pair 7", 8)}
    assert all(cost < 0.01 for *_, cost in cells)
    for a, up in ((6, 7), (7, 8)):
        ev = exact_ev(a, a, up, rules)
        assert ev["P"] > max(ev["H"], ev["S"])
    for a, up in ((3, 4), (6, 2)):
        ev = exact_ev(1, a, up, rules)
        assert abs(ev["H"] - ev["D"]) < 0.002
    n = shoe(2, (1,))
    hands = [(2, 9), (3, 8), (4, 7), (5, 6)]
    gain = sum(n[a] * n[b] * (e["D"] - e["H"]) for a, b in hands for e in [exact_ev(a, b, 1, rules)])
    assert gain > 0


def test_single_deck_table_is_the_two_deck_one():
    """Not in the training mix. The table misses the single-deck plays, worth little in total."""
    cells = disagreements(PRESETS["favourable_1d"])
    assert max(cost for *_, cost in cells) < 0.03
    assert {("hard 8", 6), ("pair 4", 6), ("soft 14", 4)} <= {(c, up) for c, up, *_ in cells}


# -- index plays --------------------------------------------------------------
# Schlesinger, Blackjack Attack: Illustrious 18 and Fab 4, multi-deck S17.
ILLUSTRIOUS = {(16, 10): 0, (15, 10): 4, (10, 10): 4, (12, 3): 2, (12, 2): 3, (11, 11): 1, (9, 2): 1, (10, 11): 4,
               (9, 7): 3, (16, 9): 5, (13, 2): -1, (12, 4): 0, (12, 5): -2, (12, 6): -1, (13, 3): -2}
FAB_4 = {(14, 10): 3, (15, 10): 0, (15, 9): 2, (15, 11): 1}


def test_indices_are_the_published_ones():
    assert {k: v[0] for k, v in INDEX_PLAYS.items()} == ILLUSTRIOUS
    assert INSURANCE_INDEX == 3 and TEN_SPLIT_INDEX == {5: 5, 6: 4} and SURRENDER_INDEX == FAB_4


def tilted(tc, decks=3):
    """Unseen cards at a given true count, extra highs spread over ace to king."""
    n = [0.0] + [4.0 * decks] * 9 + [16.0 * decks]
    move = tc * decks / 2
    for c in range(2, 7):
        n[c] -= move / 5
    n[1] += move / 5
    n[10] += move * 4 / 5
    return tuple(n)


def crossing(total, up, a, b, rules=Rules()):
    """True count at which action `a` overtakes `b`."""
    u = 1 if up == 11 else up

    def gain(tc):
        s = Solver(tilted(tc), u, rules)
        ev = {"S": s.stand(total), "H": s.hit(total, False), "D": s.double(total, False), "R": -0.5}
        return ev[a] - (ev[b] if b != "best" else max(ev["S"], ev["H"]))
    lo, hi = -8.0, 12.0
    assert gain(lo) < 0 < gain(hi)
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if gain(mid) > 0 else (mid, hi)
    return (lo + hi) / 2


def test_indices_agree_with_the_solver():
    got = {k: crossing(*k, high, low) for k, (_, high, low) in INDEX_PLAYS.items()}
    got_r = {k: crossing(*k, "R", "best") for k in SURRENDER_INDEX}
    for k, x in got.items():
        assert abs(x - INDEX_PLAYS[k][0]) < 1.3, (k, x)
    for k, x in got_r.items():
        assert abs(x - SURRENDER_INDEX[k]) < 1.3, (k, x)
    # Insurance pays when more than a third of the unseen cards are tens.
    assert tilted(3)[10] / sum(tilted(3)) == pytest.approx(1 / 3, abs=0.01)


def test_with_indices_uses_the_count():
    r = PRESETS["vegas_6d_h17"]
    for (total, up), (idx, high, low) in INDEX_PLAYS.items():
        if (total, up) == (11, 11):
            continue            # always doubled against an ace when the dealer hits soft 17
        assert with_indices(total, False, 0, up, r, True, False, False, idx) == high
        assert with_indices(total, False, 0, up, r, True, False, False, idx - 0.01) == low
    s = Rules()
    for (total, up), idx in SURRENDER_INDEX.items():
        assert with_indices(total, False, 0, up, s, True, False, True, idx) == "R"
        assert with_indices(total, False, 0, up, s, True, False, True, idx - 0.01) != "R"
    assert with_indices(20, False, 10, 6, r, True, True, False, 4) == "P"
    assert with_indices(16, False, 8, 10, r, True, True, False, -5) == "P"


@pytest.mark.parametrize("cards,value", [([11, 11], (12, True)), ([11, 6], (17, True)), ([11, 6, 10], (17, False)),
                                         ([11, 11, 11, 8], (21, True)), ([10, 9, 5], (24, False)), ([11, 10], (21, True))])
def test_hand_value(cards, value):
    assert hand_value(cards) == value
