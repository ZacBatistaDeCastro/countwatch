"""Phantom counts and the z scores built on them.

Long measurements: COUNTWATCH_SLOW=1 python -m pytest tests -k slow -s
"""

import os
import random

import numpy as np
import pytest

from countwatch import features as ft
from countwatch.errors import ErrorModel, inject
from countwatch.features import F, features, phantom_counts
from countwatch.players import ORDINARY, Player, make_player, random_ordinary
from countwatch.rules import PRESETS, Rules
from countwatch.sim import Seat, Table
from countwatch.tracker import PlayerLog, run

slow = pytest.mark.skipif(not os.environ.get("COUNTWATCH_SLOW"), reason="set COUNTWATCH_SLOW=1 to run")
Z = ("z_bets", "z_money", "z_presence")


# -- innocent players the detector was not built around -----------------------
class Oscar(Player):
    """Oscar's grind: up one unit after a win, until one unit ahead on the cycle."""
    cycle, unit = 0.0, 1

    def raw_bet(self, view):
        return self.base * self.unit

    def result(self, net, view):
        super().result(net, view)
        self.cycle += net / self.base
        if self.cycle >= 1:
            self.cycle, self.unit = 0.0, 1
        elif net > 0:
            self.unit = min(self.unit + 1, max(1, int(1 - self.cycle)))


class Labouchere(Player):
    def __init__(self, *a):
        super().__init__(*a)
        self.line = [1, 2, 3, 4]

    def raw_bet(self, view):
        self.line = self.line if self.line and len(self.line) < 25 else [1, 2, 3, 4]
        return self.base * (self.line[0] + (self.line[-1] if len(self.line) > 1 else 0))

    def result(self, net, view):
        super().result(net, view)
        if net > 0:
            self.line = self.line[1:-1]
        elif net < 0:
            self.line.append(round(self.last_bet / self.base))


class OneThreeTwoSix(Player):
    def raw_bet(self, view):
        return self.base * (1, 3, 2, 6)[self.wins % 4]


class Bankroll(Player):
    """Bets a fixed share of what is in front of him."""
    def raw_bet(self, view):
        return self.base * max(0.2, 1 + self.net / (15 * self.base))


class LastTotal(Player):
    """Raises after his own last hand was made of small cards (own cards only)."""
    mine = ()

    def play(self, view, total, *a):
        self.mine = total
        return super().play(view, total, *a)

    def raw_bet(self, view):
        up = bool(self.mine) and self.mine <= 12
        self.mine = 0
        return self.base * (3 if up else 1)


class AfterDealerBust(Player):
    """Raises after a dealer bust. The test table tells him when that happened."""
    bust = False

    def raw_bet(self, view):
        return self.base * (3 if self.bust else 1)


class AfterBlackjack(Player):
    """Raises after his own blackjack."""
    def raw_bet(self, view):
        return self.base * (4 if self.last == 1.5 * self.last_bet else 1)


class LongWave(Player):
    """Bet level is a slow random walk with no reason behind it."""
    level = 0.0

    def raw_bet(self, view):
        self.level = 0.98 * self.level + self.rng.gauss(0, 0.2)
        return self.base * 2 * np.exp(self.level)


INVENTED = {"oscar": Oscar, "labouchere": Labouchere, "1-3-2-6": OneThreeTwoSix, "bankroll": Bankroll,
            "own_small_cards": LastTotal, "after_dealer_bust": AfterDealerBust, "after_blackjack": AfterBlackjack,
            "long_wave": LongWave}


class BustTable(Table):
    """Tells AfterDealerBust players how the last dealer hand ended."""

    def play_round(self):
        mark = len(self.events)
        done = super().play_round()
        d = [e["rank"] for e in self.events[mark:] if e["type"] == "card" and e["to"] == "dealer"]
        t = sum(1 if r == "A" else 10 if r in "TJQK" else int(r) for r in d)
        for s in self.seats:
            if isinstance(s.player, AfterDealerBust):
                s.player.bust = t > 21
        return done


def play(kind, seed, preset, rounds=200, errors=None, seats=3):
    rng = random.Random(seed)
    rules = PRESETS[preset]
    p = INVENTED[kind](rng, rules) if kind in INVENTED else make_player(kind, rng, rules)
    t = BustTable(rules, [Seat("P1", p)] + [Seat(f"P{i}", random_ordinary(rng, rules)) for i in range(2, seats + 1)], rng)
    events = t.run(rounds)
    if errors:
        events = list(inject(events, errors, random.Random(seed + 1)))
    return run(events), rules


def end_z(kind, seeds, preset="vegas_6d_s17", **kw):
    """Last-hand z scores, one line per session."""
    out = []
    for seed in seeds:
        tracker, rules = play(kind, seed, preset, **kw)
        X, _ = features(tracker.logs["P1"], rules.decks)
        out.append(X[-1, [F[z] for z in Z]])
    return np.array(out)


# -- phantom counts against real ones -----------------------------------------
def real_counts(rules, shoes, seed=0, seats=3):
    """True count before each deal, one line per shoe, with the depths."""
    from countwatch.count import HI_LO, RANK_INDEX
    rng = random.Random(seed)
    t = Table(rules, [Seat(f"P{i}", make_player("flat", rng, rules)) for i in range(seats)], rng)
    tc, depth = [], []
    while len(tc) <= shoes:
        t.events = []
        t.run(t.round + 500)
        for e in t.events:
            if e["type"] == "shuffle":
                running = read = 0
                tc.append([])
                depth.append([])
            elif e["type"] == "card" and tc:
                running += HI_LO[RANK_INDEX[e["rank"]]]
                read += 1
            elif e["type"] == "deal_start" and tc:
                tc[-1].append(running / (rules.decks - read / 52))
                depth[-1].append(read)
    return tc[:shoes], depth[:shoes]


def compare_counts(decks, shoes, penetration=0.75):
    """Real against phantom: per round index, sd and lag correlations.

    Each line is (round, mean depth, mean real, sd real, sd phantom,
    lag-1 correlation real, phantom, lag-3 real, phantom, shoes).
    """
    pen = 0.6 if decks == 1 else penetration
    tc, depth = real_counts(Rules(decks=decks, penetration=pen), shoes)
    n = np.array([len(x) for x in tc])
    flat = np.concatenate([np.array(x, float) for x in depth])
    ph = phantom_counts(flat, np.repeat(np.arange(len(tc)), n), decks)[:, :32]
    start = np.r_[0, np.cumsum(n)[:-1]]
    out = []
    for k in range(1, int(np.quantile(n, 0.05))):
        has = np.flatnonzero(n > k)
        r = np.array([tc[i] [k] for i in has])
        p = ph[start[has] + k]
        line = [k, flat[start[has] + k].mean(), r.mean(), r.std(), np.sqrt((p ** 2).mean())]
        for lag in (1, 3):
            if k > lag:
                r0 = np.array([tc[i][k - lag] for i in has])
                p0 = ph[start[has] + k - lag]
                line += [np.corrcoef(r, r0)[0, 1], (p * p0).mean() / np.sqrt((p ** 2).mean() * (p0 ** 2).mean())]
            else:
                line += [np.nan, np.nan]
        out.append(line + [len(has)])
    return np.array(out)


@pytest.mark.parametrize("decks", [1, 2, 6, 8])
def test_phantom_counts_look_like_real_ones(decks):
    a = compare_counts(decks, 1500)
    assert np.allclose(a[:, 3] / a[:, 4], 1, atol=0.09)
    lagged = a[a[:, 0] > 3]
    assert np.allclose(lagged[:, 5], lagged[:, 6], atol=0.06)
    assert np.allclose(lagged[:, 7], lagged[:, 8], atol=0.10)


# -- z scores of innocent players ---------------------------------------------
def test_phantoms_restart_every_shoe_and_never_look_ahead():
    depth, shoe = np.array([0, 20, 40, 0, 30]), np.array([1, 1, 1, 2, 2])
    p = phantom_counts(depth, shoe, 6)
    assert np.all(p[[0, 3]] == 0) and p.shape == (5, ft.PHANTOMS)
    assert np.array_equal(p[:4], phantom_counts(depth[:4], shoe[:4], 6))
    assert np.isfinite(phantom_counts(np.array([0, 52]), np.array([1, 1]), 1)).all()


def test_long_sessions_keep_earlier_features():
    """The noise table grows past 4096 rounds; that must not change earlier lines."""
    n = 4200
    depth, shoe = np.tile(np.arange(20) * 11, n // 20), np.repeat(np.arange(n // 20), 20)
    short = phantom_counts(depth[:4000], shoe[:4000], 6)
    assert np.array_equal(phantom_counts(depth, shoe, 6)[:4000], short)


def test_innocent_long_memory_styles_are_calibrated():
    z = np.concatenate([end_z(k, range(300, 312), rounds=150) for k in
                        ("oscar", "labouchere", "1-3-2-6", "bankroll", "long_wave", "martingale", "tilter", "late_shoe")])
    for i, name in enumerate(Z[:2]):
        assert abs(z[:, i].mean()) < 0.35, name
        assert 0.8 < z[:, i].std() < 1.25, name
        assert z[:, i].max() < 4, name


def test_a_counter_stands_out():
    z = end_z("counter_1_8", range(20))
    assert np.median(z[:, 0]) > 3


def test_flat_bettor_has_no_bet_evidence():
    log = PlayerLog("A", rows=[[1, 50, tc, 10 * i, 0, 1, i, 1, 0] for i, tc in enumerate((0, 2, -1, 4, 5))])
    X, idx = features(log, 6)
    assert list(idx) == [0, 1, 2, 3, 4]
    assert not X[:, [F[z] for z in Z]].any()
    assert features(PlayerLog("B"), 6)[0].shape == (0, len(ft.NAMES))


def test_perfect_player_always_takes_the_usual_option():
    """The tracker's idea of the usual play must match the strategy table."""
    for preset in ("vegas_6d_s17", "strip_6d_h17", "vegas_2d_h17", "favourable_2d_s17"):
        rng = random.Random(11)
        p = make_player("flat", rng, PRESETS[preset])
        p.p_error, p.stands_16, p.p_insure = 0, False, 0
        log = run(Table(PRESETS[preset], [Seat("P1", p)], rng).run(600)).logs["P1"]
        assert len(log.decisions) > 60
        assert all(d.high == d.usual for d in log.decisions), preset


def perfect_plays_llr(preset, sessions, rounds=300):
    """Highest plays_llr reached by flat bettors who never leave basic strategy."""
    peak = []
    for seed in range(sessions):
        rng = random.Random(seed)
        p = make_player("flat", rng, PRESETS[preset])
        p.p_error, p.stands_16 = 0, False
        t = Table(PRESETS[preset], [Seat("P1", p), Seat("P2", random_ordinary(rng, PRESETS[preset]))], rng)
        X, _ = features(run(t.run(rounds)).logs["P1"], PRESETS[preset].decks)
        peak.append(X[:, F["plays_llr"]].max())
    return np.array(peak)


def test_perfect_basic_strategy_is_not_evidence_of_counting():
    assert (perfect_plays_llr("vegas_6d_h17", 25) >= 1.5).mean() < 0.05


def test_late_shoe_bettor_is_calibrated_when_the_camera_misses_court_cards():
    z = end_z("late_shoe", range(5000, 5030), "favourable_6d_deep", errors=ErrorModel(.05, .05, .1, 2))
    assert z[:, 0].mean() < 0.5


# -- long runs ----------------------------------------------------------------
@slow
def test_slow_phantom_table():
    for decks, shoes in ((1, 20000), (2, 10000), (6, 6000), (8, 5000)):
        a = compare_counts(decks, shoes)
        k = a[:, 0] > 1
        print(f"\n{decks} decks, {shoes} shoes: sd real/phantom {np.min(a[:, 3] / a[:, 4]):.3f} to "
              f"{np.max(a[:, 3] / a[:, 4]):.3f}, largest lag-1 correlation gap {np.abs(a[k, 5] - a[k, 6]).max():.3f}, "
              f"largest mean {np.abs(a[:, 2]).max():.3f}")


@slow
@pytest.mark.parametrize("preset", ["vegas_6d_s17", "vegas_2d_h17", "vegas_8d_h17"])
def test_slow_z_table(preset):
    """Mean / sd / share above 3 for each score and style."""
    for kind in list(ORDINARY) + list(INVENTED):
        z = end_z(kind, range(1000, 1000 + int(os.environ.get("SESSIONS", 250))), preset)
        print(f"\n{kind:18s}" + "  ".join(f"{n[2:]} {c.mean():+.2f}/{c.std():.2f}/{(c > 3).mean():.1%}"
                                          for n, c in zip(Z, z.T)), end="")


@slow
def test_slow_perfect_basic_players():
    for preset in ("vegas_6d_h17", "vegas_6d_s17", "vegas_2d_h17"):
        peak = perfect_plays_llr(preset, 150)
        print(f"\n{preset}: peak plays_llr mean {peak.mean():.2f}, share at 1.5 or more {(peak >= 1.5).mean():.0%}")
