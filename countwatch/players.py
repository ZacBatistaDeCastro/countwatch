"""Simulated players: ordinary gamblers, solo counters and a team big player.

Labels are only ever used to train and to score. The detector sees events.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .count import HI_LO
from .rules import Rules
from .strategy import INSURANCE_INDEX, basic, with_indices


@dataclass
class TableView:
    """What a player can see when making a choice."""

    rules: Rules
    rng: random.Random
    seen: list[int] = field(default_factory=lambda: [0] * 13)
    cards_out: int = 0
    shoe: int = 0
    shoe_round: int = 0
    last_round_seen: list[int] = field(default_factory=lambda: [0] * 13)
    alone: bool = False      # nobody else is playing, so sitting out stops the game

    @property
    def decks_left(self) -> float:
        return max(self.rules.decks - self.cards_out / 52, 0.25)

    def count(self, tags) -> float:
        return sum(n * t for n, t in zip(self.seen, tags))


def chip_round(amount: float, lo: float, hi: float) -> int:
    """Round to a stack a person would really put out."""
    if amount < 50:
        step = 5
    elif amount < 500:
        step = 25
    else:
        step = 100
    if lo < 5:
        step = 1
    return int(min(max(round(amount / step) * step, lo), hi))


# --------------------------------------------------------------------------
# Ordinary players
# --------------------------------------------------------------------------

class Player:
    kind = "flat"
    is_counter = False
    group = "ordinary"

    def __init__(self, rng: random.Random, rules: Rules, base: float | None = None):
        self.rng = rng
        self.rules = rules
        lo = rules.min_bet
        self.base = base or chip_round(lo * rng.choice([1, 1, 1, 1.5, 2, 2, 3, 4, 6]), lo, rules.max_bet)
        self.cap = min(rules.max_bet, self.base * rng.choice([4, 6, 8, 12, 20]))
        self.wins = self.losses = 0
        self.last = 0.0          # last net result in units of the bet
        self.last_bet = float(self.base)
        self.shoe_net = 0.0
        self.net = 0.0
        self.rounds = 0
        # Playing skill: chance of a mistake per decision, plus fixed habits.
        self.p_error = max(0.0, rng.choice([0.0, 0.01, 0.03, 0.08, 0.15]))
        self.stands_16 = rng.random() < 0.25
        self.p_insure = rng.choice([0.0, 0.0, 0.05, 0.2, 0.4, 1.0])
        self.insures_good_only = rng.random() < 0.3
        self.p_sit = rng.choice([0, 0, 0, 0.01, 0.03])
        self.sit_after_losses = rng.random() < 0.1

    # -- hooks ------------------------------------------------------------
    def present(self, view: TableView) -> str:
        """'play', 'sit' (stay, no bet) or 'away' (not at the table)."""
        if self.rng.random() < self.p_sit:
            return "sit"
        if self.sit_after_losses and self.losses >= 4 and self.rng.random() < 0.3:
            return "sit"
        return "play"

    def raw_bet(self, view: TableView) -> float:
        return self.base

    def bets(self, view: TableView) -> list[int]:
        b = chip_round(self.raw_bet(view), self.rules.min_bet, self.cap)
        self.last_bet = float(b)
        return [b]

    def insure(self, view: TableView, total: int) -> bool:
        if self.insures_good_only and total < 19:
            return False
        return self.rng.random() < self.p_insure

    def play(self, view, total, soft, pair, up, can_double, can_split, can_surrender) -> str:
        if self.stands_16 and total == 16 and not soft and not pair:
            return "S"
        act = basic(total, soft, pair, up, self.rules, can_double, can_split, can_surrender)
        if self.p_error and self.rng.random() < self.p_error:
            if act == "S" and total < 17:
                return "H"
            if act in "HR" and total >= 12:
                return "S"
            if act == "D":
                return "H"
            if act == "P" and total < 20:
                return "S" if total >= 14 else "H"
        return act

    def result(self, net: float, view: TableView) -> None:
        """`net` is chips won or lost on the round."""
        self.rounds += 1
        self.net += net
        self.shoe_net += net
        self.last = net
        if net > 0:
            self.wins += 1
            self.losses = 0
        elif net < 0:
            self.losses += 1
            self.wins = 0

    def shuffled(self, view: TableView) -> None:
        self.shoe_net = 0.0


class Flat(Player):
    kind = "flat"

    def raw_bet(self, view):
        if self.rng.random() < 0.03:
            self.base = chip_round(self.base * self.rng.choice([0.5, 0.75, 1.5, 2]), self.rules.min_bet, self.cap)
        return self.base


class RandomBettor(Player):
    kind = "random"

    def __init__(self, *a, sd=None, **k):
        super().__init__(*a, **k)
        self.sd = sd or self.rng.uniform(0.2, 0.6)
        self.sticky = self.rng.choice([0, 0.3, 0.7, 0.9])   # keeps the same bet out of habit
        self.current = self.base * 1.5

    def raw_bet(self, view):
        if self.rng.random() >= self.sticky:
            self.current = self.base * 1.5 * math.exp(self.rng.gauss(0, self.sd))
        return self.current


class Erratic(RandomBettor):
    kind = "erratic"

    def __init__(self, *a, **k):
        super().__init__(*a, sd=0.9, **k)


class WinPresser(Player):
    kind = "win_presser"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p_up = self.rng.uniform(0.25, 1.0)
        self.factor = self.rng.choice([1.5, 2.0])
        self.p_reset = self.rng.uniform(0.5, 1.0)
        self.current = float(self.base)

    def raw_bet(self, view):
        if self.last > 0 and self.rng.random() < self.p_up:
            self.current = min(self.current * self.factor, self.cap)
        elif self.last < 0 and self.rng.random() < self.p_reset:
            self.current = self.base
        return self.current


class LossChaser(WinPresser):
    kind = "loss_chaser"

    def raw_bet(self, view):
        if self.last < 0 and self.rng.random() < self.p_up:
            self.current = min(self.current * self.factor, self.cap)
        elif self.last > 0 and self.rng.random() < self.p_reset:
            self.current = self.base
        return self.current


class Martingale(Player):
    kind = "martingale"

    def raw_bet(self, view):
        steps = min(self.losses, int(math.log2(max(self.cap / self.base, 1))))
        return self.base * 2 ** steps


class Paroli(Player):
    kind = "paroli"

    def raw_bet(self, view):
        return self.base * 2 ** (self.wins % 4)


class DAlembert(Player):
    kind = "dalembert"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.level = 1

    def raw_bet(self, view):
        if self.last < 0:
            self.level += 1
        elif self.last > 0:
            self.level = max(1, self.level - 1)
        return self.base * self.level


class Tilter(Player):
    """Bets drift up the longer the session goes and the deeper the hole."""
    kind = "tilter"

    def raw_bet(self, view):
        return self.base * (1 + self.rounds / 80 + max(0.0, -self.net / (20 * self.base)))


class ShoeProfit(Player):
    """Presses while ahead in the current shoe, resets on the shuffle."""
    kind = "shoe_profit"

    def raw_bet(self, view):
        return self.base * (1 + max(0.0, self.shoe_net / (3 * self.base)))


class LateShoe(Player):
    """Bets small early in the shoe and more towards the end, count ignored."""
    kind = "late_shoe"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.mult = self.rng.uniform(1.5, 5)

    def raw_bet(self, view):
        depth = view.cards_out / (view.rules.decks * 52 * view.rules.penetration)
        return self.base * (1 + (self.mult - 1) * min(1.0, depth) ** 2)


class TensDue(Player):
    """Not a counter, but bets more after a round with few tens showing.

    This hunch is a crude one-round count, so it is the hardest innocent case.
    """
    kind = "tens_due"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.mult = self.rng.uniform(1.5, 3)

    def raw_bet(self, view):
        n = sum(view.last_round_seen)
        if n and view.shoe_round and sum(view.last_round_seen[9:]) / n < 0.2:
            return self.base * self.mult
        return self.base


class Hunch(Player):
    """Changes stakes on a feeling and stays at the new level for a while.

    Slow drift like this lines up with a slow-moving count by luck, which is
    what fools a plain correlation.
    """
    kind = "hunch"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p_move = self.rng.uniform(0.05, 0.4)
        self.top = self.rng.choice([3, 4, 6, 8, 12])
        self.p_low = self.rng.uniform(0.2, 0.7)
        self.cap = min(self.rules.max_bet, self.base * self.top)
        self.level = 1.0

    def raw_bet(self, view):
        if self.rng.random() < self.p_move:
            self.level = 1.0 if self.rng.random() < self.p_low else self.rng.uniform(1, self.top)
        return self.base * self.level


class Oscar(Player):
    """Oscar's grind: one unit more after a win until the series is one unit up."""
    kind = "oscar"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.level, self.series = 1, 0.0

    def raw_bet(self, view):
        return self.base * self.level

    def result(self, net, view):
        super().result(net, view)
        self.series += net / self.base
        if self.series >= 1:
            self.level, self.series = 1, 0.0
        elif net > 0:
            self.level += 1


class CardMemory(Player):
    """Hunch bettor whose feeling about the cards fades over a few rounds."""
    kind = "card_memory"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.keep = self.rng.uniform(0.3, 0.85)        # share remembered each round
        self.p_act = self.rng.choice([1, 1, 0.6, 0.3])
        self.scale = self.rng.uniform(4, 10)
        self.top = self.rng.uniform(1.5, 6)
        self.cap = min(self.rules.max_bet, self.base * 8)
        self.memory, self.before, self.level = 0.0, 0.0, 1.0

    def shuffled(self, view):
        super().shuffled(view)
        self.memory = self.before = 0.0

    def raw_bet(self, view):
        now = view.count(HI_LO)
        self.memory = self.memory * self.keep + now - self.before
        self.before = now
        if self.rng.random() < self.p_act:
            self.level = 1 + (self.top - 1) * min(1.0, max(0.0, self.memory / self.scale))
        return self.base * self.level


class Doubler(Player):
    """Heavy loss chaser. Rates are from real online dice bets, not blackjack
    (research notes, 23 December 2026): raises after 45% of losses, usually to double."""
    kind = "doubler"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p_up = self.rng.choice([0.1, 0.45, 0.6, 0.9])
        self.current = float(self.base)

    def raw_bet(self, view):
        u = self.rng.random()
        if self.last < 0:
            self.current *= 2 if u < self.p_up else 0.5 if u > 0.9 else 1
        elif self.last > 0:
            self.current = self.current * 2 if u < 0.2 else self.base if u > 0.7 else self.current
        self.current = min(max(self.current, self.base), self.cap)
        return self.current


class Ghost(Player):
    """Stress test: bets a counter's 1-8 ramp on the count of some other shoe."""
    kind = "ghost"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cap = self.base * 8
        self.shuffled(None)

    def shuffled(self, view):
        super().shuffled(view)
        self.shoe_cards = [t for t in HI_LO for _ in range(4 * self.rules.decks)]
        self.rng.shuffle(self.shoe_cards)

    def raw_bet(self, view):
        tc = sum(self.shoe_cards[:view.cards_out]) / view.decks_left
        return self.base * NAMED_RAMPS[8][min(max(math.floor(tc), 0), 4)]


# --------------------------------------------------------------------------
# Counters
# --------------------------------------------------------------------------

KO = (-1, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1)
HI_OPT_2 = (0, 1, 1, 2, 2, 1, 1, 0, 0, -2, -2, -2, -2)
OMEGA_2 = (0, 1, 1, 2, 2, 2, 1, 0, -1, -2, -2, -2, -2)
ZEN = (-1, 1, 1, 2, 2, 2, 1, 0, 0, -2, -2, -2, -2)
# Level-two counts are scaled so that their true count reads like Hi-Lo's.
SYSTEMS = {"hilo": (HI_LO, 1.0), "ko": (KO, 1.0), "hiopt2": (HI_OPT_2, 1.8),
           "omega2": (OMEGA_2, 1.9), "zen": (ZEN, 1.75)}

NAMED_RAMPS = {4: [1, 1, 2, 3, 4], 8: [1, 2, 4, 6, 8], 12: [1, 2, 4, 8, 10, 12]}
# Published ramps disagree about where to start raising and where to stop.
OTHER_RAMPS = {4: [[1, 2, 3, 4], [1, 2, 4]], 8: [[1, 1, 2, 3, 4, 6, 8], [1, 1, 2, 4, 6, 8]],
               12: [[1, 1, 2, 4, 6, 8, 12], [1, 2, 4, 6, 8, 12], [1, 1, 2, 4, 6, 12], [1, 2, 4, 6, 12]]}


class Counter(Player):
    """Solo counter with a bet ramp and, usually, index plays.

    Every imperfection is optional: miscounting, cover bets, limited jumps,
    pressing only after wins, a second spot at high counts, leaving at bad
    counts, and flat playing strategy.
    """
    kind = "counter"
    is_counter = True
    group = "solo_counter"

    def __init__(self, rng, rules, spread=8, base=None, system="hilo", human=True, **over):
        super().__init__(rng, rules, base)
        self.base = base or chip_round(rules.min_bet * rng.choice([1, 1, 1, 2, 2, 3]), rules.min_bet, rules.max_bet)
        self.spread = spread
        self.system = system
        self.tags, self.scale = SYSTEMS[system]
        self.cap = rules.max_bet
        self.p_error = 0.0
        self.ramp = NAMED_RAMPS.get(spread) or [1 + (spread - 1) * i / 4 for i in range(5)]
        if human and rng.random() < 0.5 and spread in OTHER_RAMPS:
            self.ramp = rng.choice(OTHER_RAMPS[spread])
        # human factors
        self.to_whole = rng.choice([math.floor, math.floor, math.floor, round, int]) if human else math.floor
        self.ramp_shift = rng.choice([0, 0, 0, 1]) if human else 0
        self.rc_sd = rng.choice([0, 0.25, 0.5, 1.0]) if human else 0.0   # per deck dealt
        self.p_index = rng.choice([0.0, 0.5, 0.8, 1.0, 1.0, 1.0]) if human else 1.0
        self.p_cover = rng.choice([0, 0, 0.03, 0.08]) if human else 0.0
        self.max_jump = rng.choice([2, 3, 4, 99]) if human else 99
        self.wong_out = rng.choice([None, None, -1, -2, -3]) if human else None
        self.p_wong_out = rng.uniform(0.3, 1.0)
        self.two_spots_at = rng.choice([None, None, None, 2, 3]) if human else None
        self.press_wins_only = False
        self.never_drop_after_win = False
        self.top_units = 1
        self.p_sit = rng.choice([0, 0, 0.01]) if human else 0
        self.sit_after_losses = False
        self.__dict__.update(over)
        self.current = float(self.base)
        self.err = 0.0
        self.err_at = 0
        self.left_shoe = -1

    def tc(self, view: TableView) -> float:
        if self.rc_sd and view.cards_out > self.err_at:
            self.err += self.rng.gauss(0, self.rc_sd * math.sqrt((view.cards_out - self.err_at) / 52))
            self.err_at = view.cards_out
        rc = view.count(self.tags) + self.err
        if self.system == "ko":
            # Unbalanced: compare the running count with the key count and
            # pivot, no division. The pivot sits at a true count near 4.
            d = self.rules.decks
            start = 4 - 4 * d
            key = start + 3.4 * d * 0.75 if d > 1 else 2
            return 1 + 3 * (start + rc - key) / max(4 - key, 1)
        return rc / self.scale / view.decks_left

    def shuffled(self, view):
        super().shuffled(view)
        self.err = 0.0
        self.err_at = 0

    def present(self, view):
        if self.left_shoe == view.shoe:
            return "sit"
        if self.wong_out is not None and not view.alone and view.shoe_round > 2 and self.tc(view) <= self.wong_out:
            if self.rng.random() < self.p_wong_out:
                self.left_shoe = view.shoe
                return "sit"
        return super().present(view)

    def units(self, tc: float) -> float:
        i = self.to_whole(tc) - self.ramp_shift
        return self.ramp[min(max(i, 0), len(self.ramp) - 1)]

    def bets(self, view):
        tc = self.tc(view)
        want = self.base * self.units(tc)
        if self.p_cover and self.rng.random() < self.p_cover:
            want = self.base * self.rng.choice([1, 2, 3, min(4, self.spread)])
        if view.shoe_round == 0:
            want = max(want, self.base * self.top_units)
        else:
            want = min(want, max(self.current, self.base) * self.max_jump)
            if self.press_wins_only and want > self.current and self.last <= 0:
                want = self.current
            if self.never_drop_after_win and want < self.current and self.last > 0:
                want = self.current
        b = chip_round(want, self.rules.min_bet, self.cap)
        self.current = self.last_bet = float(b)
        if self.two_spots_at is not None and tc >= self.two_spots_at:
            each = chip_round(b * 0.75, self.rules.min_bet, self.cap)
            return [each, each]
        return [b]

    def insure(self, view, total):
        return self.tc(view) >= INSURANCE_INDEX and self.rng.random() < self.p_index

    def play(self, view, total, soft, pair, up, can_double, can_split, can_surrender):
        if self.p_index and self.rng.random() < self.p_index:
            split_tens = can_split and pair != 10   # splitting tens draws heat
            return with_indices(total, soft, pair, up, self.rules, can_double, split_tens,
                                can_surrender, self.tc(view))
        return basic(total, soft, pair, up, self.rules, can_double, can_split, can_surrender)


class CoverCounter(Counter):
    """1-8 counter who works at looking like a gambler."""
    kind = "counter_cover"

    def __init__(self, rng, rules, **k):
        super().__init__(rng, rules, spread=k.pop("spread", 8), **k)
        self.p_cover = rng.uniform(0.08, 0.25)
        self.max_jump = 2
        self.press_wins_only = rng.random() < 0.5
        self.never_drop_after_win = rng.random() < 0.5
        self.p_index = rng.choice([0.0, 0.5, 1.0])
        self.top_units = rng.choice([1, 1, 2, 3])       # opening bet of each shoe


class FullCoverCounter(Counter):
    """Stress test: every disguise at once, and no index plays."""
    kind = "full_cover"

    def __init__(self, rng, rules, **k):
        super().__init__(rng, rules, spread=k.pop("spread", rng.choice([4, 8])), **k)
        self.p_cover, self.max_jump, self.press_wins_only = 0.2, 2, True
        self.never_drop_after_win, self.p_index, self.top_units = True, 0.0, 2

    def bets(self, view):
        # Random bets run up to the full spread and are then "held" by the cover rules.
        random_bet, self.p_cover = self.rng.random() < 0.2 and view.shoe_round > 0, 0.0
        if not random_bet:
            return super().bets(view)
        b = chip_round(self.base * self.rng.uniform(1, self.spread), self.rules.min_bet, self.cap)
        self.current = self.last_bet = float(b)
        return [b]


class BackCounter(Counter):
    """Solo player who watches and only bets when the count is good (wonging)."""
    kind = "back_counter"

    def __init__(self, rng, rules, **k):
        super().__init__(rng, rules, spread=k.pop("spread", rng.choice([1, 2, 4])), **k)
        self.base = chip_round(rules.min_bet * rng.choice([2, 3, 4, 6]), rules.min_bet, rules.max_bet)
        self.enter_at = rng.choice([1, 1, 2, 3])
        self.leave_at = self.enter_at - rng.choice([1, 2])
        self.ramp = [1, 1, 1 + (self.spread - 1) / 3, 1 + 2 * (self.spread - 1) / 3, self.spread]
        self.inside = False

    def shuffled(self, view):
        super().shuffled(view)
        self.inside = False

    def present(self, view):
        tc = self.tc(view)
        if self.inside:
            self.inside = tc > self.leave_at
        else:
            self.inside = view.shoe_round > 0 and tc >= self.enter_at
        return "play" if self.inside else "away"


class BigPlayer(BackCounter):
    """Team big player: called in at high counts, flat and large. Secondary target."""
    kind = "team_big_player"
    group = "team"

    def __init__(self, rng, rules, **k):
        super().__init__(rng, rules, spread=1, **k)
        self.base = chip_round(rules.min_bet * rng.choice([10, 15, 20]), rules.min_bet, rules.max_bet)
        self.enter_at = rng.choice([2, 3])
        self.leave_at = self.enter_at - 2
        self.ramp = [1]


ORDINARY = {
    # kind: (class, share of ordinary players). No source measures these shares.
    # They are assumptions, and the awkward types are over-represented on purpose
    # because they are what a naive detector confuses with counting.
    "flat": (Flat, 0.28),
    "random": (RandomBettor, 0.12),
    "hunch": (Hunch, 0.10),
    "oscar": (Oscar, 0.02),
    "erratic": (Erratic, 0.05),
    "win_presser": (WinPresser, 0.12),
    "loss_chaser": (LossChaser, 0.08),
    "martingale": (Martingale, 0.04),
    "paroli": (Paroli, 0.03),
    "dalembert": (DAlembert, 0.03),
    "tilter": (Tilter, 0.04),
    "shoe_profit": (ShoeProfit, 0.04),
    "late_shoe": (LateShoe, 0.03),
    "tens_due": (TensDue, 0.02),
    "card_memory": (CardMemory, 0.02),
    "doubler": (Doubler, 0.04),
}


def _spread(n):
    return lambda rng, rules, **k: Counter(rng, rules, spread=n, **k)


COUNTERS = {
    "counter_1_4": _spread(4),
    "counter_1_8": _spread(8),
    "counter_1_12": _spread(12),
    "counter_cover": CoverCounter,
    "back_counter": BackCounter,
    "counter_other_system": lambda rng, rules, **k: Counter(
        rng, rules, spread=rng.choice([6, 8, 10]), system=rng.choice(["ko", "hiopt2", "omega2", "zen"]), **k),
}
TEAM = {"team_big_player": BigPlayer}
STRESS = {"ghost": Ghost, "full_cover": FullCoverCounter}      # reported separately
SOLO_KINDS = list(COUNTERS)
ALL_KINDS = list(ORDINARY) + SOLO_KINDS + list(TEAM) + list(STRESS)


def make_player(kind: str, rng: random.Random, rules: Rules, **kw) -> Player:
    if kind in ORDINARY:
        return ORDINARY[kind][0](rng, rules, **kw)
    factory = COUNTERS.get(kind) or TEAM.get(kind) or STRESS.get(kind)
    if factory is None:
        raise ValueError(f"unknown player kind {kind!r}")
    p = factory(rng, rules, **kw)
    p.kind = kind
    return p


def random_ordinary(rng: random.Random, rules: Rules) -> Player:
    kinds = list(ORDINARY)
    return make_player(rng.choices(kinds, [ORDINARY[k][1] for k in kinds])[0], rng, rules)
