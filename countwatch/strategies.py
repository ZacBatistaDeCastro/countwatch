"""Do any of the ways to bet that make money explain this player's bets?

A counter can hide, but not freely: the disguise must still leave a profit. That
limits how the bets can move with the count. `bank.npz` holds a few hundred such
strategies. Each one predicts every bet, and how often this player follows it,
sits on the last bet or bets at random is learned as the hands go by.

Fitting well is not enough, because a flexible set of strategies can fit luck. So
"some profitable strategy is following THIS shoe" has to beat three innocent rivals:

    chance    the same strategies following shoes that were never dealt
    habit     the player's own way of betting so far, no count involved. This includes betting at random
              within a range, or a random player who bets many different amounts would have no rival at all
    hunch     the same strategies following only the last few rounds' cards

Only rounds up to n are used for the numbers of round n.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import erf
from pathlib import Path

import numpy as np

from .tracker import BET, DEPTH, OUTCOME, PLAYED, SHOE, SPOTS, TC, PlayerLog

BANK_PATH = Path(__file__).with_name("bank.npz")
PHANTOMS = 64
NARROW, WIDE = 0.08, 0.35                     # how far a bet may be from the predicted one (log scale)
READ = np.arange(-2.5, 7.6, 0.5)              # true counts as the counter might read them
TRUE = np.arange(-2.5, 7.6, 0.25)             # true counts as they are
HUNCHES = [(keep, scale) for keep in (0.0, 0.35, 0.6, 0.8) for scale in (0.45, 0.8)]
PRIOR = np.array([3.0, 1.0, 0.6], np.float32)       # follows the ramp, holds the last bet, bets at random
SLIP = 0.03                                    # chance of acting against the strategy


@dataclass
class Bank:
    """One entry per strategy, except `ramp` and `blur`, which have a line per count."""
    spread: np.ndarray        # largest bet over the smallest
    opening: np.ndarray       # first bet of a shoe in units, 0 if it follows the ramp
    after_win: np.ndarray     # raises only after a win and cuts only after a loss
    jump: np.ndarray          # log of the largest step from one bet to the next
    second_spot: np.ndarray   # count at which a second hand is played, or none (99)
    leave: np.ndarray         # count below which the shoe is left, or never (-99)
    plays: np.ndarray         # uses count-based plays
    insures: np.ndarray       # uses the count for insurance
    late: np.ndarray          # acts on the count of a round ago
    ramp: np.ndarray          # log units at each READ count
    blur: np.ndarray          # chance of reading each READ count, for each TRUE count
    two: np.ndarray           # chance of playing two hands, for each TRUE count
    go: np.ndarray            # chance of leaving, for each TRUE count

    def __post_init__(self):
        """Tables that every round needs, worked out once."""
        self.unsure = np.flatnonzero(self.late)
        self.late_blur = self.blur[:, :, self.late]
        second = self.second_spot < 90
        self.one_hand, self.two_hands = np.where(second, 1 - self.two, 1), np.where(second, self.two, 0.05)
        self.goes = np.where(self.leave > -90, self.go, 0.02)
        self.stays = 1 - self.goes


def ramp_units(count, start, top, spread, bend, steps):
    f = np.clip((count - start) / (top - start), 0, 1) ** bend
    units = 1 + f * (spread - 1)
    return np.where(steps, np.minimum(2.0 ** np.round(np.log2(units)), spread), units)


@lru_cache
def load_bank(path: Path = BANK_PATH) -> Bank:
    with np.load(path) as f:
        p = {k: f[k].astype(float) for k in f.files}
    miss = np.hypot(p["miscount"], 0.3)       # nobody estimates the decks left exactly
    ramp = np.log(ramp_units(READ[:, None], p["start"], p["top"], p["spread"], p["bend"], p["steps"] > 0))
    x = np.linspace(-3.5, 3.5, 141)
    w = np.exp(-x * x / 2) / np.exp(-x * x / 2).sum()
    blur = np.zeros((len(TRUE), len(READ), len(miss)))
    for q in range(len(miss)):
        for v, t in enumerate(TRUE):
            y = t + x * miss[q]
            at = ((np.floor(y) if p["whole"][q] else y) - READ[0]) / 0.5
            i = np.clip(np.floor(at), 0, len(READ) - 1).astype(int)
            part = np.clip(at - i, 0, 1)
            np.add.at(blur[v, :, q], i, w * (1 - part))
            np.add.at(blur[v, :, q], np.minimum(i + 1, len(READ) - 1), w * part)
    phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / 2 ** 0.5)))
    two = SLIP + (1 - 2 * SLIP) * phi((TRUE[:, None] - p["second_spot"]) / miss)
    go = SLIP + (1 - 2 * SLIP) * phi((p["leave"] - TRUE[:, None]) / miss)
    f32 = lambda a: np.asarray(a, np.float32)
    return Bank(f32(p["spread"]), f32(p["opening"]), p["after_win"] > 0,
                f32(np.where(p["jump"] > 0, np.log(np.maximum(p["jump"], 1.01)), 99)), f32(p["second_spot"]),
                f32(p["leave"]), p["plays"] > 0, p["insures"] > 0, p["late"] > 0, f32(ramp), f32(blur), f32(two), f32(go))


def _bell(gap, width):
    return np.exp(-0.5 * (gap / width) ** 2) / (width * 2.5066)


class Recent:
    """How the running count moved lately, as a fading memory. One line per round, one column per hunch.

    `add` works out only the rounds after those it has seen.
    """
    KEEP, SCALE = (np.array(v) for v in zip(*HUNCHES))

    def __init__(self):
        self.moves = np.zeros((0, len(HUNCHES)))

    def add(self, running, new) -> np.ndarray:
        begin = len(self.moves)
        moved = np.where(new, 0, np.diff(running, prepend=0.0))
        out = np.concatenate([self.moves, np.zeros((len(moved) - begin, len(HUNCHES)))])
        for i in range(max(begin, 1), len(moved)):
            if not new[i]:
                out[i] = out[i - 1] * self.KEEP + moved[i]
        self.moves = out
        return out * self.SCALE


def recent_counts(a: np.ndarray, decks: int, so_far: Recent | None = None) -> np.ndarray:
    """The hunches' counts for a player's rows. `so_far` is carried from call to call as rounds are added."""
    return (so_far or Recent()).add(a[:, TC] * np.maximum(decks - a[:, DEPTH] / 52, 0.25), np.r_[True, a[1:, SHOE] != a[:-1, SHOE]])


class _Habit:
    """Predicts the next bet from the player's own past.

    Either they hold, repeat an earlier bet or take a usual step up or down, or they hold or bet at random
    between one unit and a few. Which it is gets learned.
    """
    STEPS = np.log([2, 1 / 2, 1.5, 1 / 1.5, 3, 1 / 3, 4 / 3, 3 / 4])
    RANGES = np.array([2, 3, 4, 6, 8, 12, 16])

    def __init__(self):
        self.past: list[float] = []
        self.holds = np.ones((4, 2))              # after a loss, push, win, shuffle: held, moved
        self.moves = np.ones((4, 9))
        self.kinds = np.r_[0.5, np.full(len(self.RANGES), 0.5 / len(self.RANGES))]     # own steps, or random in a range

    def __call__(self, bet, last, state, unit) -> float:
        """Log likelihood of this bet, then learn from it."""
        if last is None:
            p = self.kinds * 0.352
        else:
            holds = self.holds[state] + 0.1 * self.holds.sum(0)
            moves = self.moves[state] + 0.1 * self.moves.sum(0)
            hold = holds[0] / holds.sum()
            again = _bell(bet - np.array(self.past), NARROW).mean()
            gaps = bet - last - self.STEPS
            step = (moves[:8] @ _bell(gaps, NARROW) + moves[8] * 0.35) / moves.sum()
            above = bet - unit
            ranges = np.where((above >= -0.05) & (above <= np.log(self.RANGES) + 0.1), np.exp(above) / (self.RANGES - 1), 0)
            moved = np.r_[0.45 * again + 0.45 * step + 0.035, 0.95 * ranges + 0.03]
            p = self.kinds * (hold * _bell(bet - last, NARROW) + (1 - hold) * moved + 0.002)
            held = abs(bet - last) < 2 * NARROW
            self.holds[state, int(not held)] += 1
            if not held:
                near = int(np.argmin(np.abs(gaps)))
                self.moves[state, near if abs(gaps[near]) < 2 * NARROW else 8] += 1
        self.past.append(bet)
        self.kinds = p / p.sum()
        return float(np.log(p.sum()))


@dataclass
class _Known:
    """The rounds that were already worked out. A correction changes an earlier round, and then nothing is reused."""
    rows: np.ndarray
    phantoms: np.ndarray
    told: list
    decks: int
    bank: Bank
    found: tuple

    def same(self, rows, phantoms, told, decks, bank) -> bool:
        n = len(self.rows)
        return (n <= len(rows) and decks == self.decks and bank is self.bank and np.array_equal(rows[:n], self.rows)
                and phantoms.shape[1] == self.phantoms.shape[1] and np.array_equal(phantoms[:n], self.phantoms) and told[:n] == self.told)


def _over_average(loglik: np.ndarray) -> np.ndarray:
    top = loglik.max(axis=1, keepdims=True)
    return top[:, 0] + np.log(np.exp(loglik - top).mean(axis=1))


def strategy_evidence(log: PlayerLog, decks: int, phantoms: np.ndarray, bank: Bank | None = None,
                      recent: np.ndarray | None = None) -> np.ndarray:
    """For each round watched: strategy z, and the log odds against chance, habit and hunch.

    Where this got to is kept in `log.memo`, so that a new round costs one step and not the whole session again.
    """
    b = bank or load_bank()
    a = np.asarray(log.rows, float)
    n, size = len(a), len(b.spread)
    played, spots = a[:, PLAYED] > 0, np.maximum(a[:, SPOTS], 1)
    bets = np.log(np.maximum(a[:, BET] / spots, 1))
    new = np.r_[True, a[1:, SHOE] != a[:-1, SHOE]]
    left = np.maximum(decks - a[:, DEPTH] / 52, 0.25)
    # A person sees the decks left to the nearest half.
    counts = np.column_stack([a[:, TC], phantoms]) * (left / np.maximum(np.round(left * 2) / 2, 0.5))[:, None]
    ghosts = counts.shape[1]
    counts = np.column_stack([counts, recent_counts(a, decks) if recent is None else recent])
    level = np.clip(np.round((counts - TRUE[0]) / 0.25), 0, len(TRUE) - 1).astype(int)
    late_level = np.where(new[:, None], level, np.vstack([level[:1], level[:-1]]))
    k = counts.shape[1]
    decisions: dict[int, list] = {}
    for d in log.decisions:
        if d.row < n:
            decisions.setdefault(d.row, []).append(d)

    log_whole, log_bare, log_habit = np.zeros((n, k)), np.zeros((n, k)), np.zeros(n)
    told = [[(d.name, d.high, d.index, d.tc) for d in decisions.get(t, ())] for t in range(n)]        # values, as a recount changes d.tc in place
    # Taken out while in use, as the page and the camera may ask at the same time.
    since, state = log.memo.pop("strategies", (None, None))
    if since and since.same(a, phantoms, told, decks, b):
        begin = len(since.rows)
        whole, bare, how, sum_whole, sum_bare, sum_habit, habit, past, last, first, result, here = state
        log_whole[:begin], log_bare[:begin], log_habit[:begin] = since.found
    else:
        begin = 0
        whole = np.ones((k, size), np.float32)        # weight of each strategy on all evidence,
        bare = np.ones((k, size), np.float32)         # and on the bets alone
        how = np.broadcast_to(PRIOR[:, None, None], (3, k, size)).copy()
        sum_whole, sum_bare, sum_habit = np.zeros(k), np.zeros(k), 0.0
        habit, past = _Habit(), []
        last = first = None
        result, here = 0, False
    # Room for the sums of one round. These tables are large, and making new ones each round took most of the time.
    share, parts, fits = np.empty((3, k, size), np.float32), np.empty((3, k, size)), np.empty((k, size))
    opened = a[np.argmax(played), DEPTH] < 1      # was the first bet seen the first of a shoe?

    for t in range(begin, n):
        v = level[t]
        if played[t]:
            bet = bets[t]
            first = bet if first is None else first
            past.append(bet)
            # The player's unit. A single odd small bet should not move it.
            unit = min(past) if len(past) < 5 else np.partition(past, int(0.08 * len(past)))[int(0.08 * len(past))]
            units = np.full(size, unit, np.float32)
            if opened:
                units = np.where(b.opening > 1, np.minimum(unit, first - np.log(np.maximum(b.opening, 1))), units)
            want = b.ramp + units
            if new[t]:
                want = np.where(b.opening > 0, np.log(np.maximum(b.opening, 1e-3)) + units, want)
            if last is not None:
                if result <= 0:
                    want = np.where(b.after_win & (want > last), last, want)
                if result > 0:
                    want = np.where(b.after_win & (want < last), last, want)
                want = np.clip(want, last - b.jump, last + b.jump)
            fit = 0.6 * _bell(bet - want, NARROW) + 0.4 * _bell(bet - want, WIDE)
            follow = np.einsum("kyq,yq->kq", b.blur[v], fit) if k <= len(TRUE) else \
                np.einsum("vyq,yq->vq", b.blur, fit)[v]
            if len(b.unsure):
                old = np.einsum("vyq,yq->vq", b.late_blur, fit[:, b.late])
                follow[:, b.unsure] = old[late_level[t]]
            above = bet - units
            random = 0.03 + np.where(above <= np.log(np.maximum(b.spread, 2)) + 0.1,
                                     0.6 * np.exp(above) / np.maximum(b.spread - 1, 1), 0)
            if last is not None and not new[t]:
                np.divide(how, how.sum(axis=0), out=share)
                for part, likely, of in zip(parts, (follow, _bell(bet - last, NARROW), random), share):
                    np.multiply(of, likely, out=part)
                parts.sum(axis=0, out=fits)
                how += np.divide(parts, fits, out=parts)
            else:
                np.add(np.multiply(follow, 0.8, out=fits), 0.2 * random, out=fits)
            likely = fits.astype(np.float32)
            whole *= likely
            bare *= likely
            whole *= (b.two_hands if spots[t] > 1 else b.one_hand)[v]
            sum_habit += habit(bet, last, 3 if new[t] else result + 1, unit)
            last, result = bet, int(np.sign(a[t, OUTCOME]))
        if here and not new[t]:
            whole *= (b.stays if played[t] else b.goes)[v]
        here = bool(played[t])
        for name, high, index, tc in told[t]:
            follows = SLIP + (1 - 2 * SLIP) / (1 + np.exp(-(counts[t] + tc - a[t, TC] - index) / 0.4))
            follows = follows if high else 1 - follows
            whole *= np.where(b.insures if name == "insurance" else b.plays, follows[:, None], 0.5).astype(np.float32)
        for weights, total in ((whole, sum_whole), (bare, sum_bare)):
            mean = weights.mean(axis=1)
            total += np.log(mean)
            weights /= mean[:, None]
            weights += 1e-10
        log_whole[t], log_bare[t], log_habit[t] = sum_whole, sum_bare, sum_habit
    log.memo["strategies"] = (_Known(a, phantoms, told, decks, b, (log_whole, log_bare, log_habit)),
                              (whole, bare, how, sum_whole, sum_bare, sum_habit, habit, past, last, first, result, here))

    chance = log_whole[:, 1:ghosts]
    return np.column_stack([
        (log_whole[:, 0] - chance.mean(axis=1)) / np.maximum(chance.std(axis=1), 1),
        log_whole[:, 0] - _over_average(chance),
        log_bare[:, 0] - log_habit,
        log_bare[:, 0] - _over_average(log_bare[:, ghosts:])])
