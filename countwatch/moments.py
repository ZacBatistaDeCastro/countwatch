"""Does the player step up, sit down or leave at the moments the count says to?

Some counters bet big in short bursts: they raise at a good count, then keep the
big bet out for a few rounds whatever the count does. Others only sit down when
the count is good. Most of their rounds say nothing about the count, so a test of
every bet hides them. The moments they act still give them away.

There are five such moments. Each is one yes or no per round:

    raise   the last bet was small. Is this one at least 1.8 times as big?
    go big  the last bet was not big. Is this one at least 4 times the usual small bet?
    stay    the last bet was big. Is this one too?
    sit     the player was not in the last round of this shoe. Did they join?
    leave   the player was in the last round of this shoe. Did they stay out?

A counter acts often past some count and rarely before it. As in strategies.py, that
has to explain the moments better on this shoe than on shoes that were never dealt,
better than the last few rounds' cards do, and better than a player who does it
now and then for no reason. Raising is one number: the stronger
of small raises, and big bets starting and stopping. Coming and going is another.
The stronger of the two is used.

Big bets are there for counters who hide behind hunches. They make small raises on
any excuse, so those say little, but only the count brings out the big money.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import erf

import numpy as np

from .tracker import BET, DEPTH, PLAYED, SHOE, TC

RAISE = np.log(1.8)                                     # a step up from the usual small bet that counts as a raise
BIG = np.log(4)                                         # this far above it is big money
COUNTS = np.arange(-6, 8.01, 0.25)
BLUR = 0.5                                              # the player's count is never quite this one
GOOD, BAD = (1, 1.5, 2, 2.5, 3), (-1, 0, 0.5, 1)        # where a counter might raise or sit down, and where leave
HOLD = (-1, 0, 0.5, 1, 1.5, 2, 2.5, 3)                  # down to where big bets might stay out
CHANCES = [(rare, often) for rare in (0.003, 0.015, 0.05) for often in (0.3, 0.6, 0.9)]


def _ways(starts, sign) -> np.ndarray:
    """Chance to act at each count, one line per way of playing."""
    past = [np.array([0.5 * (1 + erf(sign * (c - s) / BLUR / 2 ** 0.5)) for c in COUNTS]) for s in starts]
    return np.array([rare + (often - rare) * p for p in past for rare, often in CHANCES])


ACT = _ways(GOOD, 1).T                 # counts x ways
LEAVE = _ways(BAD, -1).T
STAY = _ways(HOLD, 1).T
STEPS = (1, 0), (1.5, 0), (2, -0.5)                      # what a step of a lingering hunch is worth, as a count


@dataclass
class Moments:
    """What the rounds already worked out leave behind for the next one."""
    last: float | None = None                       # the last bet
    big: bool = False                               # was it big money?
    past: list = field(default_factory=list)        # all bets
    likelihood: dict = field(default_factory=dict)  # per moment: total so far and the weight of each way
    found: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


def moments(a: np.ndarray, begin: int = 0, so_far: Moments | None = None) -> tuple[np.ndarray, ...]:
    """For raise, sit, leave, go big and stay: 1 did, 0 could have but did not, -1 could not. From round `begin` on."""
    n = len(a)
    so_far = so_far or Moments()
    played, bet = a[:, PLAYED] > 0, np.log(np.maximum(a[:, BET], 1))
    raised, sat, left, grew, stayed = (np.full(n, -1) for _ in range(5))
    last, big, past = so_far.last, so_far.big, so_far.past
    for t in range(begin, n):
        if t and a[t, SHOE] == a[t - 1, SHOE]:
            if played[t - 1]:
                left[t] = not played[t]
            else:
                sat[t] = played[t]
        if played[t]:
            past.append(bet[t])
            usual = min(past) if len(past) < 5 else np.partition(past, int(0.08 * len(past)))[int(0.08 * len(past))]
            if last is not None and last < usual + RAISE:
                raised[t] = bet[t] - max(last, usual) > RAISE - 1e-6
            now = bet[t] - usual > BIG - 1e-6
            if last is not None:
                (stayed if big else grew)[t] = now
            last, big = bet[t], now
    so_far.last, so_far.big = last, big
    return tuple(did[begin:] for did in (raised, sat, left, grew, stayed))


def _likelihood(did: np.ndarray, level: np.ndarray, ways: np.ndarray, so_far: dict, name: str) -> np.ndarray:
    """Log likelihood so far under each column of counts, averaged over the ways of playing."""
    n, k = level.shape
    out = np.zeros((n, k))
    total, weight = so_far.get(name) or (np.zeros(k), np.full((k, ways.shape[1]), 1 / ways.shape[1]))
    for t in range(n):
        if did[t] >= 0:
            p = ways[level[t]]
            weight *= p if did[t] else 1 - p
            fit = weight.sum(axis=1)
            total += np.log(fit)
            weight = weight / fit[:, None] + 1e-9
        out[t] = total
    so_far[name] = total, weight
    return out


def _now_and_then(did: np.ndarray, so_far: dict, name: str, yes: float = 0.5, no: float = 4.5) -> np.ndarray:
    """Log likelihood so far of someone who acts at random, at a rate learned from what they did.

    `yes` and `no` are what is assumed before the first round, as if seen that often.
    Shoes that were never dealt are a poor rival for a player who acts at a rate none
    of the ways has: how badly they all do is then mostly luck.
    """
    total, yes, no = so_far.get(name) or (0.0, yes, no)
    out = np.zeros(len(did))
    for t, d in enumerate(did):
        if d >= 0:
            total += np.log((yes if d else no) / (yes + no))
            yes, no = yes + (d > 0), no + (d == 0)
        out[t] = total
    so_far[name] = total, yes, no
    return out


def _beats(loglik: np.ndarray, habit: np.ndarray, *ends: int) -> np.ndarray:
    """Log odds of the real count, column 0, against the best rival: `habit`, or a block of columns, given by where each ends."""
    def average(x):
        top = x.max(axis=1, keepdims=True)
        return top[:, 0] + np.log(np.exp(x - top).mean(axis=1))
    return loglik[:, 0] - np.max([habit] + [average(loglik[:, i:j]) for i, j in zip((1, *ends), ends)], axis=0)


def moment_evidence(a: np.ndarray, decks: int, phantoms: np.ndarray, recent: np.ndarray, lingering: np.ndarray,
                    so_far: Moments | None = None) -> np.ndarray:
    """For each round watched: log odds that raising follows the count, and that coming and going does.

    `recent` holds counts that remember only the last few rounds. `lingering` holds
    hunches that go up after small cards and stay up, 0 to 3 steps. They are a rival
    for big bets only, which such a player also keeps out. `so_far` is carried from call
    to call as rounds are added. The caller starts a new one when an earlier round has changed.
    """
    so_far = so_far or Moments()
    begin, kept = len(so_far.found), so_far.likelihood
    counts = np.column_stack([a[begin:, TC], phantoms[begin:], recent[begin:]]
                             + [size * lingering[begin:] + start for size, start in STEPS])
    level = np.clip(np.round((counts - COUNTS[0]) / 0.25), 0, len(COUNTS) - 1).astype(int)
    raised, sat, left, grew, stayed = moments(a, begin, so_far)
    chance = 1 + phantoms.shape[1]
    lately = chance + recent.shape[1]
    few = level[:, :lately]
    small = _beats(_likelihood(raised, few, ACT, kept, "raise"), _now_and_then(raised, kept, "any raise"), chance, lately)
    large = _beats(_likelihood(grew, level, ACT, kept, "grow") + _likelihood(stayed, level, STAY, kept, "stay"),
                   _now_and_then(grew, kept, "any grow") + _now_and_then(stayed, kept, "any stay", 1.5, 1.5),
                   chance, lately, level.shape[1])
    goes = _likelihood(sat, few, ACT, kept, "sit") + _likelihood(left, few, LEAVE, kept, "leave")
    strolls = _now_and_then(sat, kept, "any sit") + _now_and_then(left, kept, "any leave")
    new = np.column_stack([np.maximum(small, large), _beats(goes, strolls, chance, lately)])
    so_far.found = np.concatenate([so_far.found, new])
    return so_far.found
