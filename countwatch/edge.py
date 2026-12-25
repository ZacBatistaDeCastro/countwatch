"""Does this player beat the house, over a long run of nights?

The score says how sure we are that someone is counting. This asks what the
counting is worth. Tonight's wins and losses are not used: over one visit they
are nearly all luck. Instead:

    1. How does this player bet at each count? A smooth line through the bets,
       with rounds sat out as bets of nothing.
    2. How often does each count come up in a long run? Taken from shoes that were
       never dealt, so a visit with no good counts does not look like bad play.
    3. What is each count worth under this table's rules, less the player's own mistakes?

The three together give the long-run edge. How far it can be trusted comes from the
same line drawn through what the bets leave unexplained, against counts never dealt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import erf, sqrt

import numpy as np

from .cost import CLOSE_PLAY, INSURANCE
from .features import phantom_counts
from .rules import Rules
from .strategy import INSURANCE_INDEX
from .tracker import BET, CHECK, DEALER_SLIP, DEPTH, PLAYED, ROUND, SHOE, SPOTS, TC, UNKNOWN, PlayerLog, big_bets_unread, read_for_sure

PER_COUNT = 0.005            # each true count is worth about half a percent
INDEX_PLAYS = 0.0009         # playing close hands by the count adds this for each true count above 1
ACE_UP = 1 / 13              # how often insurance is offered
PRIOR = (15, 0.06, 0.006)    # rounds assumed before any are seen: how many, what mistakes cost in them, and the squares of that
POOL = 8                     # rounds of all bets that count along with the mistakes made on big bets, or on small ones
MISREAD = 0.006              # plays that look wrong only because a card was misread, out of all plays judged
FORGIVEN = 0.3               # the same for each dealer slip, as slips show a faultier feed
WORST = 0.5                  # most that one play is charged. What looks worse is more often a misread card than a mistake
UNTIDY = 0.7                 # how far bets stray from the line at the very least, in average bets
UNKNOWN_SKILL = 0.0007       # error left in the table's edge and the cost of mistakes, however long we watch
ROUNDS_PER_HOUR = 70
MAY_RAISE = 4.0              # how much more a player may bet at counts not seen yet, in average bets


@dataclass
class Edge:
    percent: float           # long-run result, % of all money bet
    percent_error: float     # one standard deviation
    per_hour: float          # in the currency of the bets
    per_hour_error: float
    chance: float            # that the player beats the house, 0 to 1


def house_edge(rules: Rules) -> float:
    """What a perfect basic strategy player loses off the top, as a share of the bet. Textbook rule effects."""
    e = {1: -0.0012, 2: 0.0020}.get(rules.decks, 0.0041 + 0.0002 * (rules.decks > 6))
    e += 0.002 * rules.dealer_hits_soft_17 + 0.0014 * (not rules.double_after_split)
    e -= 0.0008 * rules.late_surrender + 0.0008 * rules.resplit_aces
    return e + 0.0453 * (1.5 - rules.blackjack_pays)


def _shape(t: np.ndarray) -> np.ndarray:
    """What a bet may depend on: nothing, the count, and extra money at good counts."""
    return np.stack([np.ones_like(t), t.clip(-3, 5) / 4, ((t - 1) / 3).clip(0, 1)], axis=-1)


def _mistakes(log: PlayerLog, a: np.ndarray, bet: np.ndarray):
    """What mistakes cost per round, as a share of the bet: (average bet, small bets, larger ones).

    Each of the last two is (cost, error). A mistake is charged what that very play
    loses, and so is a close play that neither basic strategy nor the count asks for.
    """
    n, played = len(a), bet > 0
    average = bet[played].mean()
    lost = [(i, c) for i, c in log.slips if i < n]
    wrong, judged = len(lost), sum(i < n for i, _ in log.choices)
    # A misread card turns a sound play into a blunder, about once a session. One or two are
    # therefore hardly charged. Someone who makes many has the habit, and is charged nearly in full.
    slips = (a[:, CHECK] == DEALER_SLIP).sum() / ((a[:, CHECK] != UNKNOWN).sum() + 20)
    invented = (MISREAD + FORGIVEN * slips) * judged
    real = wrong ** 2 / (wrong ** 2 + (2 * invented) ** 2) if wrong else 1.0
    lost = [(i, min(c, WORST) * real) for i, c in lost]
    for d in log.decisions:
        if d.row < n and d.name != "insurance" and d.high != d.usual:
            off = d.index - d.tc if d.high else d.tc - d.index
            if off > 0:
                lost.append((d.row, CLOSE_PLAY * off / a[d.row, SPOTS]))
    larger = bet > average
    total, squares = np.zeros(2), np.zeros(2)
    for i, c in lost:
        total[int(larger[i])] += c
        squares[int(larger[i])] += c * c
    rounds = np.array([(played & ~larger).sum(), larger.sum()])
    k = PRIOR[0] + rounds.sum()
    every, spread = (PRIOR[1] + total.sum()) / k, (PRIOR[2] + squares.sum()) / k
    rate = (total + POOL * every) / (rounds + POOL)
    error = np.sqrt((squares + POOL * spread) / (rounds + POOL) ** 2)
    return average, (rate[0], error[0]), (rate[1], error[1])


def _insures(log: PlayerLog, n: int) -> tuple[float, float]:
    """How often insurance is bought below its index, and the error of that. Its price at each count is known."""
    offers = [d.high for d in log.decisions if d.row < n and d.name == "insurance" and d.tc < d.index]
    habit = sum(offers) / max(len(offers), 1)
    return habit, sqrt(habit * (1 - habit) / max(len(offers), 1))


def _by_count(evidence: float) -> float:
    """Chance that the player goes by the count, from its log likelihood ratio."""
    return 1 / (1 + np.exp(-(evidence - 1)))


def player_edge(log: PlayerLog, rules: Rules, rounds_per_hour: float = ROUNDS_PER_HOUR,
                count_plays: float = 0.0, count_insurance: float = 0.0) -> Edge | None:
    """`count_plays` is the evidence that close plays follow the count, `count_insurance` that insurance does.

    Both are log likelihood ratios. They are kept apart because one says little about the
    other: a counter who always insures, as cover, may still play every close hand by the count.
    """
    a = np.asarray(log.rows, float)
    if len(a) < 10 or not (a[:, PLAYED] > 0).any():
        return None
    bet, t = a[:, BET] * (a[:, PLAYED] > 0), a[:, TC]
    phantom = phantom_counts(a[:, DEPTH], a[:, SHOE], rules.decks)
    big, small, large = _mistakes(log, a, bet)
    habit, unsure = _insures(log, len(a))
    plays, insures = _by_count(count_plays), max(habit, _by_count(count_insurance))     # the habit buys it at good counts too

    def worth(c):
        good = ACE_UP * INSURANCE * (c - INSURANCE_INDEX)               # what insurance earns, if bought
        return (PER_COUNT * c.clip(-8, 8) - house_edge(rules) + INDEX_PLAYS * (c - 1).clip(0) * plays
                + good * np.where(good < 0, habit, insures))

    ridge = np.diag([1e-6, (UNTIDY / MAY_RAISE) ** 2, (UNTIDY / MAY_RAISE) ** 2])
    X = _shape(t)
    fit = np.linalg.solve(X.T @ X + ridge, X.T @ bet)
    P, value = _shape(phantom), worth(phantom)
    line = (P @ fit).clip(0)                             # nobody bets less than nothing
    value = value - np.where(line > big, large[0], small[0])        # mistakes, at the size of bet they are made on
    mean, won = max(float(line.mean()), 0.01 * bet.max()), float((line * value).mean())
    gain = (P * value[..., None]).mean(axis=(0, 1))      # what each part of the line earns per round
    left = bet - X @ fit
    G = np.einsum("nkp,nkq->kpq", P, P) + ridge
    wild = np.linalg.solve(G, np.einsum("nkp,n->kp", P, left)[..., None])[..., 0]
    spread = np.sqrt(((wild @ gain) ** 2).mean() * len(a) / max(len(a) - 3, 1))
    # Someone who bet small in every bad round so far may still raise when a good one comes.
    unseen = UNTIDY * bet[bet > 0].mean() * sqrt(gain @ np.linalg.solve(X.T @ X + ridge, gain))
    careless = float((line * np.where(line > big, large[1], small[1])).mean())
    cover = unsure * ACE_UP * INSURANCE * float((line * (INSURANCE_INDEX - phantom).clip(0)).mean())
    error = sqrt(spread ** 2 + unseen ** 2 + careless ** 2 + cover ** 2 + (UNKNOWN_SKILL * mean) ** 2)
    return Edge(100 * won / mean, 100 * error / mean, won * rounds_per_hour, error * rounds_per_hour,
                0.5 * (1 + erf(won / max(error, 1e-12) / sqrt(2))))


BEATS, FAILS = 0.5, 0.05     # chance of beating the house from which, and up to which, an alert is given its name
HOLDS = 10                   # rounds in a row LOSING must hold before it is said

BEATING = "counting and beating the house"
LOSING = "counting but not beating the house"
EARLY = "counting, too early to say if it beats the house"
NO_RULES = "counting. The table's rules are missing, so nobody can say if it beats the house"

# What each name asks of the casino. Without the rules an alert stays what it always was.
LEVEL = {BEATING: "alert", NO_RULES: "alert", EARLY: "watch", LOSING: "note"}


def flag(edge: Edge | None) -> str:
    """Names an alert the score has already raised, from this round alone. Only BEATING is a full alert.

    LOSING needs far more certainty than BEATING, because it stands an alert down.
    Ask again after every round: more hands can change the answer, and so can a
    player who starts to bet more.
    """
    if edge is None or FAILS < edge.chance < BEATS:
        return EARLY
    return BEATING if edge.chance >= BEATS else LOSING


def _sure_only(log: PlayerLog, guess: np.ndarray) -> PlayerLog:
    """The log without the rounds whose bet was a guess. What was played in the others keeps pointing at its own round."""
    if not guess.any():
        return log
    at = np.cumsum(~guess) - 1
    move = lambda kind: [(int(at[c[0]]), *c[1:]) for c in kind if c[0] < len(at) and not guess[c[0]]]
    decisions = [replace(d, row=int(at[d.row])) for d in log.decisions if d.row < len(at) and not guess[d.row]]
    return PlayerLog(log.player, log.rows[~guess], decisions, move(log.choices), move(log.slips))


def names(log: PlayerLog, rules: Rules, evidence: np.ndarray, idx: np.ndarray, first: int) -> list[tuple[str, Edge | None]]:
    """The name of an alert, and the edge behind it, after each hand from number `first` (counted from 0) on.

    `evidence` has one line per hand, from close plays and from insurance (see `player_edge`),
    and `idx` the row of each, as in features.py.
    LOSING is said only once it has held for HOLDS rounds in a row, sat out or played.
    Until then it is too early, and also while the big bets are the ones that can't be
    read, as the player then looks like one who never raises. A bet that is only a guess
    says nothing about money, so its round is left out here, and after any at all LOSING is
    never said. What was worked out for earlier rounds is kept in `PlayerLog.memo`, so a
    new round costs one more look.
    """
    if rules.assumed:
        return [(NO_RULES, None)] * (len(idx) - first)
    rows = np.asarray(log.rows, float)
    start, end = int(idx[first]), int(idx[-1]) + 1
    # The evidence from plays as it stood after each round, from the last hand played.
    evidence = np.asarray(evidence, float)[np.searchsorted(idx, np.arange(start, end), side="right") - 1]
    choices, slips = ([c for c in kind if c[0] < end] for kind in (log.choices, log.slips))
    decisions = [d for d in log.decisions if d.row < end]
    guess = (rows[:end, PLAYED] > 0) & np.isin(rows[:end, ROUND], log.unsure)
    seen = choices + slips + [(d.row, d.name, d.high, d.tc) for d in decisions] + [(int(k), "guess") for k in np.flatnonzero(guess)]
    old = log.memo.pop("edge", None)            # taken out while in use, as in strategies.py
    edges = []
    if old and old["rules"] == rules and old["start"] == start and len(old["rows"]) <= end:
        n = len(old["rows"])
        if (np.array_equal(old["rows"], rows[:n]) and np.array_equal(old["evidence"], evidence[:len(old["evidence"])])
                and sorted(old["seen"], key=repr) == sorted((c for c in seen if c[0] < n), key=repr)):
            edges = old["edges"]
    for i in range(start + len(edges), end):
        so_far = _sure_only(PlayerLog(log.player, rows[:i + 1], decisions, choices, slips), guess[:i + 1])     # it looks no further than its rows
        edges.append(player_edge(so_far, rules, count_plays=evidence[i - start, 0], count_insurance=evidence[i - start, 1]))
    log.memo["edge"] = {"rules": rules, "start": start, "rows": rows[:end], "evidence": evidence, "seen": seen, "edges": edges}
    rounds, hidden = big_bets_unread(*read_for_sure(log, rows))
    hidden = np.r_[False, hidden][np.searchsorted(rounds, rows[start:end, ROUND], side="right")]
    guessed = np.cumsum(guess)
    said, held = [], 0
    for edge, unread, some in zip(edges, hidden, guessed[start:] > 0):
        name = flag(edge)
        if name == LOSING and (unread or some):
            name = EARLY
        held = held + 1 if name == LOSING else 0
        said.append((EARLY if 0 < held < HOLDS else name, edge))
    return [said[i - start] for i in idx[first:]]


def alert_word(level: str) -> str:
    return {"alert": "ALERT", "watch": "KEEP WATCHING", "note": "NOTE"}[level]


def in_words(edge: Edge | None, name: str, hidden: bool = False) -> str:
    """One line for the person who reviews the alert."""
    if name == NO_RULES:
        return "The table's rules are missing, so nobody can say whether this player beats the house. Give them with --rules when the table is opened."
    if edge is None:
        return "Too few rounds to say whether this player beats the house."
    return (f"Over a long run this play {'wins' if edge.percent >= 0 else 'loses'} about {abs(edge.percent):.1f}% of the money bet, "
            f"give or take {edge.percent_error:.1f}: {abs(edge.per_hour):,.0f} an hour at {ROUNDS_PER_HOUR} rounds."
            + (" The big bets often could not be read, so it may be worth more." if hidden else ""))
