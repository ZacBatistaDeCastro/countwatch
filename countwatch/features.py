"""Evidence that a player is following the count.

The central idea is the phantom count test. An ordinary player's bets cannot
depend on the count, so the real count should fit those bets no better than
counts from shoes that were never dealt. For every player we compare the real
count with a few hundred phantom counts that have the same timing, spread and
drift. A z of 4 means the real count fits the bets four standard deviations
better than chance. A plain correlation gets this wrong: both bets and counts
drift slowly, so unrelated series often look related.

Bets are first explained as far as possible by the bet before, wins, losses
and streaks, and only what is left over is compared with the count. That is
what stops a Martingale player looking like a counter.

Every feature for round n uses rounds 1..n only. So a new round costs one step:
sums over the earlier rounds are kept in `PlayerLog.memo` and carried on. When
an earlier round has changed, everything is worked out again.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .moments import Moments, moment_evidence
from .strategies import PHANTOMS as STRATEGY_PHANTOMS
from .strategies import Recent, recent_counts, strategy_evidence
from .tracker import BET, CHECK, DEALER_SLIP, DEPTH, OUTCOME, PLAYED, SHOE, TC, UNKNOWN, PlayerLog, bet_in_shoe

NAMES = ("z_bets", "z_money", "z_presence", "insurance_llr", "plays_llr", "basic_errors",      # used in the score
         "edge_gain", "log_hands", "log_watched",
         "strategy", "over_chance", "over_habit", "over_hunch",                                          # see strategies.py
         "raises", "comes_and_goes",                                                                    # see moments.py
         "z_money_older", "z_bets_older", "z_bets_lingering")                                           # used in the score
F = {n: i for i, n in enumerate(NAMES)}

PHANTOMS = 256
FALSE_MISTAKES = 0.3         # mistakes a faulty feed invents per decision, for each dealer slip per round
_SIGMA2 = 40 / 52            # variance of a Hi-Lo tag
_noise = np.random.default_rng(20261223).standard_normal((4096, PHANTOMS))


def _noise_rows(n: int) -> np.ndarray:
    global _noise
    while n > len(_noise):
        more = np.random.default_rng(20261223 + len(_noise)).standard_normal(_noise.shape)
        _noise = np.concatenate([_noise, more])
    return _noise[:n]


def _running(new: np.ndarray, so_far: dict, name: str) -> np.ndarray:
    """np.cumsum over the rounds, going on from the total kept in `so_far`. The same to the last bit as one long sum."""
    if name in so_far:
        total = np.cumsum(np.concatenate([so_far[name], new]), axis=0)[1:]
    else:
        total = np.cumsum(new, axis=0)
    if len(total):
        so_far[name] = total[-1:].copy()
    return total


def phantom_counts(depth: np.ndarray, shoe: np.ndarray, decks: int, begin: int = 0, so_far: dict | None = None) -> np.ndarray:
    """True counts of random shoes at the same depths, one column per phantom, from round `begin` on.

    In a shuffled shoe the true count is a random walk in t = s / (N - s), with
    s cards dealt from N, so phantom paths need only independent normal steps.
    """
    n_cards = 52 * decks
    s = np.minimum(depth, n_cards - 13)
    t = s / (n_cards - s)
    new = np.r_[True, shoe[1:] != shoe[:-1]]
    step = np.where(new, t, t - np.r_[0, t[:-1]]).clip(0)
    so_far = {} if so_far is None else so_far
    before = so_far.get("walk", np.zeros((1, PHANTOMS)))        # where the walk stood when this round came
    walk = _running(_noise_rows(len(s))[begin:] * (52 * np.sqrt(_SIGMA2 * step[begin:] / (n_cards - 1)))[:, None], so_far, "walk")
    before = np.concatenate([before, walk[:-1]])
    new = new[begin:]
    # The walk at the start of each shoe is taken off. Line 0 is the shoe that was under way.
    opened = np.concatenate([so_far.get("opened", before[:1]), before[new]])
    so_far["opened"] = opened[-1:].copy()
    return walk - opened[np.cumsum(new)]


def _controls(played, outcome, shoe, dealt, tc, begin: int = 0, so_far: dict | None = None) -> np.ndarray:
    """What an ordinary player reacts to: last result, streaks, luck this shoe.

    The change in the count over the last round is included too. Someone who
    raises because "no tens came out just then" follows one round, a counter
    follows the whole shoe.

    Depth is included because a camera that misses court cards more often than
    small ones makes the count drift upwards through every shoe.
    """
    out = np.empty((len(played) - begin, 10))
    so_far = {} if so_far is None else so_far
    wins, losses, last, shoe_net, current = so_far.get("luck", (0, 0, 0.0, 0.0, -1))
    for i in range(begin, len(played)):
        moved = tc[i] - tc[i - 1] if shoe[i] == current else 0.0
        if shoe[i] != current:
            current, shoe_net = shoe[i], 0.0
        out[i - begin] = (1.0, last, min(wins, 6), min(losses, 6), min(2.0 ** losses, 32) / 8, shoe_net / 4,
                          dealt[i], dealt[i] ** 2, moved, max(moved, 0.0))
        if played[i]:
            o = outcome[i]
            last = float(np.sign(o))
            shoe_net += last
            if o > 0:
                wins, losses = wins + 1, 0
            elif o < 0:
                wins, losses = 0, losses + 1
    so_far["luck"] = wins, losses, last, shoe_net, current
    return out


class _Fit:
    """Regression of `y` on `X` for every prefix, matched with count shapes. `so_far` holds the sums over earlier rounds."""

    def __init__(self, y: np.ndarray, X: np.ndarray, so_far: dict | None = None, by_column: bool = False, ridge: float = 1e-3):
        n, p = X.shape
        self.so_far = {} if so_far is None else so_far
        self.m = np.arange(1, n + 1) + self.so_far.get("rounds", 0)
        self.so_far["rounds"] = self.so_far.get("rounds", 0) + n
        xx = self._sum("xx", X[:, :, None] * X[:, None, :]) + ridge * np.eye(p)
        self.X, self.y = X, y
        self.inv = np.linalg.inv(xx)
        xy = self._sum("xy", X * y[:, None])
        if by_column:       # numpy adds up in another order, and the last bit of the score must not depend on how many rounds came at once
            xy = np.asfortranarray(np.concatenate([xy, xy]))[:n]
        self.beta = np.einsum("npq,nq->np", self.inv, xy)
        fitted = (self.beta * xy).sum(axis=1)
        yy = self._sum("yy", y * y)
        self.rss = (yy - fitted).clip(1e-9)
        self.moved = yy - self._sum("y", y) ** 2 / self.m > 1e-6

    def _sum(self, name: str, new: np.ndarray) -> np.ndarray:
        return _running(new, self.so_far, name)

    def match(self, shape: np.ndarray, tightness: bool = True):
        """Covariance of the unexplained bets with each column of `shape`.

        With `tightness` it also returns Fisher-transformed partial
        correlations, which reward a player who follows the count closely and
        not just on average.
        """
        xf = self._sum("xf", self.X[:, :, None] * shape[:, None, :])
        cov = self._sum("yf", self.y[:, None] * shape) - np.einsum("np,npk->nk", self.beta, xf)
        if not tightness:
            return cov, None
        ff = self._sum("ff", shape * shape) - np.einsum("npk,npk->nk", np.matmul(self.inv, xf), xf)
        # The small constant keeps a perfect fit over a handful of hands modest.
        noise = 0.01 * self.m + 0.1
        r = cov / np.sqrt((self.rss + noise)[:, None] * (ff + 1.0))
        return cov, np.arctanh(r.clip(-0.995, 0.995))


def _z(stat: np.ndarray, moved) -> np.ndarray:
    """Column 0 (the real count) against the phantom columns."""
    rest = stat[:, 1:]
    sd = rest.std(axis=1)
    return np.where(moved & (sd > 1e-6), (stat[:, 0] - rest.mean(axis=1)) / np.maximum(sd, 1e-6), 0.0)


def _decision_llr(decisions, n_rows: int, begin: int = 0, so_far: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Log likelihood ratio of count-led play against a fixed personal habit, from round `begin` on."""
    ins, plays = np.zeros(n_rows - begin), np.zeros(n_rows - begin)
    so_far = {} if so_far is None else so_far
    habit: dict[str, list[float]] = so_far.setdefault("habit", {})
    for d in decisions:
        follow = 0.03 + 0.94 / (1 + np.exp(-(d.tc - d.index) / 0.4))
        ab = habit.get(d.name)
        if ab is None:
            ab = habit[d.name] = [1.7, 0.3] if d.usual else [0.3, 1.7]
        p_habit = ab[0] / (ab[0] + ab[1])
        llr = np.log(follow / p_habit) if d.high else np.log((1 - follow) / (1 - p_habit))
        if d.high == d.usual:
            llr = min(llr, 0.0)      # plain basic strategy is never evidence of counting
        ab[0 if d.high else 1] += 1
        if d.row < n_rows:
            (ins if d.name == "insurance" else plays)[d.row - begin] += llr
    return _running(ins, so_far, "insurance"), _running(plays, so_far, "plays")


def _recent_cards(tc, shoe, known: np.ndarray | None = None) -> np.ndarray:
    """Fading memory of how the count moved over the last few rounds. `known` is the answer for the first rounds."""
    out = np.zeros((len(tc), 2))
    begin = 0 if known is None else len(known)
    if begin:
        out[:begin] = known
    for i in range(max(begin, 1), len(tc)):
        if shoe[i] == shoe[i - 1]:
            out[i] = out[i - 1] * (0.4, 0.7) + tc[i] - tc[i - 1]
    return out


LINGER = [(keep, up, down) for up in (4, 6) for keep, down in ((0.65, -0.5), (0.78, -2.5))]


class Lingering:
    """A hunch that stays: up a step while many small cards came lately, down only when the feeling has clearly gone.

    One column for each of two sizes of trigger, each the average of a quick memory
    and a slow one. Three steps at most. `add` works out only the rounds after those it has seen.
    """
    KEEP, UP, DOWN = np.array(LINGER, float).T

    def __init__(self):
        self.steps = np.zeros((0, len(LINGER)))
        self.feeling = np.zeros(len(LINGER))

    def add(self, running, shoe) -> np.ndarray:
        """`running` is the running count of every round so far."""
        begin = len(self.steps)
        out = np.concatenate([self.steps, np.zeros((len(running) - begin, len(LINGER)))])
        for i in range(max(begin, 1), len(running)):
            if shoe[i] != shoe[i - 1]:
                self.feeling = np.zeros(len(LINGER))
            else:
                self.feeling = self.feeling * self.KEEP + running[i] - running[i - 1]
                out[i] = np.where(self.feeling >= self.UP, np.minimum(out[i - 1] + 1, 3),
                                  np.where(self.feeling <= self.DOWN, 0, out[i - 1]))
        self.steps = out
        return out.reshape(len(running), 2, 2).mean(axis=2)


def _lingering(running, shoe) -> np.ndarray:
    return Lingering().add(running, shoe)


@dataclass
class _SoFar:
    """What the rounds already worked out leave behind for the next one."""
    decks: int
    rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 9)))
    decisions: list = field(default_factory=list)       # values, as a recount changes a Decision in place
    choices: list = field(default_factory=list)
    out: np.ndarray = field(default_factory=lambda: np.zeros((0, len(NAMES))))     # the slow features, one line per round
    phantoms: np.ndarray = field(default_factory=lambda: np.zeros((0, STRATEGY_PHANTOMS)))
    recent: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    hunches: Recent = field(default_factory=Recent)
    lingering: Lingering = field(default_factory=Lingering)
    moments: Moments = field(default_factory=Moments)
    sums: dict[str, dict] = field(default_factory=lambda: {
        k: {} for k in ("walk", "luck", "plays", "bets", "bets_older", "bets_lingering", "money", "money_older", "presence")})

    def leads_to(self, rows, decisions, choices, decks) -> bool:
        """Is this the same session with nothing changed, only rounds added?"""
        n, d, c = len(self.rows), len(self.decisions), len(self.choices)
        return (decks == self.decks and n <= len(rows) and np.array_equal(rows[:n], self.rows)
                and decisions[:d] == self.decisions and choices[:c] == self.choices
                and all(x[0] >= n for x in decisions[d:]) and all(x[0] >= n for x in choices[c:]))


def _slow_features(log: PlayerLog, a: np.ndarray, decks: int) -> np.ndarray:
    """The features that need sums over all earlier rounds, one line per round watched. Only new rounds are worked out."""
    n = len(a)
    decisions = [(d.row, d.name, d.high, d.tc, d.index, d.usual) for d in log.decisions]
    choices = list(log.choices)
    old = log.memo.pop("features", None)        # taken out while in use, as in strategies.py
    if old is None or not old.leads_to(a, decisions, choices, decks):
        old = _SoFar(decks)
    begin, sums = len(old.rows), old.sums
    if begin < n:
        played = a[:, PLAYED] > 0
        bet, tc, shoe, depth = a[:, BET], a[:, TC], a[:, SHOE], a[:, DEPTH]
        phantoms = phantom_counts(depth, shoe, decks, begin, sums["walk"])
        counts = np.column_stack([tc[begin:], phantoms])
        line = counts.clip(-4, 7)
        ramp = (counts - 0.5).clip(0, 5)
        X = _controls(played, a[:, OUTCOME], shoe, depth / (52 * decks), tc, begin, sums["luck"])
        old.recent = _recent_cards(tc, shoe, old.recent)
        recent = old.recent[begin:]
        old.phantoms = np.concatenate([old.phantoms, phantoms[:, :STRATEGY_PHANTOMS]])
        hunches = recent_counts(a, decks, old.hunches)
        lingering = old.lingering.add(tc * np.maximum(decks - depth / 52, 0.25), shoe)
        out = np.zeros((n - begin, len(NAMES)))

        first = bet[np.argmax(played)]
        now = np.flatnonzero(played[begin:])
        if len(now):
            # Does each bet follow the count, given the bet before it? A player who
            # disguises the ramp by moving slowly, or only after wins, still moves in
            # the direction the count points; a hunch that lingers does not.
            idx = np.flatnonzero(played)
            y = np.log(bet[idx] / first)
            last_bet = np.r_[0.0, y[:-1]][-len(now):]
            carried = np.r_[False, shoe[idx][1:] == shoe[idx][:-1]][-len(now):]
            y = y[-len(now):]
            won = X[now][:, 1] > 0
            habits = np.column_stack([X[now], last_bet * carried, last_bet * carried * won, ~carried])
            bets = _Fit(y, habits, sums["bets"])
            out[now, F["z_bets"]] = _z(bets.match(ramp[now])[1], bets.moved)
            # The same with what the last few rounds could explain taken out.
            bets_older = _Fit(y, np.column_stack([habits, recent[now]]), sums["bets_older"])
            out[now, F["z_bets_older"]] = _z(bets_older.match(ramp[now])[1], bets_older.moved)
            # And with a hunch that lingers taken out.
            bets_steady = _Fit(y, np.column_stack([habits, lingering[begin:][now]]), sums["bets_lingering"])
            out[now, F["z_bets_lingering"]] = _z(bets_steady.match(ramp[now])[1], bets_steady.moved)
        # Is more money on the table when the count is good? Rounds sat out count as nothing bet.
        money = _Fit(bet[begin:] / first, X, sums["money"])
        out[:, F["z_money"]] = _z(money.match(line, False)[0], money.moved)
        # The same with what the last few rounds could explain taken out. Only the older cards of the shoe are left.
        older = _Fit(bet[begin:] / first, np.column_stack([X, recent]), sums["money_older"])
        out[:, F["z_money_older"]] = _z(older.match(line, False)[0], older.moved)
        # Does the player join and leave with the count? Until a round is sat out there is nothing to see.
        presence = _Fit(played[begin:].astype(float), X[:, [0, 6, 7]], sums["presence"], by_column=True)
        out[:, F["z_presence"]] = _z(presence.match(line, False)[0], presence.moved)

        ins, plays = _decision_llr(log.decisions[len(old.decisions):], n, begin, sums["plays"])
        out[:, F["insurance_llr"]], out[:, F["plays_llr"]] = ins, plays
        out[:, F["strategy"]:F["raises"]] = strategy_evidence(log, decks, old.phantoms, recent=hunches)[begin:]
        out[:, F["raises"]:F["z_money_older"]] = moment_evidence(a, decks, old.phantoms, hunches, lingering, old.moments)[begin:]
        old.rows, old.decisions, old.choices = a, decisions, choices
        old.out = np.concatenate([old.out, out])
    # A decision about a round that is not in `rows` can't be carried on from.
    if all(d[0] < n for d in decisions) and all(c[0] < n for c in choices):
        log.memo["features"] = old
    return old.out


def features(log: PlayerLog, decks: int) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix with one line per round played, and the row it belongs to."""
    if not log.rows:
        return np.zeros((0, len(NAMES))), np.zeros(0, int)
    a = np.asarray(log.rows, float)
    n = len(a)
    idx = np.flatnonzero(a[:, PLAYED] > 0)
    if not len(idx):
        return np.zeros((0, len(NAMES))), idx
    out = _slow_features(log, a, decks)[idx]

    def put(name, values):
        out[:, F[name]] = values

    m = np.arange(1, len(idx) + 1)
    t, b = a[idx, TC], a[idx, BET]
    # Each true count is worth about half a percent, so this is the edge (in %)
    # gained by betting more at good counts than an unweighted player would.
    put("edge_gain", 0.5 * (np.cumsum(b * t) / np.cumsum(b) - np.cumsum(t) / m) * m / (m + 20))
    wrong, made = np.zeros(n), np.zeros(n)
    for r, ok in log.choices:
        if r < n:
            made[r] += 1
            wrong[r] += not ok
    # A misread card can make a perfect play look like a mistake. The dealer has
    # no choices, so slips by the dealer show how often that happens here. That
    # many mistakes are forgiven, but on a poor feed nobody can be shown to
    # make none, so half of them always stay.
    invented = FALSE_MISTAKES * np.cumsum(a[:, CHECK] == DEALER_SLIP) / (np.cumsum(a[:, CHECK] != UNKNOWN) + 20)
    rate = (np.cumsum(wrong) + 0.6) / (np.cumsum(made) + 20)
    put("basic_errors", np.maximum(rate - invented, np.minimum(rate, invented / 2))[idx])
    put("log_hands", np.log(m))
    # Includes rounds sat out, but not shoes sat out from start to end. Those say
    # something about when the player plays, and being away is not being watched.
    put("log_watched", np.log(np.cumsum(bet_in_shoe(a))[idx]))
    return out, idx
