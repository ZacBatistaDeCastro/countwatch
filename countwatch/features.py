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

Every feature for round n uses rounds 1..n only.
"""

from __future__ import annotations

import numpy as np

from .tracker import BET, CHECK, DEALER_SLIP, DEPTH, OUTCOME, PLAYED, SHOE, TC, UNKNOWN, PlayerLog

NAMES = ("z_bets", "z_money", "z_presence", "insurance_llr", "plays_llr", "basic_errors",      # used in the score
         "edge_gain", "log_hands", "log_watched")
F = {n: i for i, n in enumerate(NAMES)}

PHANTOMS = 256
FALSE_MISTAKES = 0.6         # mistakes a faulty feed invents per decision, for each dealer slip per round
_SIGMA2 = 40 / 52            # variance of a Hi-Lo tag
_noise = np.random.default_rng(20261223).standard_normal((4096, PHANTOMS))


def _noise_rows(n: int) -> np.ndarray:
    global _noise
    while n > len(_noise):
        more = np.random.default_rng(20261223 + len(_noise)).standard_normal(_noise.shape)
        _noise = np.concatenate([_noise, more])
    return _noise[:n]


def phantom_counts(depth: np.ndarray, shoe: np.ndarray, decks: int) -> np.ndarray:
    """True counts of random shoes at the same depths, one column per phantom.

    In a shuffled shoe the true count is a random walk in t = s / (N - s), with
    s cards dealt from N, so phantom paths need only independent normal steps.
    """
    n_cards = 52 * decks
    s = np.minimum(depth, n_cards - 13)
    t = s / (n_cards - s)
    new = np.r_[True, shoe[1:] != shoe[:-1]]
    step = np.where(new, t, t - np.r_[0, t[:-1]]).clip(0)
    walk = np.cumsum(_noise_rows(len(s)) * (52 * np.sqrt(_SIGMA2 * step / (n_cards - 1)))[:, None], axis=0)
    starts = np.flatnonzero(new)
    before = np.zeros((len(starts), walk.shape[1]))
    before[1:] = walk[starts[1:] - 1]
    return walk - before[np.cumsum(new) - 1]


def _controls(played, outcome, shoe, dealt, tc) -> np.ndarray:
    """What an ordinary player reacts to: last result, streaks, luck this shoe.

    The change in the count over the last round is included too. Someone who
    raises because "no tens came out just then" follows one round, a counter
    follows the whole shoe.

    Depth is included because a camera that misses court cards more often than
    small ones makes the count drift upwards through every shoe.
    """
    out = np.empty((len(played), 10))
    wins = losses = 0
    last = shoe_net = 0.0
    current = -1
    for i in range(len(played)):
        moved = tc[i] - tc[i - 1] if shoe[i] == current else 0.0
        if shoe[i] != current:
            current, shoe_net = shoe[i], 0.0
        out[i] = (1.0, last, min(wins, 6), min(losses, 6), min(2.0 ** losses, 32) / 8, shoe_net / 4,
                  dealt[i], dealt[i] ** 2, moved, max(moved, 0.0))
        if played[i]:
            o = outcome[i]
            last = float(np.sign(o))
            shoe_net += last
            if o > 0:
                wins, losses = wins + 1, 0
            elif o < 0:
                wins, losses = 0, losses + 1
    return out


class _Fit:
    """Regression of `y` on `X` for every prefix, matched with count shapes."""

    def __init__(self, y: np.ndarray, X: np.ndarray, ridge: float = 1e-3):
        n, p = X.shape
        xx = np.cumsum(X[:, :, None] * X[:, None, :], axis=0) + ridge * np.eye(p)
        self.X, self.y = X, y
        self.inv = np.linalg.inv(xx)
        xy = np.cumsum(X * y[:, None], axis=0)
        self.beta = np.einsum("npq,nq->np", self.inv, xy)
        fitted = (self.beta * xy).sum(axis=1)
        self.rss = (np.cumsum(y * y) - fitted).clip(1e-9)
        m = np.arange(1, n + 1)
        self.moved = np.cumsum(y * y) - np.cumsum(y) ** 2 / m > 1e-6

    def match(self, shape: np.ndarray, tightness: bool = True):
        """Covariance of the unexplained bets with each column of `shape`.

        With `tightness` it also returns Fisher-transformed partial
        correlations, which reward a player who follows the count closely and
        not just on average.
        """
        xf = np.cumsum(self.X[:, :, None] * shape[:, None, :], axis=0)
        cov = np.cumsum(self.y[:, None] * shape, axis=0) - np.einsum("np,npk->nk", self.beta, xf)
        if not tightness:
            return cov, None
        ff = np.cumsum(shape * shape, axis=0) - np.einsum("npk,npk->nk", np.matmul(self.inv, xf), xf)
        # The small constant keeps a perfect fit over a handful of hands modest.
        noise = 0.01 * np.arange(1, len(shape) + 1) + 0.1
        r = cov / np.sqrt((self.rss + noise)[:, None] * (ff + 1.0))
        return cov, np.arctanh(r.clip(-0.995, 0.995))


def _z(stat: np.ndarray, moved) -> np.ndarray:
    """Column 0 (the real count) against the phantom columns."""
    rest = stat[:, 1:]
    sd = rest.std(axis=1)
    return np.where(moved & (sd > 1e-6), (stat[:, 0] - rest.mean(axis=1)) / np.maximum(sd, 1e-6), 0.0)


def _decision_llr(log: PlayerLog, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Log likelihood ratio of count-led play against a fixed personal habit."""
    ins, plays = np.zeros(n_rows), np.zeros(n_rows)
    habit: dict[str, list[float]] = {}
    for d in log.decisions:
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
            (ins if d.name == "insurance" else plays)[d.row] += llr
    return np.cumsum(ins), np.cumsum(plays)


def _recent_cards(tc, shoe) -> np.ndarray:
    """Fading memory of how the count moved over the last few rounds."""
    out = np.zeros((len(tc), 2))
    for i in range(1, len(tc)):
        if shoe[i] == shoe[i - 1]:
            out[i] = out[i - 1] * (0.4, 0.7) + tc[i] - tc[i - 1]
    return out


def features(log: PlayerLog, decks: int, forget_recent: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix with one line per round played, and the row it belongs to.

    `forget_recent` also removes anything the last few rounds could explain. It
    is used to tell a reviewer that an alert may be a hunch, not to score.
    """
    if not log.rows:
        return np.zeros((0, len(NAMES))), np.zeros(0, int)
    a = np.asarray(log.rows, float)
    n = len(a)
    played = a[:, PLAYED] > 0
    bet, tc, shoe = a[:, BET], a[:, TC], a[:, SHOE]
    idx = np.flatnonzero(played)

    counts = np.column_stack([tc, phantom_counts(a[:, DEPTH], shoe, decks)])
    line = counts.clip(-4, 7)
    ramp = (counts - 0.5).clip(0, 5)
    X = _controls(played, a[:, OUTCOME], shoe, a[:, DEPTH] / (52 * decks), tc)

    if forget_recent:
        X = np.column_stack([X, _recent_cards(tc, shoe)])

    out = np.zeros((len(idx), len(NAMES)))

    def put(name, values):
        out[:, F[name]] = values

    # Does each bet follow the count, given the bet before it? A player who
    # disguises the ramp by moving slowly, or only after wins, still moves in
    # the direction the count points; a hunch that lingers does not.
    y = np.log(bet[idx] / bet[idx[0]])
    last_bet = np.r_[0.0, y[:-1]]
    carried = np.r_[False, shoe[idx][1:] == shoe[idx][:-1]]
    won = X[idx][:, 1] > 0
    bets = _Fit(y, np.column_stack([X[idx], last_bet * carried, last_bet * carried * won, ~carried]))
    put("z_bets", _z(bets.match(ramp[idx])[1], bets.moved))
    # Is more money on the table when the count is good? Rounds sat out count as nothing bet.
    money = _Fit(bet / bet[idx[0]], X)
    put("z_money", _z(money.match(line, False)[0], money.moved)[idx])
    # Does the player join and leave with the count?
    if not played.all():
        presence = _Fit(played.astype(float), X[:, [0, 6, 7]])
        put("z_presence", _z(presence.match(line, False)[0], presence.moved)[idx])

    m = np.arange(1, len(idx) + 1)
    t, b = tc[idx], bet[idx]
    # Each true count is worth about half a percent, so this is the edge (in %)
    # gained by betting more at good counts than an unweighted player would.
    put("edge_gain", 0.5 * (np.cumsum(b * t) / np.cumsum(b) - np.cumsum(t) / m) * m / (m + 20))
    ins, plays = _decision_llr(log, n)
    put("insurance_llr", ins[idx])
    put("plays_llr", plays[idx])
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
    put("log_watched", np.log(idx + 1))        # includes rounds sat out
    return out, idx
