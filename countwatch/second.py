"""Second opinion: a small neural network that reads the session round by round.

It was trained separately and notices many disguised counters and short visits
that the score misses. But it cannot say why, and on unfamiliar players it
raises too many false alarms. So it never raises an alert. It only marks
players whose score is already worth watching, to tell the reviewer where to
look first.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import F
from .tracker import BET, DEPTH, OUTCOME, PLAYED, SHOE, SPOTS, TC, bet_in_shoe

FOLDER = Path(__file__).parent
MEMORY = (0.5, 0.75)      # how fast the two fading memories of recent cards fade


def inputs(rows: np.ndarray, X: np.ndarray, idx: np.ndarray, decks: int) -> np.ndarray:
    """23 plain facts for every round watched, each known by the time of the bet or that round's end."""
    r = np.asarray(rows, np.float32)
    n = len(r)
    played = r[:, PLAYED] > 0
    new_shoe = np.r_[True, r[1:, SHOE] != r[:-1, SHOE]]
    tc, outcome = r[:, TC], r[:, OUTCOME]
    running = tc * np.maximum(decks - r[:, DEPTH] / 52, 0.25)
    moved = np.where(new_shoe, 0, np.r_[0, np.diff(running)])
    log_bet = np.log(np.maximum(r[:, BET], 1)).astype(float)

    memory = np.zeros((n, 2))
    before = np.zeros((n, 6))      # last bet, lowest, highest, last result, wins and losses in a row
    last = low = high = result = 0.0
    wins = losses = 0
    started = False
    for i in range(n):
        if not new_shoe[i]:
            memory[i] = memory[i - 1] * MEMORY + moved[i]
        if played[i]:
            if not started:
                last = low = high = log_bet[i]
                started = True
            low, high = min(low, log_bet[i]), max(high, log_bet[i])
        before[i] = last, low, high, result, wins, losses
        if played[i]:
            last, result = log_bet[i], float(np.sign(outcome[i]))
            if result > 0:
                wins, losses = wins + 1, 0
            elif result < 0:
                wins, losses = 0, losses + 1
    last, low, high, result, wins, losses = before.T
    bet = np.where(played, log_bet, last)
    decisions = np.zeros((n, 3))
    decisions[idx] = np.diff(X[:, [F["insurance_llr"], F["plays_llr"], F["basic_errors"]]], axis=0, prepend=0) * (1, 1, 20)
    return np.column_stack([
        played, bet - low, bet - last, high - low, (bet - last) * result,
        tc.clip(-6, 8) / 3, (tc - 0.5).clip(0, 5) / 2, tc >= 1, tc >= 2, tc >= 3,
        r[:, DEPTH] / (52 * decks), new_shoe, moved / 4, memory / 6,
        result, np.minimum(wins, 5) / 3, np.minimum(losses, 5) / 3, decisions.clip(-3, 3),
        r[:, SPOTS] == 2, np.full(n, decks / 6)]).astype(np.float32)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class SecondOpinion:
    def __init__(self, weights: dict[str, np.ndarray], lines: dict[str, float]):
        self.w, self.lines = weights, lines

    @classmethod
    def load(cls, folder=FOLDER) -> "SecondOpinion":
        with np.load(Path(folder) / "second.npz") as f:      # plain arrays, never pickles
            weights = {k: f[k] for k in f.files}
        return cls(weights, json.loads((Path(folder) / "second.json").read_text()))

    def forward(self, x: np.ndarray, memo: dict | None = None) -> np.ndarray:
        """One layer in, a gated recurrent layer, two layers out. One number per round.

        The recurrent layer goes round by round. What it held after each round is kept in
        `memo`, and it goes on from the first round where what comes in is not the same.
        """
        w = self.w
        x = np.maximum(x @ w["i.0.weight"].T + w["i.0.bias"], 0)
        gates = x @ w["g.weight_ih_l0"].T + w["g.bias_ih_l0"]
        size = gates.shape[1] // 3
        states = np.empty((len(x), size), np.float32)
        old_gates, old_states = (memo or {}).get("second", (gates[:0], states[:0]))
        n = min(len(gates), len(old_gates))
        same = (gates[:n] == old_gates[:n]).all(axis=1)
        begin = n if same.all() else int(np.argmin(same))
        states[:begin] = old_states[:begin]
        state = states[begin - 1] if begin else np.zeros(size, np.float32)
        for i, g in enumerate(gates[begin:], begin):
            k = w["g.weight_hh_l0"] @ state + w["g.bias_hh_l0"]
            reset = _sigmoid(g[:size] + k[:size])
            keep = _sigmoid(g[size:2 * size] + k[size:2 * size])
            new = np.tanh(g[2 * size:] + reset * k[2 * size:])
            state = (1 - keep) * new + keep * state
            states[i] = state
        if memo is not None:
            memo["second"] = gates, states
        hidden = np.maximum(states @ w["o.1.weight"].T + w["o.1.bias"], 0)
        return (hidden @ w["o.3.weight"].T + w["o.3.bias"])[:, 0]

    def agrees(self, rows, X: np.ndarray, idx: np.ndarray, decks: int, memo: dict | None = None) -> np.ndarray:
        """For each hand: is the network over its strict line?"""
        watched = X[:, F["log_watched"]]
        # The network was trained without the shoes a player sat out from start to end.
        rows = np.asarray(rows, float)
        keep = bet_in_shoe(rows)
        rows, idx = rows[keep], np.cumsum(keep)[idx] - 1
        score = self.forward(inputs(rows, X, idx, decks), memo)[idx] + self.lines["patience"] * (watched - np.log(100))
        return score > self.lines["line"]
