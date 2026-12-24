"""Scores players and decides when to alert.

The score is a weighted sum of five numbers (`evidence`) plus an allowance for
how long the player has been watched. The weights are in model.json and can be
read by hand. Reasons are shown only once the score has been worth watching, so
a stray match never reads as an accusation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .features import NAMES, F, features
from .second import SecondOpinion
from .tracker import BET, CHECK, FITS, PLAYED, ROUND, SHOE, TC, UNKNOWN, PlayerLog, poor_feed

MODEL_PATH = Path(__file__).with_name("model.json")
ALERT_LINE = 80.0      # scores are scaled so that the calibrated threshold sits here
WATCH_LINE = 50.0
MIN_PLAYED = 5         # bets needed as well as `min_hands` rounds watched


EVIDENCE = ("bets", "money", "presence", "decisions", "mistakes")


def evidence(X: np.ndarray) -> np.ndarray:
    """The five numbers behind the score, one line per hand.

    bets       each bet follows the count, given the bet before (standard deviations)
    money      more money is out when the count is good (standard deviations)
    presence   the player joins and leaves with the count (standard deviations)
    decisions  insurance and close plays follow the count (log likelihood ratio)
    mistakes   basic strategy mistakes per 10 decisions; counters make few

    The size of the bet spread is left out on purpose. It catches a few more
    counters, but it makes the false alarm rate depend on the ordinary players
    we happened to simulate: anyone with big swings starts closer to an alert.
    """
    X = np.asarray(X, float)
    z = X[:, [F["z_bets"], F["z_money"], F["z_presence"]]].clip(-3, 9)
    decisions = X[:, [F["insurance_llr"], F["plays_llr"]]].clip(-8, 12).sum(axis=1)
    return np.column_stack([z, decisions, 10 * X[:, F["basic_errors"]].clip(0, 0.15)])


def patience(X: np.ndarray) -> np.ndarray:
    """Asks for more evidence early on and less later.

    The score is checked after every hand, so early luck uses up the false
    alarm allowance. Spending it later catches more counters for the same rate,
    at the cost of slightly later alerts.
    """
    # Held level beyond 400 rounds, the longest session used for calibration.
    return 1.5 * (np.asarray(X, float)[:, F["log_watched"]].clip(None, np.log(400)) - np.log(100))


HUNCH_NOTE = ("Caution: the last few rounds explain these bets about as well as the whole shoe does, "
              "so this may be a hunch about recent cards.")
SECOND_NOTE = ("Review first: a separate neural network also finds strong signs of counting. "
               "It cannot say why, so it never raises an alert.")


@dataclass
class Assessment:
    player: str
    hands: int
    score: float                     # 0-100, alert line at 80
    alert: bool                      # crossed the line at any point this session
    alert_hand: int | None           # hands played when it first crossed
    second_hand: int | None = None   # when the second opinion first agreed that this is worth a look
    strong: bool = False             # also crossed the stricter 1-in-1000 line
    enough_evidence: bool = False    # False means "clear" cannot be concluded yet
    can_alert: bool = False          # enough rounds and bets seen for an alert to be possible
    poor_feed: bool = False          # cards misread or a shuffle missed, so a low score means nothing
    reasons: list[str] = field(default_factory=list)
    evidence: dict[str, float] = field(default_factory=dict)
    scores: list[float] = field(default_factory=list)   # after each hand played
    rounds: list[int] = field(default_factory=list)     # table round of each score

    def to_dict(self) -> dict:
        return asdict(self)


class Detector:
    def __init__(self, model: dict, second: SecondOpinion | None = None):
        self.second = second
        if list(model["weights"]) != list(EVIDENCE):
            raise ValueError("model was trained on different evidence; run scripts/train.py")
        self.weights = np.array(list(model["weights"].values()))
        self.threshold = model["threshold"]
        self.min_hands = model["min_hands"]
        # The score at which only 1 ordinary session in 1000 would alert.
        self.strong_line = 100 / (1 + np.exp(-(model["strict_threshold"] - self.threshold + np.log(4))))

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> "Detector":
        return cls(json.loads(Path(path).read_text()), SecondOpinion.load())

    def logit(self, X: np.ndarray) -> np.ndarray:
        return evidence(X) @ self.weights + patience(X)

    def score(self, X: np.ndarray) -> np.ndarray:
        """0-100 for each line of X. The calibrated threshold maps to 80."""
        s = 100 / (1 + np.exp(-(self.logit(X) - self.threshold + np.log(4)).clip(-50, 50)))
        return np.where(self.enough_hands(X), s, np.minimum(s, ALERT_LINE - 0.1))

    def enough_hands(self, X: np.ndarray) -> np.ndarray:
        """False where there are too few hands to alert on, however striking they look."""
        return ((X[:, F["log_watched"]] >= np.log(self.min_hands) - 1e-6)
                & (X[:, F["log_hands"]] >= np.log(MIN_PLAYED) - 1e-6))

    def second_opinion(self, rows, X: np.ndarray, idx: np.ndarray, decks: int) -> np.ndarray:
        """Hands at which the second opinion backs a score that is already worth watching."""
        if self.second is None or not len(X):
            return np.zeros(len(X), bool)
        return (self.score(X) >= WATCH_LINE) & self.enough_hands(X) & self.second.agrees(rows, X, idx, decks)

    def assess(self, log: PlayerLog, decks: int) -> Assessment:
        X, idx = features(log, decks)
        if not len(X):
            return Assessment(log.player, 0, 0.0, False, None, poor_feed=log.lost_count)
        poor = log.lost_count or badly_read(np.asarray(log.rows, float))
        s = self.score(X)
        rows = np.asarray(log.rows, float)
        alert_hand, second_hand = (int(np.argmax(hit)) + 1 if hit.any() else None
                                   for hit in (s >= ALERT_LINE, self.second_opinion(rows, X, idx, decks)))
        watched = s.max() >= WATCH_LINE
        why = reasons(X[-1], rows) if watched else []
        if watched and maybe_hunch(X[-1], features(log, decks, forget_recent=True)[0][-1]):
            why.append(HUNCH_NOTE)
        if second_hand:
            why.append(SECOND_NOTE)
        return Assessment(
            log.player, len(X), round(float(s[-1]), 1), alert_hand is not None,
            alert_hand, second_hand, bool(s.max() >= self.strong_line),
            enough_evidence(rows) and not poor, bool(self.enough_hands(X)[-1]), poor, why,
            {n: round(float(v), 3) for n, v in zip(NAMES, X[-1])},
            [round(float(v), 1) for v in s], [int(r) for r in rows[idx, ROUND]])


def maybe_hunch(x: np.ndarray, without_recent: np.ndarray) -> bool:
    """Does the match with the count vanish once the last few rounds are allowed for?"""
    return bool(x[F["z_bets"]] >= 2 and max(without_recent[F["z_bets"]], x[F["z_presence"]]) < 2)


def badly_read(rows: np.ndarray) -> bool:
    return poor_feed((rows[:, CHECK] > FITS).sum(), (rows[:, CHECK] != UNKNOWN).sum())


def enough_evidence(rows: np.ndarray) -> bool:
    """Has this player had a fair chance to give themselves away?

    A counter who never sees a good count bets like anyone else, so a low score
    means little until there have been several shoes, some of them favourable.
    """
    played = rows[:, PLAYED] > 0
    good = rows[:, TC] >= 1.5
    return bool(played.sum() >= 50 and len(np.unique(rows[:, SHOE])) >= 4
                and good.sum() >= 8 and len(np.unique(rows[good, SHOE])) >= 2)


def reasons(x: np.ndarray, rows: np.ndarray) -> list[str]:
    """Plain-language evidence for a human reviewer, strongest first."""
    v = dict(zip(NAMES, x))
    play = rows[rows[:, PLAYED] > 0]
    bet, tc = play[:, BET], play[:, TC]
    found = []                 # (order, text): betting evidence always leads
    z = max(v["z_bets"], v["z_money"])
    if z >= 2:
        hi, lo = bet[tc >= 2], bet[tc < 1]
        text = f"Bets follow the count {z:.1f} standard deviations better than chance."
        if len(hi) and len(lo) and hi.mean() > lo.mean():
            text = (f"Bets {hi.mean() / lo.mean():.1f} times as much when the cards favour the player: {hi.mean():,.0f} on average "
                    f"at true count 2 or more, {lo.mean():,.0f} below 1. That fits the count {z:.1f} standard deviations better than chance.")
        found.append((100 + z, text))
    if v["z_presence"] >= 2:
        out = rows[rows[:, PLAYED] == 0]
        found.append((100 + v["z_presence"], "Plays when the count is good and stays out when it is bad: average true "
                      f"count {tc.mean():+.1f} on rounds played, {out[:, TC].mean():+.1f} on rounds skipped."))
    if v["insurance_llr"] >= 1.5:
        found.append((v["insurance_llr"], "Takes insurance when the count justifies it and declines when it does not."))
    if v["plays_llr"] >= 1.5:
        found.append((v["plays_llr"], "Changes playing decisions (such as 16 against a 10) in step with the count."))
    if found and v["basic_errors"] < 0.02:
        found.append((0.1, "Makes almost no basic strategy mistakes."))
    if found and v["edge_gain"] > 0.1:
        found.append((0.05, f"Bet timing is worth about {v['edge_gain']:.1f}% of the amount wagered."))
    return [t for _, t in sorted(found, key=lambda f: -f[0])]
