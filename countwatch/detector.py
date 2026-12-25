"""Scores players and decides when to alert.

The score is a weighted sum of nine numbers (`evidence`) plus an allowance for
how long the player has been watched. The weights are in model.json and can be
read by hand. Reasons are shown only once the score has been worth watching, so
a stray match never reads as an accusation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .edge import LEVEL, in_words, names
from .features import NAMES, F, _recent_cards, features
from .rules import Rules
from .second import SecondOpinion
from .tracker import BET, CHECK, FITS, PLAYED, ROUND, SHOE, TC, UNKNOWN, PlayerLog, bet_in_shoe, big_bets_unread, poor_feed, read_for_sure

MODEL_PATH = Path(__file__).with_name("model.json")
ALERT_LINE = 80.0      # scores are scaled so that the calibrated threshold sits here
WATCH_LINE = 50.0
MIN_PLAYED = 5         # bets needed as well as `min_hands` rounds watched


EVIDENCE = ("bets", "money", "presence", "decisions", "mistakes", "strategy", "rival", "recent", "moments")


def evidence(X: np.ndarray) -> np.ndarray:
    """The nine numbers behind the score, one line per hand.

    bets       each bet follows the count, given the bet before, also after allowing for a hunch that lingers (standard deviations)
    money      more money is out when the count is good, also after the last few rounds are allowed for (standard deviations)
    presence   the player joins and leaves with the count (standard deviations). Counts towards an alert only while
               the moments of joining and leaving agree: over a few long spells, luck alone can put a player in the good rounds
    decisions  insurance and close plays follow the count (log likelihood ratio)
    mistakes   basic strategy mistakes per 10 decisions; counters make few
    strategy   some profitable strategy fits the bets on this count, more than on phantom counts (standard deviations)
    rival      how far that explanation beats the best innocent one: chance, habit or a hunch (log odds)
    recent     below zero when the last few rounds alone explain the bets better than the whole shoe does (log odds),
               unless something they can't explain still follows the whole shoe
    moments    the rounds where the player raises, sits down or leaves follow the count (log odds). Never below
               zero: most counters give no sign here, so its absence says nothing

    The size of the bet spread is left out on purpose. It catches a few more
    counters, but it makes the false alarm rate depend on the ordinary players
    we happened to simulate: anyone with big swings starts closer to an alert.
    """
    X = np.asarray(X, float)
    money = np.minimum(X[:, F["z_money"]], X[:, F["z_money_older"]])
    # A counter's bets partly look like a lingering hunch too, so a small loss is ignored.
    bets = np.minimum(X[:, F["z_bets"]], X[:, F["z_bets_lingering"]] + 1.25)
    z = np.column_stack([bets, money, X[:, F["z_presence"]]]).clip(-3, 9)
    z[:, 2] = np.where(X[:, F["comes_and_goes"]] < 0, z[:, 2].clip(None, 0), z[:, 2])
    decisions = X[:, [F["insurance_llr"], F["plays_llr"]]].clip(-8, 12).sum(axis=1)
    strategy = X[:, F["strategy"]].clip(-3, 9)
    rival = X[:, [F["over_chance"], F["over_habit"], F["over_hunch"]]].min(axis=1).clip(-6, 15)
    moments = X[:, [F["raises"], F["comes_and_goes"]]].max(axis=1).clip(0, 12)
    return np.column_stack([z, decisions, 10 * X[:, F["basic_errors"]].clip(0, 0.15), strategy, rival,
                            X[:, F["over_hunch"]].clip(-4, 0) * hunch_doubt(X), moments])


def hunch_doubt(X: np.ndarray) -> np.ndarray:
    """How much of the case for a hunch stands, from 1 down to 0.

    A counter can bet like a hunch player on purpose. The hunch then explains
    most bets, but not all: either the bets still follow the older cards of the
    shoe, or insurance and close plays follow the count. Someone who really goes
    by the last few rounds does neither. Either one, if strong, clears the hunch.
    A counter who bets partly on a hunch follows the older cards less clearly, so
    they start to clear it at 1.5 standard deviations and have done so at 3.
    """
    plays = X[:, [F["insurance_llr"], F["plays_llr"]]].clip(-8, 12).sum(axis=1)
    return (1 - (X[:, F["z_bets_older"]] - 1.5) / 1.5).clip(0, 1) * (1 - (plays - 1) / 2).clip(0, 1)


def patience(X: np.ndarray) -> np.ndarray:
    """Asks for more evidence early on and less later.

    The score is checked after every hand, so early luck uses up the false
    alarm allowance. Spending it later catches more counters for the same rate,
    at the cost of slightly later alerts.
    """
    # Held level beyond 400 rounds, the longest session used for calibration.
    return 1.5 * (np.asarray(X, float)[:, F["log_watched"]].clip(None, np.log(400)) - np.log(100))


HUNCH_NOTE = ("Caution: the last few rounds explain these bets better than the whole shoe does, so this may be "
              "a hunch about recent cards. Watch another 40 rounds before acting.")
FADED_NOTE = ("The score has dropped back under the alert line since the alert. In simulated play that is common for hunches "
              "and rare for counters.")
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
    poor_feed: bool = False          # cards misread, a shuffle missed, or most bets or the big ones unread, so a low score means nothing
    big_unread: bool = False         # the bets that could not be read come mostly at good counts
    unread: list[int] = field(default_factory=list)     # table rounds left out because the bet could not be read
    unsure: list[int] = field(default_factory=list)     # table rounds scored with a bet that is only the likeliest amount
    flag: str | None = None          # once there is an alert: does the counting beat the house? One of the names in edge.py
    level: str | None = None         # what that asks for: "alert" in full, "watch" or a "note". The alert stays on record either way
    full_hand: int | None = None     # hands played when it first was a full alert
    edge: dict | None = None         # the long-run result behind the name
    flags: list[str] = field(default_factory=list)      # the name after each hand from `alert_hand` on
    reasons: list[str] = field(default_factory=list)
    evidence: dict[str, float] = field(default_factory=dict)
    scores: list[float] = field(default_factory=list)   # after each hand played
    rounds: list[int] = field(default_factory=list)     # table round of each score

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def points(self) -> str:
        """The score in words. A low score on a feed that can't be judged means nothing, so no number is given for it."""
        blind = self.poor_feed and not self.alert and self.score < WATCH_LINE and not self.second_hand
        return "no score" if blind or not self.hands else f"score {self.score:.0f}"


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

    def second_opinion(self, rows, X: np.ndarray, idx: np.ndarray, decks: int, memo: dict | None = None) -> np.ndarray:
        """Hands at which the second opinion backs a score that is already worth watching."""
        if self.second is None or not len(X):
            return np.zeros(len(X), bool)
        worth_it = (self.score(X) >= WATCH_LINE) & self.enough_hands(X)
        return worth_it & self.second.agrees(rows, X, idx, decks, memo) if worth_it.any() else worth_it

    def named(self, log: PlayerLog, rules: Rules, X: np.ndarray, idx: np.ndarray, alert_hand: int | None) -> list:
        """Whether the counting beats the house, after each hand from the alert on: (name, edge) pairs."""
        if alert_hand is None:
            return []
        return names(log, rules, X[:, [F["plays_llr"], F["insurance_llr"]]], idx, alert_hand - 1)

    def assess(self, log: PlayerLog, rules: Rules | int) -> Assessment:
        """`rules` are the table's. With only a number of decks the score is the same, but nobody can say who beats the house."""
        if not isinstance(rules, Rules):
            rules = Rules(decks=rules, assumed=True)
        decks = rules.decks
        X, idx = features(log, decks)
        # A guess can raise a score, but like an unread bet it can't clear anyone.
        hidden = bool(big_bets_unread(*read_for_sure(log, np.asarray(log.rows, float)))[1][-1:].any())
        guessed = len(log.unsure)
        if not len(X):
            return Assessment(log.player, 0, 0.0, False, None, poor_feed=log.lost_count or mostly_unread(0, len(log.unread)), big_unread=hidden, unread=list(log.unread))
        poor = log.lost_count or badly_read(np.asarray(log.rows, float)) or mostly_unread(len(X) - guessed, len(log.unread) + guessed) or hidden
        s = self.score(X)
        rows = np.asarray(log.rows, float)
        alert_hand, second_hand = (int(np.argmax(hit)) + 1 if hit.any() else None
                                   for hit in (s >= ALERT_LINE, self.second_opinion(rows, X, idx, decks, log.memo)))
        named = self.named(log, rules, X, idx, alert_hand)
        flag, edge = named[-1] if named else (None, None)
        full = next((k for k, (name, _) in enumerate(named, alert_hand or 0) if LEVEL[name] == "alert"), None)
        watched = s.max() >= WATCH_LINE
        why = reasons(X[-1], rows) if watched else []
        if watched and maybe_hunch(X[-1]):
            why.append(HUNCH_NOTE)
        if named:
            why.append(in_words(edge, flag, hidden))
        if alert_hand and s[-1] < ALERT_LINE:
            why.append(FADED_NOTE)
        if second_hand:
            why.append(SECOND_NOTE)
        return Assessment(
            log.player, len(X), round(float(s[-1]), 1), alert_hand is not None,
            alert_hand, second_hand, bool(s.max() >= self.strong_line),
            enough_evidence(rows) and not poor, bool(self.enough_hands(X)[-1]), poor, hidden, list(log.unread), list(log.unsure),
            flag, LEVEL.get(flag), full, asdict(edge) if edge else None, [name for name, _ in named], why,
            {n: round(float(v), 3) for n, v in zip(NAMES, X[-1])},
            [round(float(v), 1) for v in s], [int(r) for r in rows[idx, ROUND]])


def maybe_hunch(x: np.ndarray) -> bool:
    """Do the last few rounds alone explain the bets better than the whole shoe does?"""
    return bool(x[F["over_hunch"]] < 0 and x[F["z_presence"]] < 2)


def disagreement(rows: np.ndarray, lately: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Bets on the rounds where the last few rounds and the whole shoe point opposite ways.

    First the bets when only the whole shoe was good, then those when only the
    recent cards were. A counter bets more on the first, a hunch on the second.
    `lately` is the memory of recent cards for these rows, if it is known already.
    """
    recent = (_recent_cards(rows[:, TC], rows[:, SHOE]) if lately is None else lately)[:, 1]
    played, tc, bet = rows[:, PLAYED] > 0, rows[:, TC], rows[:, BET]
    return bet[played & (tc >= 1.5) & (recent <= 0)], bet[played & (tc <= 0.5) & (recent >= 0.5)]


def badly_read(rows: np.ndarray) -> bool:
    """Were the shoes this player bet in read so badly that a low score means nothing?"""
    rows = rows[bet_in_shoe(rows)]
    return poor_feed((rows[:, CHECK] > FITS).sum(), (rows[:, CHECK] != UNKNOWN).sum())


def mostly_unread(judged: int, unread: int) -> bool:
    """Were more bets missed than read? The first few hands are too soon to say."""
    return unread >= 5 and unread > judged


def enough_evidence(rows: np.ndarray) -> bool:
    """Has this player had a fair chance to give themselves away?

    A counter who never sees a good count bets like anyone else, so a low score
    means little until there have been several shoes, some of them favourable.
    """
    rows = rows[bet_in_shoe(rows)]
    played = rows[:, PLAYED] > 0
    good = rows[:, TC] >= 1.5
    return bool(played.sum() >= 50 and len(np.unique(rows[:, SHOE])) >= 4
                and good.sum() >= 8 and len(np.unique(rows[good, SHOE])) >= 2)


def reasons(x: np.ndarray, rows: np.ndarray, lately: np.ndarray | None = None) -> list[str]:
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
    shoe, lately = disagreement(rows, lately)
    if found and min(len(shoe), len(lately)) >= 3:
        found.append((98, f"Where the two disagree: {shoe.mean():,.0f} on average when the whole shoe was good but the last few rounds "
                          f"were not ({len(shoe)} rounds), {lately.mean():,.0f} the other way round ({len(lately)} rounds). "
                          "A counter bets more on the first, a hunch on the second."))
    if v["z_presence"] >= 2 and v["comes_and_goes"] >= 0:
        out = rows[rows[:, PLAYED] == 0]
        found.append((100 + v["z_presence"], "Plays when the count is good and stays out when it is bad: average true "
                      f"count {tc.mean():+.1f} on rounds played, {out[:, TC].mean():+.1f} on rounds skipped."))
    rival = min(v["over_chance"], v["over_habit"], v["over_hunch"])
    if v["strategy"] >= 2 and rival > 1:
        found.append((99, "A betting strategy that makes money explains these bets better than luck, "
                      "the player's own habits or a hunch about recent cards."))
    if v["raises"] >= 3:
        found.append((98, "Raises come at the moments the count turns good, more than chance or the last few cards explain."))
    if v["comes_and_goes"] >= 3:
        found.append((97, "Sits down and leaves at the moments the count says to, more than chance or the last few cards explain."))
    if v["insurance_llr"] >= 1.5:
        found.append((v["insurance_llr"], "Takes insurance when the count justifies it and declines when it does not."))
    if v["plays_llr"] >= 1.5:
        found.append((v["plays_llr"], "Changes playing decisions (such as 16 against a 10) in step with the count."))
    if found and v["basic_errors"] < 0.02:
        found.append((0.1, "Makes almost no basic strategy mistakes."))
    return [t for _, t in sorted(found, key=lambda f: -f[0])]
