"""Turns the event stream into one row per round for each player.

The tracker works out everything the detector needs (count before the deal,
total bet, win or loss, playing decisions) from events alone. It never sees
which simulated player is which type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .count import RANKS, VALUES, CountEngine, rank_index
from .events import validate
from .rules import EDGE_RULES, Rules
from .cost import cost
from .strategy import INDEX_PLAYS, INSURANCE_INDEX, basic, hand_value

# Row columns.
PLAYED, BET, TC, DEPTH, SHOE, OUTCOME, ROUND, SPOTS, CHECK = range(9)


# CHECK says whether the cards of a round fit the rules of the game.
UNKNOWN, FITS, DEALER_SLIP, HAND_SLIP = -1, 0, 1, 2
SURE_PLAY = 0.8         # a play read with less confidence than this is not judged


@dataclass
class Decision:
    """One count-dependent choice: did the player take the high-count option?"""
    row: int
    name: str
    high: bool
    tc: float
    index: float
    usual: bool = False      # basic strategy already says to take the high-count option
    seen: np.ndarray | None = None      # cards read of each rank by then, per deck left


@dataclass
class PlayerLog:
    player: str
    rows: list[list[float]] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    choices: list[tuple[int, bool]] = field(default_factory=list)   # (row, matches basic strategy)
    slips: list[tuple[int, float]] = field(default_factory=list)    # (row, share of that round's bet lost) for each basic strategy mistake
    last_shoe: int = -1
    present: bool = False
    recording: str = ""      # tells one recording from another
    unread: list[int] = field(default_factory=list)      # table rounds with a bet that could not be read. They have no row
    missed: list[list[float]] = field(default_factory=list)     # [round, true count] of each of those rounds
    unsure: list[int] = field(default_factory=list)      # table rounds with a bet whose amount is only a guess. Their rows hold that guess
    lost_count: bool = False # a shuffle was probably missed, or the number of decks is wrong
    memo: dict = field(default_factory=dict, repr=False, compare=False)     # what scoring has worked out so far


@dataclass
class _Hand:
    values: list[int] = field(default_factory=list)
    stake: float = 0.0
    surrendered: bool = False
    due: int = 2             # cards the hand should hold after the actions seen
    odd: bool = False        # played in a way that nobody plays, so probably misread


def read_for_sure(log: PlayerLog, rows: np.ndarray) -> tuple[np.ndarray, list]:
    """The rows without those whose bet is only a guess, and `PlayerLog.missed` with them, as if nobody had guessed."""
    if not log.unsure or not len(rows):
        return rows, log.missed
    guessed = (rows[:, PLAYED] > 0) & np.isin(rows[:, ROUND], log.unsure)
    return rows[~guessed], log.missed + rows[guessed][:, [ROUND, TC]].tolist()


def bet_in_shoe(rows: np.ndarray) -> np.ndarray:
    """For each row: did the player bet at all in that shoe? False for shoes sat out from start to end."""
    return np.isin(rows[:, SHOE], rows[rows[:, PLAYED] > 0, SHOE])


def poor_feed(slips: int, checked: int) -> bool:
    """Are so many cards wrong that a low score means nothing? At this line about one card in twenty is wrong."""
    return bool(slips >= 4 and slips > 0.12 * checked)


def big_bets_unread(rows: np.ndarray, missed: list) -> tuple[np.ndarray, np.ndarray]:
    """After each round this player bet in: do the bets that could not be read come mostly at good counts?

    Tall stacks are the hardest to read. For a counter those are the bets that matter,
    and what is left looks like someone who never raises. So at good counts at least 3
    bets are missing, more than one in five, and twice as often as at other counts.
    Bets missed by chance are missing everywhere. Returns the rounds and the answers.
    """
    read = rows[rows[:, PLAYED] > 0] if len(rows) else np.zeros((0, 9))
    gone = np.asarray(missed, float).reshape(-1, 2)
    rounds, good = np.r_[read[:, ROUND], gone[:, 0]], np.r_[read[:, TC], gone[:, 1]] >= 1.5
    lost, order = np.arange(len(rounds)) >= len(read), np.argsort(rounds, kind="stable")
    rounds, good, lost = rounds[order], good[order], lost[order]
    lost_good, lost_rest = np.cumsum(good & lost), np.cumsum(~good & lost)
    share = lost_good / np.cumsum(good).clip(1)
    return rounds, (lost_good >= 3) & (share > 0.2) & (share > 2 * lost_rest / np.cumsum(~good).clip(1))


class Tracker:
    """Feed events with `feed`. Finished rounds appear in `logs`."""

    def __init__(self, rules: Rules | None = None, strict: bool = True):
        self.strict = strict
        self._open(rules or Rules(assumed=True))

    def _open(self, rules: Rules):
        self.rules = rules
        self.count = CountEngine(rules.decks)
        self.logs: dict[str, PlayerLog] = {}
        self.shoe = 0
        self.round = -1
        self.dealt: list[tuple[float, float, int, int, int]] = []  # (tc, depth, shoe, round, dealer) for every round
        self.unread: set[tuple[str, int]] = set()             # (player, round) with a bet nobody could read
        self.recording = ""
        self.first_cards = ""       # stands in for a recording id where there is none
        self.seen: list[np.ndarray] = []                      # before each round: ranks read, per deck left
        self.history: list[dict] = []                         # one summary per round, for display
        self.after: list[tuple[np.ndarray, float]] = []       # after each round: ranks read, decks not read
        self.warnings: list[dict] = []
        self.recounted: int | None = None                    # last round after which earlier counts were corrected
        self.warned_shoe = -1
        self.whole = False                                   # known: no shuffle was missed since the last one
        self.shoe_depth: dict[int, int] = {}                      # cards dealt per shoe
        self.faults: set[str] = set()
        self.dealer_slips = self.dealer_checked = 0
        self._clear_round()

    def _clear_round(self):
        self.pending: dict[str, dict[int, float]] = {}
        self.hands: dict[tuple[int, int], _Hand] = {}
        self.owner: dict[int, str] = {}
        self.guessed: set[str] = set()                       # players with a bet this round that is only a guess
        self.dealer: list[int] = []
        self.dealer_cards = 0
        self.insured: set[tuple[str, int]] = set()
        self.insurance_seen: np.ndarray | None = None
        self.offer_open = True
        self.decided: list[tuple[str, int, Decision]] = []
        self.chosen: list[tuple[str, int, bool, float]] = []     # the last is the money lost on average
        self.acted: set[int] = set()
        self.dealing = False

    def _seen(self) -> np.ndarray:
        """The count at this moment, kept so that it can be worked out again if
        the deck check finds later that a rank is being read wrongly."""
        return np.array(self.count.tally) / self.count.decks_unread

    def _recount(self) -> None:
        """Work out every count so far again with the tags as they are now."""
        self.recounted = self.round
        tags = self.count.tags
        tc = [float(s @ tags) for s in self.seen]
        for log in self.logs.values():
            for row in log.rows:
                row[TC] = tc[int(row[ROUND])]
            for m in log.missed:
                m[1] = tc[m[0]]
            for d in log.decisions:
                d.tc = float(d.seen @ tags)
        self.dealt = [(tc[r], depth, shoe, r, dealer) for _, depth, shoe, r, dealer in self.dealt]
        for h in self.history:
            h["tc_before"] = tc[h["round"]]
        for h, (tally, decks) in zip(self.history, self.after):
            h["running"] = float(tally @ tags)
            h["tc_after"] = h["running"] / decks

    # ------------------------------------------------------------------
    def feed(self, e: dict) -> str | None:
        """Process an event. Returns "round" when a round has just finished."""
        if self.strict:
            validate(e)
        return getattr(self, "_on_" + e["type"])(e)

    def _on_table_open(self, e):
        known = Rules.__dataclass_fields__
        rules = Rules(**{k: v for k, v in e["rules"].items() if k in known})
        self._open(rules if set(EDGE_RULES) <= set(e["rules"]) else rules.with_(assumed=True))
        self.recording = e.get("recording") or ""

    def _on_shuffle(self, e):
        self._new_shoe(0)
        self.whole = bool(e.get("only"))

    def _on_mid_shoe_start(self, e):
        self._new_shoe(int(e.get("cards_gone") or 0))

    def _new_shoe(self, gone):
        self.count.shuffle(gone)
        self.whole = False
        self.shoe += 1
        if self.dealing:            # bets already down for the next deal stay down
            self._clear_round()

    def _on_truth(self, e):
        pass            # the answers of a test game never reach the score

    def _log(self, player) -> PlayerLog:
        return self.logs.setdefault(player, PlayerLog(player))

    def _on_player_joined(self, e):
        self._log(e["player"]).present = True

    def _on_player_left(self, e):
        self._log(e["player"]).present = False

    def _warn(self, text: str, kind: str = "") -> None:
        """Note a fault in the feed, once per kind."""
        kind = kind or text.split(".")[0]
        if kind not in self.faults:
            self.faults.add(kind)
            self.warnings.append({"round": max(self.round, 0), "text": text})

    def _on_bet(self, e):
        if self.dealing and self.dealer_cards >= 2:
            self._warn("A round_end event was missing, so the round was closed when the next bets arrived.")
            self._on_round_end({})
        self._log(e["player"]).present = True
        self.pending.setdefault(e["player"], {})[e["spot"]] = float(e["amount"])
        self.owner[e["spot"]] = e["player"]
        if e.get("unsure"):
            self.guessed.add(e["player"])

    def _on_deal_start(self, e):
        if self.dealing:
            self._warn("A round_end event was missing, so the round was closed when the next deal began.")
            self._on_round_end({})
        self.dealing = True
        self.round += 1
        c = self.count
        self.before = (c.true_count, c.cards_read, self.round)
        self._leave_out(e)
        self.seen.append(self._seen())
        for spots in self.pending.values():
            for spot, amount in spots.items():
                self.hands[(spot, 0)] = _Hand(stake=amount)

    def _leave_out(self, e) -> None:
        for player in e.get("unread", ()):
            log = self._log(player)
            if (player, self.round) not in self.unread:
                self.unread.add((player, self.round))
                log.unread.append(self.round)
            log.present = True
            self._warn(f"{player} bet chips that could not be read. Rounds like that are left out for {player}.", f"unread {player}")

    def _on_card(self, e):
        if e["to"] != "burn" and self.pending and not self.dealing:
            self._warn("A deal_start event was missing, so the deal was taken to begin with the first card.")
            self._on_deal_start({})
        rank, probs = e.get("rank"), e.get("probs")
        self.count.see(rank, probs, e.get("confidence", 1.0))
        if rank is None and probs:
            rank = max(probs, key=probs.get)
        value = VALUES[rank_index(rank)] if rank is not None else 0
        if len(self.first_cards) < 20:
            self.first_cards += rank or "?"
        to = e["to"]
        if to == "dealer":
            self.dealer_cards += 1
            self.dealer.append(value)
        elif to != "burn":
            hand = self.hands.setdefault((to, e.get("hand", 0)), _Hand())
            hand.values.append(value)
            if len(hand.values) > 2:
                self.offer_open = False
        if self.offer_open and self.dealer_cards == 1 and self.dealer[0] == 11:
            self.insurance_seen = self._seen()

    def _on_insurance(self, e):
        self.insured.add((e["player"], e["spot"]))
        self.offer_open = False

    def _on_action(self, e):
        self.offer_open = False
        key = (e["spot"], e.get("hand", 0))
        hand = self.hands.get(key)
        if hand is None:
            return
        act = e["action"]
        up = self.dealer[0] if self.dealer else 0
        values = hand.values
        if up and len(values) >= 2 and 0 not in values:
            total, soft = hand_value(values)
            two = len(values) == 2
            pair = values[0] if two and values[0] == values[1] else 0
            hand.odd |= total > 21 or act in ("hit", "double") and not soft and total >= 18 or (
                act == "stand" and total <= 11)
            # Split aces get one card each, so there is no choice.
            split_ace = two and values[0] == 11 != values[1] and sum(s == key[0] for s, _ in self.hands) > 1
            if total < 21 and not split_ace and e.get("confidence", 1.0) >= SURE_PLAY:
                self._judge(e["player"], total, soft, pair, up, two, key[0], act, hand.stake)
        self.acted.add(key[0])
        hand.due += act in ("hit", "double")
        if act == "double":
            hand.stake *= 2
        elif act == "surrender":
            hand.surrendered = True
        elif act == "split" and len(values) >= 2:
            new = max(h for s, h in self.hands if s == e["spot"]) + 1
            self.hands[(e["spot"], new)] = _Hand([values.pop()], hand.stake)

    def _judge(self, player, total, soft, pair, up, two, spot, act, stake):
        r = self.rules
        n_hands = sum(s == spot for s, _ in self.hands)
        split_hand = n_hands > 1
        if split_hand and pair == 11 and not r.resplit_aces:
            return                  # one card each on split aces: no choice to judge
        best = basic(total, soft, pair, up, r, two and (not split_hand or r.double_after_split),
                     two and n_hands < r.max_hands, two and not split_hand and r.late_surrender)
        letter = {"hit": "H", "stand": "S", "double": "D", "split": "P", "surrender": "R"}[act]
        entry = None if soft or (pair and pair != 5 and best == "P") else INDEX_PLAYS.get((total, up))
        if entry and not (total == 11 and r.dealer_hits_soft_17):
            index, high, low = entry
            if letter in (high, low) and (high != "D" or two):
                usual = basic(total, False, 0, up, r, two, False, False) == high
                self.decided.append((player, spot, Decision(0, f"{total}v{'A' if up == 11 else up}", letter == high,
                                                            self.count.true_count, index, usual, self._seen())))
                return
        lost = 0.0 if letter == best else cost(letter, best, total, soft, pair, up, r) * stake
        self.chosen.append((player, spot, letter == best, lost))

    # ------------------------------------------------------------------
    def _on_round_end(self, e):
        if not self.dealing:
            self._clear_round()
            return None
        net = dict(e.get("net") or self._settle())
        self._leave_out(e)
        for player in e.get("unread", ()):
            self.pending.pop(player, None)
            net.pop(player, None)
        tc, depth, rnd = self.before
        dealer = self._dealer_check()
        cut = min(self.rules.decks * self.rules.penetration * 52 + 30, self.rules.decks * 52)
        self.shoe_depth[self.shoe] = self.count.cards_dealt
        if self.whole:              # then only more cards than there are can be wrong
            cut = self.rules.decks * 52
        if self.count.cards_dealt > cut:
            for player in self.pending:
                self._log(player).lost_count = True
            if self.warned_shoe != self.shoe:
                self.warned_shoe = self.shoe
                self.warnings.append({"round": rnd, "until_shuffle": True, "text": f"{self.count.cards_dealt} cards since the last shuffle, "
                                      + ("more than there are in the shoe. The number of decks is wrong, or a shuffle was missed. " if self.whole else
                                         f"but {self.rules.decks} decks dealt to {self.rules.penetration:.0%} give about {self.rules.decks * self.rules.penetration * 52:.0f}. "
                                         "A shuffle was missed, or the shuffle point or number of decks is set wrong. ")
                                      + "Nothing is scored until the next shuffle."})
            return self._finish_round(tc, rnd, net, scored=False)
        insurance_offered = bool(self.dealer) and self.dealer[0] == 11 and self.insurance_seen is not None
        for player, log in self.logs.items():
            if (player, rnd) in self.unread:
                log.missed.append([rnd, tc])
        for player, spots in self.pending.items():
            log = self._log(player)
            log.recording = self.recording or self.first_cards
            if log.last_shoe != self.shoe:
                # Entering this shoe: the rounds dealt before the first bet are
                # rounds the player chose, or happened, not to play. So are the
                # shoes dealt since the last one the player bet in.
                since = log.last_shoe if log.last_shoe >= 0 else self.shoe - 1
                for p_tc, p_depth, p_shoe, p_rnd, p_dealer in self.dealt:
                    if p_shoe > since and (player, p_rnd) not in self.unread:
                        log.rows.append([0, 0, p_tc, p_depth, p_shoe, 0, p_rnd, 0, p_dealer])
                log.last_shoe = self.shoe
            n = len(log.rows)
            if player in self.guessed:
                log.unsure.append(rnd)
            stake = sum(spots.values())
            log.rows.append([1, stake, tc, depth, self.shoe, net.get(player, 0.0) / stake, rnd, len(spots),
                             HAND_SLIP if dealer == FITS and self._hands_odd(spots) else dealer])
            if insurance_offered:
                for spot in spots:
                    log.decisions.append(Decision(n, "insurance", (player, spot) in self.insured,
                                                  float(self.insurance_seen @ self.count.tags), INSURANCE_INDEX,
                                                  seen=self.insurance_seen))
            # A play that the cards contradict was misread, so it says nothing about how well this player plays.
            sound = {s for s in spots if not self._hands_odd({s})}
            for p, spot, d in self.decided:
                if p == player and spot in sound:
                    d.row = n
                    log.decisions.append(d)
            for p, spot, ok, lost in self.chosen:
                if p == player and spot in sound:
                    log.choices.append((n, ok))
                    if not ok:
                        log.slips.append((n, lost / stake))
        for log in self.logs.values():
            if log.last_shoe == self.shoe and log.player not in self.pending and (log.player, rnd) not in self.unread:
                log.rows.append([0, 0, tc, depth, self.shoe, 0, rnd, 0, dealer])
        self.dealt.append((tc, depth, self.shoe, rnd, dealer))
        if self.count.recheck():
            self._recount()
        self._report_reading(dealer)
        return self._finish_round(self.dealt[-1][0], rnd, net)

    def _finish_round(self, tc, rnd, net, scored: bool = True) -> str:
        self.after.append((np.array(self.count.tally), self.count.decks_unread))
        self.history.append({"round": rnd, "shoe": self.shoe, "tc_before": tc, "tc_after": self.count.true_count,
                             "running": self.count.running, "decks_remaining": self.count.decks_remaining,
                             "bets": {p: sum(s.values()) for p, s in self.pending.items()}, "net": net, "scored": scored})
        self._clear_round()
        return "round"

    def left_out(self) -> str:
        """What to tell the user about rounds that count for nobody's score, and about a shuffle point that doesn't fit. Empty if all is well."""
        lost = sum(not h["scored"] for h in self.history)
        rules, deepest = self.rules, max(self.shoe_depth.values(), default=0) / (52 * self.rules.decks)
        depth = min(math.ceil(100 * deepest) / 100, .95)
        if not lost:
            if deepest * 52 * rules.decks <= rules.decks * rules.penetration * 52 + 30:
                return ""
            return (f"The deepest shoe was dealt to {deepest:.0%}, but the shuffle point is set to {rules.penetration:.0%}. "
                    "Every round was scored all the same, as the times of play show that no shuffle was missed.")
        text = f"{lost} of {len(self.history)} rounds {'is' if lost == 1 else 'are'} left out of every score: more cards were out than one shoe gives"
        if deepest > 1:
            return text + f", even if all {rules.decks} decks were dealt. Check the number of decks, and whether a shuffle was missed."
        return text + (f" when it is dealt to {rules.penetration:.0%}. If the cards were not shuffled in between, the shuffle point is set wrong: "
                       f"{deepest:.0%} of the {rules.decks} decks came out, so use {depth:.2f} (--dealt {depth:.2f}).")

    def _report_reading(self, dealer: int) -> None:
        """Tell staff when the cards are being read badly, and which rank to look at."""
        self.dealer_slips += dealer == DEALER_SLIP
        self.dealer_checked += dealer != UNKNOWN
        if poor_feed(self.dealer_slips, self.dealer_checked):
            self._warn(f"Cards are being read badly. The dealer seemed to break the house rules in {self.dealer_slips} of "
                       f"{self.dealer_checked} rounds, which dealers do not do. Until this is fixed, a low score does "
                       "not clear anyone.", "dealer")
        # Staff are told only at 5 standard deviations. The gentler correction starts at 4.
        for rank, extra in zip(RANKS, self.count.check.surplus(np.array(self.count.tally), sure=5.0)):
            if extra:
                name = {"A": "aces", "T": "tens", "J": "jacks", "Q": "queens", "K": "kings"}.get(rank, rank + "s")
                self._warn(f"Too {'many' if extra > 0 else 'few'} {name} were read for a shuffled shoe, by about "
                           f"{abs(extra):.0f}. The count allows for it, but check how the camera reads {name}.",
                           f"rank {rank}")

    def _hands_odd(self, spots) -> bool:
        """Do this player's cards contradict what the player did with them?

        A hit that brings no card, a hand of one card, a stand on 9: far more
        often a reading fault than a choice. A feed with no actions says nothing.
        """
        return any(h.odd or len(h.values) != h.due for (s, _), h in self.hands.items()
                   if s in spots and s in self.acted)

    def _dealer_check(self) -> int:
        """Did the dealer seem to break the house rules?

        A dealer has no choices, so a dealer who stops on 15 or draws on 18 is
        a card that was misread, missed or invented. That measures the camera
        without anyone checking it by hand.
        """
        if len(self.dealer) < 2:
            return UNKNOWN
        for n in range(2, len(self.dealer) + 1):
            if 0 in self.dealer[:n]:
                return UNKNOWN
            total, soft = hand_value(self.dealer[:n])
            done = total > 17 or total == 17 and not (soft and self.rules.dealer_hits_soft_17)
            if done:
                return DEALER_SLIP if n < len(self.dealer) else FITS
        # Stopping short is right when no hand is left to beat.
        hands = [h for h in self.hands.values() if h.stake]
        if any(len(h.values) < 2 or 0 in h.values for h in hands):
            return UNKNOWN
        split = {s for s, h in self.hands if h > 0}
        alive = any(not h.surrendered and hand_value(h.values)[0] <= 21
                    and not (len(h.values) == 2 and hand_value(h.values)[0] == 21 and s not in split)
                    for (s, _), h in self.hands.items() if h.stake)
        return DEALER_SLIP if alive else FITS

    def _settle(self) -> dict[str, float]:
        """Win or loss from the cards that were read. Unread hands count as 0."""
        net = {p: 0.0 for p in self.pending}
        d_total, _ = hand_value(self.dealer) if self.dealer and 0 not in self.dealer else (0, False)
        d_bj = d_total == 21 and len(self.dealer) == 2
        split = {s for s, h in self.hands if h > 0}
        for (spot, _), h in self.hands.items():
            p = self.owner.get(spot)
            if p not in net or len(h.values) < 2 or 0 in h.values or not h.stake:
                continue
            total, _ = hand_value(h.values)
            natural = total == 21 and len(h.values) == 2 and spot not in split
            if h.surrendered:
                net[p] -= h.stake / 2
            elif total > 21:
                net[p] -= h.stake
            elif len(self.dealer) < 2 or not d_total:
                continue
            elif natural and not d_bj:
                net[p] += h.stake * self.rules.blackjack_pays
            elif d_total < 17:      # the dealer always reaches 17, so a card was missed
                continue
            elif d_bj and not natural:
                net[p] -= h.stake
            elif d_total > 21 or total > d_total:
                net[p] += h.stake
            elif total < d_total:
                net[p] -= h.stake
        for p, spot in self.insured:
            if p in net and spot in self.pending[p]:
                net[p] += self.pending[p][spot] * (1 if d_bj else -0.5)
        return net


def run(events, rules: Rules | None = None, strict: bool = False) -> Tracker:
    t = Tracker(rules, strict)
    for e in events:
        t.feed(e)
    return t
