"""Blackjack table simulator. Emits the same events a camera would."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .count import RANKS, VALUES
from .players import Player, TableView
from .rules import Rules
from .strategy import hand_value

ACTION_NAMES = {"H": "hit", "S": "stand", "D": "double", "P": "split", "R": "surrender"}


@dataclass
class Seat:
    player_id: str
    player: Player
    join_round: int = 0
    leave_round: int = 10**9
    at_table: bool = False
    spots: list[int] = field(default_factory=list)
    rounds_played: int = 0
    wagered: float = 0.0
    net: float = 0.0


class Table:
    """Runs one table. `events` holds the full stream after `run`."""

    def __init__(self, rules: Rules, seats: list[Seat], rng: random.Random, table_id: str = "T1"):
        if not 1 <= len(seats) <= 7:
            raise ValueError("a table needs 1 to 7 players")
        self.rules, self.seats, self.rng = rules, seats, rng
        self.view = TableView(rules, rng)
        self.events: list[dict] = [{"type": "table_open", "table": table_id, "rules": rules.to_dict()}]
        self.full_shoe = [r for r in range(13) for _ in range(4 * rules.decks)]
        self.cut = int(52 * rules.decks * rules.penetration)
        self.round = 0
        self.view.shoe = -1
        for i, s in enumerate(seats):
            s.spots = [i + 1]
        self.free = list(range(len(seats) + 1, 8))
        self.new_shoe()

    # -- cards ------------------------------------------------------------
    def new_shoe(self):
        self.shoe = self.full_shoe[:]
        self.rng.shuffle(self.shoe)
        v = self.view
        v.seen = [0] * 13
        v.last_round_seen = [0] * 13
        v.cards_out = 0
        v.shoe += 1
        v.shoe_round = 0
        self.events.append({"type": "shuffle"})
        for _ in range(self.rules.burn_cards):   # burned face down, never seen
            self.shoe.pop()
        for s in self.seats:
            s.player.shuffled(v)

    def show(self, rank: int, to, hand: int = 0):
        v = self.view
        v.seen[rank] += 1
        v.last_round_seen[rank] += 1
        v.cards_out += 1
        self.events.append({"type": "card", "rank": RANKS[rank], "to": to, "hand": hand})

    def deal(self, to, hand: int = 0) -> int:
        # An exhausted deck is topped up at random; only reachable in single deck.
        rank = self.shoe.pop() if self.shoe else self.rng.randrange(13)
        self.show(rank, to, hand)
        return VALUES[rank]

    # -- rounds -----------------------------------------------------------
    def run(self, rounds: int) -> list[dict]:
        idle = 0
        while self.round < rounds and idle < 50:
            # Small games also shuffle early if the round might not fit.
            if self.view.cards_out >= self.cut or len(self.shoe) < 5 * (len(self.seats) + 1):
                self.new_shoe()
            if self.play_round():
                idle = 0
            else:                      # nobody bet: the dealer shuffles up
                idle += 1
                self.new_shoe()
        return self.events

    def play_round(self) -> bool:
        ev, v, rules = self.events, self.view, self.rules
        betting: list[tuple[Seat, int, int]] = []
        v.alone = sum(s.join_round <= self.round < s.leave_round for s in self.seats) == 1
        for s in self.seats:
            if not s.join_round <= self.round < s.leave_round:
                if s.at_table:
                    ev.append({"type": "player_left", "player": s.player_id})
                    s.at_table = False
                continue
            state = s.player.present(v)
            if state == "away":
                if s.at_table:
                    ev.append({"type": "player_left", "player": s.player_id})
                    s.at_table = False
                continue
            if not s.at_table:
                ev.append({"type": "player_joined", "player": s.player_id, "spot": s.spots[0]})
                s.at_table = True
            if state == "sit":
                continue
            amounts = s.player.bets(v)
            spots = s.spots[:1]
            if len(amounts) > 1 and self.free:
                if len(s.spots) == 1:
                    s.spots.append(self.free.pop(0))
                spots = s.spots[:2]
            for spot, amount in zip(spots, amounts):
                ev.append({"type": "bet", "player": s.player_id, "spot": spot, "amount": amount})
                betting.append((s, spot, amount))
        if not betting:
            return False

        ev.append({"type": "deal_start", "round": self.round})
        v.last_round_seen = [0] * 13
        hands = [[self.deal(spot)] for _, spot, _ in betting]
        up = self.deal("dealer")
        for h, (_, spot, _) in zip(hands, betting):
            h.append(self.deal(spot))
        hole_rank = self.shoe.pop() if self.shoe else self.rng.randrange(13)
        dealer = [up, VALUES[hole_rank]]
        dealer_bj = sum(dealer) == 21
        net = {s.player_id: 0.0 for s, _, _ in betting}

        insured = {}
        if up == 11:
            for i, (s, spot, amount) in enumerate(betting):
                if s.player.insure(v, hand_value(hands[i])[0]):
                    ev.append({"type": "insurance", "player": s.player_id, "spot": spot})
                    net[s.player_id] += amount if dealer_bj else -amount / 2

        live: list[tuple[Seat, int, float]] = []       # (seat, total, stake) against dealer
        for i, (s, spot, amount) in enumerate(betting):
            if sum(hands[i]) == 21:
                if not dealer_bj:
                    net[s.player_id] += amount * rules.blackjack_pays
            elif dealer_bj:
                net[s.player_id] -= amount
            else:
                self.play_spot(s, spot, amount, hands[i], up, net, live)

        self.show(hole_rank, "dealer")
        if live:
            total, soft = hand_value(dealer)
            while total < 17 or (total == 17 and soft and rules.dealer_hits_soft_17):
                dealer.append(self.deal("dealer"))
                total, soft = hand_value(dealer)
            for s, mine, stake in live:
                if total > 21 or mine > total:
                    net[s.player_id] += stake
                elif mine < total:
                    net[s.player_id] -= stake
        ev.append({"type": "round_end"})
        for s, _, amount in betting:
            s.wagered += amount
        for s in self.seats:
            if s.player_id in net:
                s.rounds_played += 1
                s.net += net[s.player_id]
                s.player.result(net[s.player_id], v)
        self.round += 1
        v.shoe_round += 1
        return True

    def play_spot(self, s: Seat, spot: int, amount: float, first: list[int], up: int,
                  net: dict, live: list):
        ev, v, rules = self.events, self.view, self.rules
        hands = [first]
        i = 0
        while i < len(hands):
            h = hands[i]
            stake = amount
            from_split = len(hands) > 1
            if len(h) == 1:
                h.append(self.deal(spot, i))
                if h[0] == 11 and not (h[1] == 11 and rules.resplit_aces and len(hands) < rules.max_hands):
                    live.append((s, hand_value(h)[0], stake))   # one card only on split aces
                    i += 1
                    continue
            while True:
                total, soft = hand_value(h)
                if total >= 21:
                    break
                two = len(h) == 2
                pair = h[0] if two and h[0] == h[1] else 0
                can_split = bool(pair) and len(hands) < rules.max_hands and not (
                    pair == 11 and from_split and not rules.resplit_aces)
                act = s.player.play(v, total, soft, pair, up,
                                    two and (not from_split or rules.double_after_split), can_split,
                                    two and not from_split and rules.late_surrender)
                if h[0] == 11 and from_split and act != "P":
                    act = "S"
                ev.append({"type": "action", "player": s.player_id, "spot": spot, "hand": i,
                           "action": ACTION_NAMES[act]})
                if act == "S":
                    break
                if act == "R":
                    net[s.player_id] -= amount / 2
                    stake = None
                    break
                if act == "P":
                    hands.append([h.pop()])
                    from_split = True
                    h.append(self.deal(spot, i))
                    if h[0] == 11 and h[1] != 11:
                        break
                    continue
                h.append(self.deal(spot, i))
                if act == "D":
                    stake *= 2
                    break
            if stake is not None:
                total, _ = hand_value(h)
                if total > 21:
                    net[s.player_id] -= stake
                else:
                    live.append((s, total, stake))
            i += 1
