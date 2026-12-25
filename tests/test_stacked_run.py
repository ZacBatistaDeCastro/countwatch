"""The camera run with stacked bets: piles on a drawn table, with the cards handed in."""

import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from test_bets import COLOURS, H, W, camera, flat, px, table  # noqa: E402

from countwatch.camera import bets, layout as L, pipeline  # noqa: E402
from countwatch.camera.footage import Watched  # noqa: E402
from countwatch.camera.markers import FixedView  # noqa: E402
from countwatch.camera.pipeline import CameraRun  # noqa: E402
from countwatch.camera.reader import Card  # noqa: E402
from countwatch.camera.table import Look, Table  # noqa: E402
from countwatch.count import RANKS  # noqa: E402

P, FPS = camera(), 8
LAYOUT = L.Layout("t", 600, 400, 10, {}, L.Zone(150, 0, 300, 90), {1: L.Zone(150, 20, 300, 130)}, {1: L.Zone(250, 150, 100, 100)})
CORNERS = px(P, [(0, 0, 0), (600, 0, 0), (600, 400, 0), (0, 400, 0)])


def chips():
    t = Table()
    for v in COLOURS:
        t.add(v, "top", [Look(flat(v), np.full(6, 1 / 6))])
    return t


def card(rank, x, y):
    p = np.full(13, .001)
    p[RANKS.index(rank)] = 1
    return Card(x, y, 0.0, p / p.sum(), .9, 2, ((x - 25, y - 35), (x + 25, y + 35)))


class Dealt(Watched):
    """Hands over the cards that lie there instead of reading them."""

    def _look(self, zone, frame, h, want_chips):
        zone.unchanged(zone.picture(frame, h))
        mine = self.lying.get(next(a for a, z in self.zones.items() if z is zone), ())
        self.now[id(zone)] = list(mine)
        return list(mine)

    def _owner(self, c, seen_in):
        return seen_in


def play(*scenes, layout=LAYOUT, stacked=3.45, kind=Dealt, pace=iter, **more):
    """scenes: (seconds, piles, {who: cards}). Returns the events and the run."""
    run = kind(None, layout, finder=FixedView(layout, CORNERS), table=chips(), stacked=stacked, **more)

    def frames():
        t = 0.0
        for n, (seconds, piles, lying) in enumerate(scenes):
            im = table(P, piles, n)
            for c in (c for cards in lying.values() for c in cards):
                corners = [(c.x + a, c.y + b, 0) for a, b in ((-31, -44), (31, -44), (31, 44), (-31, 44))]
                cv2.fillPoly(im, [np.int32(px(P, corners))], (225, 228, 230), cv2.LINE_AA)
            for _ in range(round(seconds * FPS)):
                run.lying = lying
                t += 1 / FPS
                yield t, im
    run.frames = pace(frames())
    return [e for s in run.steps() for e in s.events], run


def told(events, *kinds):
    return [(e["type"], e.get("amount", e.get("action"))) for e in events if e["type"] in kinds]


BET = [(300, 195, [25, 25])]
SEVEN, FOUR, K = card("7", 200, 90), card("4", 214, 78), card("K", 300, 45)


def test_a_pile_is_the_bet_and_is_shown():
    events, run = play((2, [], {}), (2, BET, {}), (4, BET, {1: [SEVEN]}), (4, BET, {1: [SEVEN, FOUR], "dealer": [K]}))
    assert told(events, "bet", "player_joined") == [("player_joined", None), ("bet", 50)]
    assert events.index(next(e for e in events if e["type"] == "bet")) < events.index(next(e for e in events if e["type"] == "card"))
    assert sum(e["type"] == "card" for e in events) == 3
    boxes = [b for b in run.boxes(1.0) if b[0] == 3]
    x, y = px(P, (300, 195, 3))[0]
    assert [b[1] for b in boxes] == ["50"] and boxes[0][3] < x < boxes[0][3] + boxes[0][5] and boxes[0][4] < y < boxes[0][4] + boxes[0][6]


def test_chips_put_down_just_after_the_first_card_count():
    events, _ = play((2, [], {}), (1, [], {1: [SEVEN]}), (6, BET, {1: [SEVEN]}))
    assert told(events, "bet", "card") == [("bet", 50), ("card", None)]


def test_a_round_cleared_before_the_bet_was_settled_is_still_told():
    events, _ = play((2, BET, {}), (1.4, BET, {1: [SEVEN]}), (4, [], {}))
    assert [e["type"] for e in events if e["type"] in ("bet", "deal_start", "card", "round_end")] == ["bet", "deal_start", "card", "round_end"]


def test_split_hands_draw_equal_cards():
    nines = [card("9", 190, 90), card("9", 290, 90)]
    events, _ = play((2, BET, {}), (4, BET, {1: nines}), (3, BET, {1: [*nines, card("K", 206, 78)]}), (3, BET, {1: [*nines, card("K", 206, 78), card("K", 306, 78)]}))
    assert sum(e["type"] == "card" for e in events) == 4
    assert ("action", "split") in told(events, "action")


def test_chips_on_the_line_are_insurance_only_against_an_ace():
    hand = [SEVEN, FOUR]
    y = 65                                  # the line lies about 2.5 half-heights of the circle above its middle
    for up, want in (("A", 1), ("K", 0)):
        lying = {1: hand, "dealer": [card(up, 400, 45)]}
        events, _ = play((2, BET, {}), (4, BET, lying), (3, BET + [(300, y, [25])], lying), (2, BET, lying))
        assert sum(e["type"] == "insurance" for e in events) == want


@pytest.mark.parametrize("wrong", [dict(finder=None), dict(table=None), dict(layout=L.Layout("t", 600, 400, 10, {}, LAYOUT.dealer, LAYOUT.spots, {}))])
def test_what_stacked_bets_need_is_said(wrong):
    k = {"layout": LAYOUT, "finder": FixedView(LAYOUT, CORNERS), "table": chips(), **wrong}
    with pytest.raises(ValueError, match="stacked bets need"):
        CameraRun(None, k.pop("layout"), stacked=3.45, **k)


NEXT = L.Layout("t", 600, 400, 10, {}, L.Zone(150, 0, 300, 90), {2: L.Zone(20, 100, 270, 200), 1: L.Zone(300, 100, 270, 200)}, {})


def hands(*scenes):
    events, _ = play(*((s, [], lying) for s, lying in scenes), layout=NEXT, stacked=None)
    return [(e["to"], RANKS[int(np.argmax([e["probs"].get(r, 0) for r in RANKS]))]) for e in events if e["type"] == "card"]


def test_a_split_hand_that_runs_into_the_next_zone_keeps_its_cards():
    mine, theirs = [card("7", 330, 220), card("7", 380, 180)], [card("8", 80, 220), card("2", 100, 170)]
    slid = [card("7", 280, 230), card("7", 440, 200)]
    before, after = {1: mine, 2: theirs}, {1: slid[1:], 2: [*theirs, slid[0]]}
    drawn = {1: slid[1:], 2: [*theirs, slid[0], card("9", 285, 185)]}
    assert sorted(hands((3, {}), (3, before), (3, after), (3, drawn)), key=str) == [(1, "7"), (1, "7"), (1, "9"), (2, "2"), (2, "8")]


def test_a_long_hand_that_climbs_into_the_dealers_zone_keeps_its_cards():
    mine = [card("3", 380, 240), card("2", 400, 190), card("K", 420, 140)]
    lying = {"dealer": [card("9", 200, 45)], 1: mine}
    assert hands((3, {}), (3, lying), (3, {"dealer": [*lying["dealer"], card("J", 436, 88)], 1: mine})).count((1, "J")) == 1


def test_the_dealers_own_card_near_a_long_hand_stays_the_dealers():
    mine = [card("3", 380, 240), card("2", 390, 190), card("K", 400, 140)]
    up = card("9", 280, 45)
    assert ("dealer", "J") in hands((3, {}), (3, {"dealer": [up], 1: mine}), (3, {"dealer": [up, card("J", 345, 45)], 1: mine}))


def test_a_first_card_near_the_next_hand_is_the_players_own():
    mine = [card("3", 340, 200), card("2", 350, 160)]
    assert (2, "5") in hands((3, {}), (3, {1: mine}), (3, {1: mine, 2: [card("5", 270, 200)]}))


# a live camera, which does not wait for a pile to be read ----------------------
class DealtLive(Dealt):
    def _look(self, zone, frame, h, want_chips):
        who = next(a for a, z in self.zones.items() if z is zone)
        self.eyes[who].unchanged(zone.picture(frame, h))
        return list(self.lying.get(who, ()))


def live(monkeypatch, wait, *scenes):
    """Plays the scenes at their own speed while every reading of a pile takes `wait` seconds longer. Also gives the longest gap between pictures."""
    read = bets.PileReader.read
    monkeypatch.setattr(bets.PileReader, "read", lambda *a: (time.sleep(wait), read(*a))[1])
    seen = []

    def at_speed(frames, began):
        for t, im in frames:
            time.sleep(max(0.0, began + t - time.monotonic()))
            seen.append(time.monotonic())
            yield t, im
    events, run = play(*scenes, kind=DealtLive, pace=lambda frames: at_speed(frames, time.monotonic()), live=True)
    return events, run, max(b - a for a, b in zip(seen, seen[1:]))


ROUND = ((2, BET, {}), (3, BET, {1: [SEVEN]}), (1.5, BET, {1: [SEVEN, FOUR], "dealer": [K]}), (1.5, [], {}))


def test_a_live_picture_never_waits_for_a_pile(monkeypatch):
    waited, _ = play(*ROUND)
    events, _, gap = live(monkeypatch, 1.0, *ROUND)
    assert gap < .5
    assert events == waited and told(events, "bet") == [("bet", 50)]


def test_a_pile_that_takes_too_long_is_an_unread_bet(monkeypatch):
    monkeypatch.setattr(pipeline, "BEHIND", .3)
    events, _, gap = live(monkeypatch, 4.0, *ROUND)
    assert gap < .5 and not told(events, "bet")
    assert [e.get("unread") for e in events if e["type"] == "deal_start"] == [["P1"]]
    assert sum(e["type"] == "card" for e in events) == 3 and events[-1]["type"] == "round_end"
