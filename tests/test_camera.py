"""The camera layer without its model: geometry, tracking, round logic and output."""

from pathlib import Path
import numpy as np
import pytest

from countwatch.camera import layout as L
from countwatch.camera.pipeline import CameraRun, RoundLogic
from countwatch.camera.reader import Card
from countwatch.camera.tracking import MARGIN, Track, ZoneTracker, covers
from countwatch.count import RANKS
from countwatch.events import validate


def probs(rank):
    p = np.full(13, .001)
    p[RANKS.index(rank)] = 1
    return p / p.sum()


def card(rank, x, y, up=0.0):
    return Card(x, y, up, probs(rank), .9, 2, ((x - 25, y - 35), (x + 25, y + 35)))


def track(rank, x=0.0, y=0.0):
    return Track(x, y, 0.0, (), 0, 0, np.log(probs(rank)) * 5, 5)


class Bench:
    """A zone whose picture is drawn as plain card shapes on green."""

    def __init__(self):
        self.zone = ZoneTracker(L.Zone(0, 0, 320, 265))
        self.t = 0.0
        self.got = []
        self.show([], 12)

    def show(self, cards, frames=1, hand=None, drawn=True):
        for _ in range(frames):
            w, h = self.zone.size
            im = np.full((h, w, 3), (50, 90, 30), np.uint8)
            for c in cards if drawn else ():
                x, y = int((c.x + MARGIN) * 1.6), int((c.y + MARGIN) * 1.6)
                im[max(y - 70, 0):y + 70, max(x - 50, 0):x + 50] = 240
            if hand:
                x, y = int((hand[0] + MARGIN) * 1.6), int((hand[1] + MARGIN) * 1.6)
                im[max(y - 90, 0):y + 90, max(x - 90, 0):x + 90] = (90, 130, 200)
                seen = [c for c in cards if not drawn or abs(c.x - hand[0]) > 80]
            else:
                seen = cards
            self.zone.unchanged(im)
            self.t += 1 / 12
            self.got += [k.rank for k in self.zone.update(list(seen), self.t)]


def test_card_reported_once_and_survives_a_hand():
    b = Bench()
    k = card("K", 80, 120)
    b.show([k], 12)
    b.show([k], 30, hand=(80, 120))
    b.show([k], 12)
    assert b.got == ["K"]
    b.show([], 5)
    assert not b.zone.tracks


def test_shuffle_forgets_the_table():
    b = Bench()
    b.show([card("K", 80, 120)], 12)
    b.zone.forget()
    assert not b.zone.tracks and b.zone.empty is None


def test_equal_ranks_side_by_side_are_two_cards():
    b = Bench()
    b.show([card("8", 80, 120)], 12)
    b.show([card("8", 80, 120), card("8", 100, 138)], 12)
    assert b.got == ["8", "8"]


def test_card_slid_aside_is_not_counted_again():
    b = Bench()
    a = card("8", 80, 120)
    b.show([a, card("8", 100, 138)], 12)
    b.show([a, card("8", 230, 120)], 12)
    assert b.got == ["8", "8"]


def test_passing_card_is_ignored():
    b = Bench()
    for x in range(40, 280, 30):
        b.show([card("5", x, 120)])
    b.show([], 10)
    assert b.got == []


def test_covers_follows_rotation():
    assert covers(card("5", 0, 0), (0, 40)) and not covers(card("5", 0, 0), (40, 0))
    assert covers(card("5", 0, 0, 90), (40, 0)) and not covers(card("5", 0, 0, 90), (0, 40))


def play(logic, moves):
    out = []
    for m in moves:
        out += m(logic)
    for e in out:
        validate(e)
    return [(e["type"], e.get("action"), e.get("hand")) if e["type"] in ("action", "card") else e["type"] for e in out]


def test_round_logic_double_stand_and_split():
    logic = RoundLogic([1, 2])
    events = play(logic, [
        lambda g: g.open({1: (5.0, 1.0), 2: (10.0, 1.0)}),
        lambda g: g.card(track("8", 0), 1, 5), lambda g: g.card(track("6", 0), 2, 10), lambda g: g.card(track("9"), "dealer", None),
        lambda g: g.card(track("8", 20), 1, 5), lambda g: g.card(track("5", 20), 2, 10)])
    assert events[:3] == ["player_joined", "bet", "player_joined"]
    logic.hands[1][0].tracks[1].x = 150             # the second 8 is moved aside
    events = play(logic, [lambda g: g.card(track("K", 20), 1, 10), lambda g: g.card(track("9", 170), 1, 10),
                          lambda g: g.card(track("T", 40), 2, 20), lambda g: g.card(track("7", 90), "dealer", None), lambda g: g.end()])
    assert events == [("action", "split", 0), ("card", None, 0), ("card", None, 1), ("action", "stand", 0), ("action", "stand", 1),
                      ("action", "double", 0), ("card", None, 0), ("card", None, 0), "round_end"]


def dealt(first, second, up="9", apart=20, bet=10.0):
    """One player with two cards, `apart` mm from each other, against a dealer's card."""
    g = RoundLogic([1])
    g.open({1: (bet, 1.0)})
    for rank, x, to in ((first, 0, 1), (up, 0, "dealer"), (second, apart, 1)):
        g.card(track(rank, x), to, bet)
    return g


def acts(events):
    return [(e["action"], e.get("confidence", 1.0)) for e in events if e["type"] == "action"]


def test_a_pair_far_apart_that_gets_no_card_was_not_split():
    g = dealt("K", "Q", apart=90)
    assert acts(g.card(track("7", 90), "dealer", None)) == [("stand", 1.0)]


def test_the_split_hand_that_is_dealt_to_first_keeps_the_number():
    g = dealt("8", "8", apart=150)
    first = g.card(track("3", 170), 1, 20)
    assert acts(first) == [("split", 1.0)] and first[-1]["hand"] == 0
    assert g.card(track("5", 20), 1, 20)[-1]["hand"] == 1


def test_a_crosswise_card_on_a_pair_is_a_double_and_not_a_split():
    g, k = dealt("5", "5", apart=80), track("8", 90)
    k.up = 90
    assert acts(g.card(k, 1, None)) == [("double", 1.0)]


def test_doubtful_doubles_say_so():
    assert acts(dealt("6", "5").card(track("9", 40), 1, None)) == [("hit", .5)]         # no chips read, and never a crosswise card
    assert acts(dealt("6", "5").card(track("9", 40), 1, 10)) == [("hit", 1.0)]
    assert acts(dealt("6", "5").card(track("9", 40), 1, 20)) == [("double", 1.0)]
    g = dealt("6", "5")
    g.crosswise = True                                                                  # doubles lie crosswise at this table
    assert acts(g.card(track("9", 40), 1, 20)) == [("double", .5)]
    g = dealt("6", "5")
    g.staked[1] = 50.0                                                                  # the bet was misread, no chips were added
    assert acts(g.card(track("9", 40), 1, 50)) == [("hit", 1.0)]


def test_a_hand_cleared_before_the_dealer_plays_did_not_stand():
    g = dealt("T", "5")
    g.gone.add(1)
    assert acts(g.card(track("7", 90), "dealer", None)) == [("hit", .5)]                # or surrendered
    g = dealt("9", "2")
    g.card(track("4", 40), 1, 10)
    g.gone.add(1)
    assert acts(g.card(track("7", 90), "dealer", None)) == [("hit", 1.0)]


def test_surrender_is_told_from_a_bust_by_the_half_bet_that_is_left():
    def cleared(left, surrender=True):
        g = RoundLogic([1, 2], surrender)
        g.open({1: (10, 1.0), 2: (10, 1.0)})
        for rank, x, to in (("T", 0, 1), ("6", 200, 2), ("9", 90, "dealer"), ("6", 20, 1), ("5", 220, 2)):
            g.card(track(rank, x), to, 10)
        g.gone.add(1)
        assert acts(g.card(track("4", 240), 2, 10)) == [("hit", 1.0)]                   # the next seat may play on before the chips are paid out
        g.half_back({1: left})
        return acts(g.card(track("7", 120), "dealer", None))[:1]
    assert cleared(5) == [("surrender", 1.0)]
    assert cleared(0) == cleared(None) == cleared(10) == [("hit", .5)]
    assert cleared(5, surrender=False) == [("hit", 1.0)]                                # this table doesn't offer it


def test_a_guess_is_passed_on_as_one_and_judges_nothing_in_the_hand():
    g = RoundLogic([1, 2])
    out = g.open({1: (10, .9)}, guesses={2: (25, .312345)})
    bets = [e for e in out if e["type"] == "bet"]
    assert bets == [{"type": "bet", "player": "P1", "spot": 1, "amount": 10, "confidence": .9},
                    {"type": "bet", "player": "P2", "spot": 2, "amount": 25, "confidence": .312, "unsure": True}]
    assert all(validate(e) for e in out) and "unread" not in out[-1] and g.bets == {1: 10}
    for rank, x in (("6", 0), ("5", 20)):
        g.card(track(rank, x), 2, None)
    assert acts(g.card(track("4", 40), 2, None)) == [("hit", .5)]                       # as with an unread bet, it may be a double
    assert "unread" in RoundLogic([1]).open({}, unread=[1])[-1]


def test_only_piles_that_were_seen_are_guessed():
    from types import SimpleNamespace

    from countwatch.camera.bets import Bet
    found = {1: Bet(50, .9, 50, 50, [], "stack", (0, 0, 0, 0), 0, 50), 2: Bet(None, .3, 25, 75, [], "stack", (0, 0, 0, 0), 0, 75),
             3: Bet(None, 0, 0, 0, [], "late", (0, 0, 0, 0), 0)}
    run = SimpleNamespace(asked=SimpleNamespace(bets=lambda *_: found), at=0, until=None)
    assert CameraRun._bets(run, 0) == ({1: (50, .9)}, [3], {2: (75, .3)})


def test_plays_are_told_for_a_seat_whose_bet_cannot_be_read():
    def seat(*cards):
        g = RoundLogic([1])
        g.open({}, unread=[1])
        for rank, x in cards:
            g.card(track(rank, x), 1, None)
        return g
    assert acts(seat(("8", 0), ("8", 150)).card(track("3", 170), 1, None)) == [("split", 1.0)]
    g = seat(("6", 0), ("5", 20))
    assert acts(g.card(track("4", 40), 1, None)) == [("hit", .5)]                       # or a double, as the chips aren't known
    g.card(track("7", 90), "dealer", None)
    assert acts(g.card(track("7", 120), "dealer", None)) == [("stand", 1.0)]


def test_insurance_is_told_from_a_double_by_the_chips():
    def against_ace(bet=10):
        g = RoundLogic([1])
        g.open({1: (bet, 1.0)})
        for rank, x, to in (("6", 0, 1), ("A", 0, "dealer"), ("5", 20, 1)):
            g.card(track(rank, x), to, bet)
        assert g.insurance({1: bet}) == []
        return g
    kinds = lambda events: [e.get("action", e["type"]) for e in events]
    g = against_ace()
    assert kinds(g.insurance({1: 15})) == ["insurance"]
    assert g.insurance({1: 15}) == []                                               # said once
    assert kinds(g.card(track("T", 40), 1, 25)) == ["double", "card"]               # on top of the insurance
    g = against_ace()
    assert g.insurance({1: 20}) == []
    assert kinds(g.card(track("T", 40), 1, 20)) == ["double", "card"]
    assert kinds(g.card(track("9", 90), "dealer", None)) == ["card"]
    g = against_ace(1)                                                              # one chip can't be halved
    assert g.insurance({1: 2}) == []
    assert kinds(g.insurance({1: 1})) == ["insurance"]
    g = against_ace(1)
    g.insurance({1: 2})
    assert kinds(g.card(track("K", 90), "dealer", None)) == ["insurance", "card"]
    g = RoundLogic([1])
    g.open({1: (10, 1.0)})
    for rank, x, to in (("6", 0, 1), ("9", 0, "dealer"), ("5", 20, 1)):
        g.card(track(rank, x), to, 10)
    assert g.insurance({1: 15}) == []                                               # no ace, no offer


def test_player_leaves_after_three_empty_rounds():
    logic = RoundLogic([1, 2])
    kinds = []
    for bets in ({1: (5, 1), 2: (5, 1)}, {1: (5, 1)}, {1: (5, 1)}, {1: (5, 1)}):
        kinds += [e["type"] for e in logic.open(bets) + logic.end()]
    assert kinds.count("player_joined") == 2 and kinds.count("player_left") == 1


def test_layout_round_trip(tmp_path):
    lay = L.PRESETS["home_2p"]()
    lay.save(tmp_path / "a.json")
    assert L.load(tmp_path / "a.json") == lay
    assert lay.spots[1].x > lay.spots[2].x          # first to act sits on the dealer's left


class NoReader:
    def read(self, picture):
        return [], []


def test_no_markers_gives_a_warning_not_events():
    frames = ((i / 12, np.zeros((360, 640, 3), np.uint8)) for i in range(5))
    steps = list(CameraRun(frames, L.PRESETS["home_2p"](), reader=NoReader()).steps())
    assert [e["type"] for e in steps[0].events] == ["table_open", "shuffle"]
    assert all(not s.events and s.status["warnings"] for s in steps[1:])


def test_picture_on_a_face_card_is_not_a_second_card():
    from countwatch.camera.tracking import drop_artwork
    king = card("K", 100, 100)
    ghost = Card(125, 135, 0, probs("J"), .5, 1, ((100, 100),))
    under = Card(80, 82, 0, probs("5"), .9, 1, ((54, 46),))
    assert drop_artwork([under, king, ghost]) == [under, king]


def test_live_page_may_show_the_camera_picture():
    from countwatch import dashboard
    from countwatch.camera.run import camera_page
    html = camera_page((Path(dashboard.__file__).parent / "dashboard.html").read_text(encoding="utf-8"))
    assert "img-src 'self' data:" in html and html.count('id="camera"') == 1


def test_bet_laid_before_the_clear_table_was_seen_is_read():
    from countwatch.camera.reader import Chip
    from countwatch.camera.tracking import TrayTracker
    zone = L.PRESETS["home_2p"]().bets[1]
    tray = TrayTracker(zone)
    felt = np.full((tray.size[1], tray.size[0], 3), 60, np.uint8)
    laid = felt.copy()
    laid[100:160, 100:160] = 230
    x, y = zone.x - MARGIN + 130 / 1.6, zone.y - MARGIN + 130 / 1.6
    t = 0.0
    for picture, chips, wanted in ((laid, 1, ["white"]), (felt, 0, []), (laid, 1, ["white"]), (felt, 0, [])):
        for _ in range(10):
            t += .1
            tray.unchanged(picture)
            tray.see([Chip(x, y, "white", .9)] * chips, t)
        assert tray.colours() == wanted


LIGHTS = {"lamp": lambda t: (.64, .85, 1) if t > 3 else (1, 1, 1), "flicker": lambda t: (1 + .15 * np.sin(14 * t),) * 3,
          "camera adjusts itself": lambda t: (1 - .3 * np.sin(t / 3),) * 3}


@pytest.mark.parametrize("light", LIGHTS.values(), ids=LIGHTS)
def test_bets_are_cleared_in_changing_light(light):
    from countwatch.camera.reader import Chip
    from countwatch.camera.tracking import Brightness, TrayTracker
    layout = L.PRESETS["home_2p"]()
    zone, look = layout.bets[1], Brightness(layout.width, layout.height)
    tray, rng = TrayTracker(zone), np.random.default_rng(3)
    x, y = zone.centre
    table = np.empty((int(layout.height), int(layout.width), 3), np.float32)
    table[:] = (150, 110, 90)
    laid = table.copy()
    laid[int(y) - 20:int(y) + 20, int(x) - 20:int(x) + 20] = 235
    noise, t = rng.normal(0, 2, table.shape).astype(np.float32), 0.0
    for picture, chips in ((table, 0), (laid, 1)) * 4:
        for _ in range(16):
            t += 1 / 12
            frame = np.clip(picture * np.float32(light(t)) + np.roll(noise, int(12 * t), 1), 0, 255).astype(np.uint8)
            tray.light = look.see(frame, np.eye(3), t)
            tray.unchanged(tray.picture(frame, np.eye(3)))
            tray.see([Chip(x, y, "white", .9)] * chips, t)
        assert tray.colours() == ["white"] * chips


def test_only_strong_changes_of_light_give_a_warning():
    from countwatch.camera.tracking import Brightness
    frame = np.full((300, 500, 3), 120, np.uint8)
    for swing, warned in ((.05, False), (.2, True)):
        look = Brightness(500, 300)
        for i in range(60):
            look.see((frame * (1 + swing * np.sin(i / 8))).astype(np.uint8), np.eye(3), i / 12)
        assert look.unsteady == warned
    assert np.allclose(look.see(np.zeros_like(frame), np.eye(3), 6), look.gain)         # a black picture changes nothing


def test_spot_whose_bare_table_was_never_seen_does_not_stop_the_program():
    """Something moves there from the first picture on, and no chip is ever read."""
    from countwatch.camera.tracking import TrayTracker
    tray = TrayTracker(L.PRESETS["home_2p"]().bets[1])
    rng = np.random.default_rng(1)
    for i in range(30):
        light = 60 + 60 * (i % 3) if i < 5 else 60 + 25 * (i % 2 and i < 8)
        tray.unchanged(np.clip(light + rng.normal(0, 2, (tray.size[1], tray.size[0], 3)), 0, 255).astype(np.uint8))
        tray.see([], i / 8)
    assert tray.colours() == []


def test_fixed_camera_without_markers():
    from countwatch.camera.markers import FixedView, project
    lay = L.PRESETS["home_2p"]()
    view = FixedView(lay, [(100, 50), (1100, 60), (1200, 700), (0, 690)])
    assert np.allclose(project(view.update(None), [(0, 0), (lay.width, lay.height)]), [(100, 50), (1200, 700)], atol=.01)
    with pytest.raises(ValueError):
        FixedView(lay, [(0, 0), (1, 1), (2, 2)])


def test_two_marks_on_one_corner_are_one_corner():
    from countwatch.camera.reader import _again
    queen, king = np.eye(13)[11], np.eye(13)[12]
    seen = [(226, 431, 0, 0, 0, queen)]
    assert _again(222, 435, queen, seen)
    assert not _again(222, 437, king, seen) and not _again(214, 431, queen, seen)


def test_new_card_lands_where_the_split_card_lay():
    b = Bench()
    a, pair, slid = card("9", 80, 120), card("9", 100, 98), card("9", 230, 120)
    b.show([a, pair], 12)
    b.show([a, slid], 2)
    b.show([a, slid, card("K", 99, 101)], 14)
    assert b.got == ["9", "9", "K"] and len(b.zone.tracks) == 3


def test_misread_card_does_not_become_a_second_card():
    b = Bench()
    b.show([card("8", 80, 120)], 12)
    b.show([card("T", 80, 120)], 30)
    assert b.got == ["8"]


def test_two_equal_cards_side_by_side_do_not_share_a_corner():
    from countwatch.camera.reader import merge
    king = probs("K")
    def corner(x, y, turn, score):
        up = np.radians(turn)
        return (x, y, x + 25 * np.cos(up) - 31 * np.sin(up), y + 25 * np.sin(up) + 31 * np.cos(up), turn, king, score, True)
    # From a video: the left card's lower corner is also about where the right card's lower left one would be.
    seen = [corner(291, 76, 0, .95), corner(344, 137, 180, .9), corner(269, 141, 178, .85), corner(222, 75, 0, .8)]
    cards = merge(seen, (25.0, 31.0))
    assert sorted((round(c.x), c.corners) for c in cards) == [(246, 2), (318, 2)]


def test_chip_of_the_same_colour_as_the_table_counts():
    from countwatch.camera.reader import Chip
    from countwatch.camera.tracking import TrayTracker
    zone = L.PRESETS["home_2p"]().bets[1]
    tray = TrayTracker(zone)
    felt = np.full((tray.size[1], tray.size[0], 3), (30, 20, 100), np.uint8)
    for i in range(20):
        tray.unchanged(felt)
        tray.see([Chip(zone.x + 60, zone.y + 60, "red", .8)] * (i > 9), i / 10)
    assert tray.colours() == ["red"]


def test_a_chip_that_keeps_changing_colour_is_unknown_and_the_bet_unread():
    """From a drawn film with strong glare: a white chip read as black made 111 of a bet of 12."""
    from countwatch.camera.reader import Chip
    from countwatch.camera.table import UNKNOWN
    from countwatch.camera.tracking import TrayTracker
    zone = L.PRESETS["home_2p"]().bets[1]
    tray = TrayTracker(zone)
    felt = np.full((tray.size[1], tray.size[0], 3), 60, np.uint8)
    def see(*colours):
        for c in colours:
            tray.unchanged(felt)
            tray.see([Chip(zone.x + 60, zone.y + 60, c, .8)], 0)
    see("white", "black", "black", "white", "black")
    assert tray.colours() == [UNKNOWN]
    see(*["white"] * 8)                     # the glare is gone
    assert tray.colours() == ["white"]


def test_logo_on_the_felt_is_not_a_card_when_a_chip_covers_part_of_it():
    b = Bench()
    logo = Card(150, 120, 0.0, probs("A"), .9, 1, ((125, 85),))
    b.show([logo], 6, drawn=False)
    b.show([logo], 20, hand=(150, 120), drawn=False)
    assert b.got == []


def test_ace_with_four_corners_seen_at_a_slant_is_one_card():
    from countwatch.camera.reader import merge
    ace = probs("A")
    def corner(x, y, turn, left):
        return (x, y, x, y, turn, ace, .8, left)
    seen = [corner(382, 146, 180, False), corner(430, 138, 180, True), corner(382, 100, 0, True), corner(430, 90, 0, False)]
    assert len(merge(seen, (24.0, 25.7))) == 1


def test_two_pairs_of_corners_on_one_ace_are_one_card():
    from countwatch.camera.reader import merge
    ace = probs("A")
    seen = [(351, 98, 380, 121, 0, ace, .8, True), (400, 90, 380, 121, 0, ace, .8, False),
            (351, 144, 371, 114, 180, ace, .8, False), (399, 137, 371, 114, 180, ace, .8, True)]
    assert len(merge(seen, (24.0, 25.2))) == 1


def test_dealer_turns_the_hole_card_with_the_first_card_in_hand():
    b = Bench()
    b.zone.away = 5.0
    b.show([card("A", 100, 120)], 20)
    b.show([], 42)
    b.show([card("K", 200, 120), card("A", 110, 125)], 20)
    assert sorted(b.got) == ["A", "K"]


def test_black_pips_on_dark_felt_are_not_bare_felt():
    b = Bench()
    w, h = b.zone.size
    felt = np.full((h, w, 3), 45, np.uint8)
    b.zone.forget()
    for _ in range(6):
        b.zone.unchanged(felt)
        b.zone.update([], 0.0)
    im = felt.copy()
    x, y = int((100 + MARGIN) * 1.6), int((120 + MARGIN) * 1.6)
    im[y - 70:y + 70, x - 50:x + 50] = 230
    for dx, dy in ((0, 0), (-18, -28), (18, 28), (-18, 28), (18, -28)):
        u, v = x + int(dx * 1.6), y + int(dy * 1.6)
        im[v - 10:v + 10, u - 10:u + 10] = 30
    b.zone.unchanged(im)
    assert not b.zone.is_bare(100, 120)
    assert b.zone.is_bare(250, 120)


def test_card_of_the_next_round_is_not_the_last_one_put_back():
    from countwatch.camera.pipeline import CameraRun
    reader = NoReader()
    reader.read_chips = reader.read_cards = lambda picture, place=None: []
    r = CameraRun(iter(()), L.PRESETS["home_2p"](), reader=reader)
    r.finder.update = lambda frame: np.eye(3)
    r.finder.quality, r.finder.shuffle_visible, r.seen, r.logic.dealing = 1.0, False, 99, True
    r.zones["dealer"].lifted = ["a card of this round"]
    r.last_card = 1.0
    r.frame(9.0, np.zeros((700, 900, 3), np.uint8))
    assert not r.logic.dealing and r.zones["dealer"].lifted == []


def test_ace_read_again_from_its_other_corners_is_not_a_second_card():
    from dataclasses import replace
    b = Bench()
    first = replace(card("A", 160, 119), points=((135, 148), (183, 142)))
    b.show([first], 12)
    other = replace(card("A", 158, 101), points=((135, 148), (183, 96)))
    b.show([first, other], 12)
    assert b.got == ["A"]
    b.show([first, card("A", 182, 133)], 12)        # a second ace, fanned
    assert b.got == ["A", "A"]


def test_dealer_ace_makes_room_for_the_hole_card():
    b = Bench()
    b.zone.away = 5.0
    b.show([card("A", 180, 100)], 20)
    b.show([], 8, hand=(180, 110))
    b.show([card("T", 210, 113), card("A", 108, 116)], 20)
    assert sorted(b.got) == ["A", "T"]


def test_two_queens_almost_on_top_of_each_other_are_two_cards():
    from dataclasses import replace
    b = Bench()
    under = replace(card("Q", 150, 120), points=((125, 85),), corners=1)
    b.show([replace(under, points=((125, 85), (175, 155)), corners=2)], 12)
    b.show([under, replace(card("Q", 158, 128), points=((133, 93), (183, 163)))], 15)
    assert b.got == ["Q", "Q"]


def test_cards_that_the_rules_rule_out_are_refused():
    logic = RoundLogic([1, 2])
    logic.open({1: (5, 1.0)})
    for r, to in (("T", 1), ("A", "dealer"), ("5", 1)):
        logic.card(track(r), to, 5)
    assert not logic.impossible(track("6"), 1)
    logic.card(track("6"), 1, 5)
    assert logic.impossible(track("6"), 1)              # nobody draws to 21
    assert not logic.impossible(track("8"), 1)          # not one that lies there, so an earlier card was misread
    assert not logic.impossible(track("6"), "dealer")
    logic.card(track("6"), "dealer", None)
    assert not logic.impossible(track("4"), "dealer")   # soft 17 may be hit
    logic.card(track("4"), "dealer", None)
    assert logic.impossible(track("A"), "dealer")


def test_cards_dealt_straight_after_a_shuffle_are_read():
    b = Bench()
    b.zone.forget()
    b.show([card("9", 80, 120)], 15)
    assert b.got == ["9"]


def test_known_corner_of_a_half_hidden_card_is_not_a_new_card():
    from countwatch.camera.tracking import _same_print
    four, half = track("4", 142, 107), track("A", 194, 100)
    four.marks, half.points, half.ends = ((117, 72), (167, 142)), ((168, 141),), 1
    assert _same_print(half, four)
    half.points = ((180, 141),)
    assert not _same_print(half, four)


def test_spots_tell_an_eight_from_a_ten():
    import cv2
    from countwatch.camera.spots import SPOTS, second_look
    for r in "A23456789T":
        im = np.full((200, 200, 3), 235, np.uint8)
        for x, y in SPOTS[r]:
            cv2.circle(im, (int(100 + (x - .5) * 63 * 1.6), int(100 + (y - .5) * 88 * 1.6)), 7, (30, 30, 30), -1)
        k = Card(100 / 1.6, 100 / 1.6, 180.0, probs("T") if r == "8" else np.full(13, 1 / 13), .9, 2, ())
        second_look(cv2.GaussianBlur(im, (0, 0), 2), [k], 1.6)
        assert k.rank == r
    k = card("K", 62, 62)
    second_look(np.random.default_rng(1).integers(0, 255, (200, 200, 3), np.uint8), [k], 1.6)
    assert k.rank == "K"


def test_a_film_keeps_its_id_when_it_is_renamed(tmp_path):
    from countwatch.camera.capture import recording_id
    for name, data in (("a.mp4", b"x" * 99), ("b.mp4", b"x" * 99), ("c.mp4", b"y" * 99)):
        (tmp_path / name).write_bytes(data)
    a, b, c = (recording_id(tmp_path / n) for n in ("a.mp4", "b.mp4", "c.mp4"))
    assert a == b != c
    assert recording_id(0) != recording_id(0)


def test_bare_table_is_learned_from_a_shaking_camera():
    b = Bench()
    b.zone.forget()
    w, h = b.zone.size
    for i in range(8):
        im = np.full((h, w, 3), 60, np.uint8)
        im[200:208, 100 + 8 * (i % 2):108 + 8 * (i % 2)] = 230          # a printed letter that jumps about
        b.zone.unchanged(im)
        assert b.zone.still == 0
        b.zone.update([], i / 12)
    assert b.zone.empty is not None


def test_a_hand_on_the_table_after_a_shuffle_is_not_taken_for_felt():
    b = Bench()
    w, h = b.zone.size
    felt = np.full((h, w, 3), 60, np.uint8)
    hand = felt.copy()
    hand[h // 4:, :] = 150
    for t, picture in ((0, felt), (1, hand)):
        b.zone.forget()
        for i in range(8):
            b.zone.unchanged(picture)
            b.zone.update([], t + i / 12)
    b.zone.unchanged(felt)
    assert b.zone.is_bare(b.zone.zone.x + b.zone.zone.w / 2, b.zone.zone.y + b.zone.zone.h / 2)


def test_corners_of_one_ace_put_together_by_turns_are_one_card():
    a, b, c, d = (183, 149), (134, 153), (137, 109), (186, 104)
    ace = lambda x, y, *points: Card(x, y, 6.0, probs("A"), .9, len(points), points)  # noqa: E731
    s = Bench()
    s.show([ace(159, 118, d)], 25)
    s.show([ace(160, 129, a, c), ace(112, 132, b)], 7)          # not read where it was thought to lie, so two more begin
    s.show([ace(160, 132, a, c, b), ace(159, 118, d)], 14)      # they may not take its corners from it
    assert s.got == ["A"]
    s = Bench()
    s.show([ace(160, 129, a, b, c, d)], 12)
    s.show([ace(160, 126, c, a, d), ace(112, 132, b)], 6)
    s.show([ace(160, 132, a, c, b), ace(159, 118, d)], 3)       # the lone corner is one of these now, but they still lie where the ace does
    s.show([ace(160, 126, c, a, d), ace(112, 132, b)], 20)
    assert s.got == ["A"]


def test_a_letter_near_the_edge_of_a_card_with_both_ends_in_view_is_its_own():
    from countwatch.camera.tracking import drop_artwork
    ace = Card(159, 181, 17, probs("A"), .95, 2, ((129, 196), (176, 211)))            # both corners of one end
    ghost = Card(162, 185, 26, probs("K"), .82, 1, ((196, 171),))
    assert drop_artwork([ace, ghost]) == [ace]
    king = Card(140, 135, 0, probs("K"), .82, 1, ((165, 170),))                       # really lies there, on the other end
    assert drop_artwork([ace, king]) == [ace, king]
    b = Bench()
    b.show([ace], 12)
    b.show([ace, ghost], 20)
    b.show([ace], 12)
    assert b.got == ["A"]
