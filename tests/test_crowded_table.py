"""Awkward things at a crowded table, one each, on a drawn table with a perfect reader. Whatever fails is the fault of what follows the cards.

Places are mm from the corner of a spot zone (220 x 300, neighbours touch). `table_scene.py` moves the cards and hands.
"""

import numpy as np
import pytest
import table_scene as S
from countwatch.camera import layout as L
from countwatch.camera.reader import Card
from countwatch.camera.tracking import FixedZone
from countwatch.count import RANKS


class At:
    """A cramped table, and places given per seat."""

    def __init__(self, bets=False, seats=5):
        self.s = S.Scene(S.cramped(seats), noise=0.0)
        if bets:
            for q in self.s.layout.spots:
                self.s.bet(q, 1)
            self.s.wait(1.5)

    def deal(self, rank, seat, x, y, wait=1.2, rot=0):
        z = self.s.layout.spots[seat]
        b = self.s.deal(rank, seat, z.x + x, z.y + y, rot)
        self.s.wait(wait)
        return b

    def dealer(self, rank="6", dx=-35, wait=1.2, **kw):
        cx, cy = self.s.layout.dealer.centre
        b = self.s.deal(rank, "dealer", cx + dx, cy, **kw)
        self.s.wait(wait)
        return b

    def once(self, *cards, seat=True):
        """What was reported is exactly these cards, each for its own seat unless `seat` is false.

        Which of two equal cards of one hand a report came from does not matter.
        """
        s = self.s
        s.wait(2)
        want, got = [(b.rank, b.seat if seat else 0) for b in cards], [(r, to if seat else 0) for r, to in s.got]
        key = lambda q: (str(q[1]), q[0])
        assert sorted(got, key=key) == sorted(want, key=key), "times each was reported: " + ", ".join(f"{b.rank} {s.times(b)}" for b in cards)


def test_hand_slid_along_so_that_one_card_covers_the_old_place_of_the_other():
    t = At()
    a, b = t.deal("9", 3, 80, 230), t.deal("4", 3, 98, 208)
    t.s.slide([a, b], -18, 22)                          # the 4 now lies where the 9 was
    t.once(a, b)


def test_card_slid_away_and_another_dealt_on_its_old_place():
    t = At()
    a = t.deal("K", 3, 70, 230)
    t.s.slide(a, 70, 0)
    b = t.deal("5", 3, 70, 230)
    t.once(a, b)


def test_lifted_card_is_laid_down_beside_its_place_which_another_card_covers():
    t = At()
    a, b = t.deal("7", 3, 70, 230), t.deal("Q", 3, 88, 208)
    t.s.move([a], [(a.x, a.y + 5, 0)], .2, "lifted")
    a.on, t.s.changed = False, True
    t.s.slide(b, -18, 22, .3)                           # the queen is pushed onto the place of the 7
    t.s.wait(.5)
    t.s.top += 1
    a.on, a.z = True, t.s.top
    t.s.move([a], [(b.x + 60, b.y, 0)], .3)
    t.once(a, b)


def test_only_card_on_the_table_lifted_for_a_second_does_not_end_the_round():
    t = At()
    a = t.deal("7", 3, 70, 230)
    t.s.lift(a, 1.0, 10, 0)
    b = t.dealer("6")
    t.once(a, b)
    assert not t.s.watch.ends


def split(t, pitch, first="8", then=("3", "K", "K", "5")):
    """8 8 is split, hand by hand gets two more cards. The dealer shows a 6."""
    a, up, b = t.deal(first, 3, 70, 230), t.dealer("6"), t.deal(first, 3, 88, 208)
    if t.s.chips:
        t.s.bet(3, 2)
    z = t.s.layout.spots[3]
    t.s.move([b], [(z.x + 70 + pitch, z.y + 230, 0)], .4, "split")
    t.s.wait(.8)
    cards = [t.deal(then[0], 3, 77, 206), t.deal(then[1], 3, 85, 181),
             t.deal(then[2], 3, 77 + pitch, 206), t.deal(then[3], 3, 85 + pitch, 181)]
    return [a, up, b, *cards]


def test_split_55_mm_wide_with_bets_seen_loses_no_card():
    t = At(bets=True)
    t.once(*split(t, 55))


def test_split_90_mm_wide_with_bets_not_seen_loses_no_card():
    t = At()
    t.once(*split(t, 90))


def test_third_equal_card_that_lands_where_the_split_one_lay_is_counted():
    t = At(bets=True)
    a, up, b = t.deal("8", 3, 70, 230), t.dealer("6"), t.deal("8", 3, 88, 208)
    t.s.bet(3, 2)
    t.s.slide(b, 72, 22, .4, what="split")
    t.s.wait(.6)
    c = t.deal("8", 3, 86, 207)
    t.once(a, up, b, c)


def test_hand_next_door_moved_to_make_room_and_a_card_laid_on_its_old_place():
    t = At()
    a, b = t.deal("T", 2, 45, 230), t.deal("6", 2, 63, 208)         # seat 2 is on the right of seat 3
    c = t.deal("9", 3, 150, 230)
    t.s.move([a, b], [(a.x + 63, a.y, 0), (b.x + 63, b.y, 0)], .5, "moved for a split next door")
    d = t.deal("J", 3, 200, 212)
    t.once(a, b, c, d)


def test_card_lying_across_the_line_between_two_seats_is_reported_once():
    t = At()
    a = t.deal("9", 3, 217, 200)
    t.once(a, seat=False)


def test_third_card_that_runs_over_the_line_belongs_to_its_own_hand():
    t = At()
    a, b, c = t.deal("2", 3, 165, 230), t.deal("5", 3, 195, 214), t.deal("4", 3, 226, 198)
    t.once(a, b, c)


def test_equal_cards_of_two_neighbours_on_either_side_of_the_line_stay_two():
    t = At()
    a, b = t.deal("K", 3, 180, 220), t.deal("K", 2, 32, 220)        # 67 mm apart
    t.once(a, b)


def test_last_dealer_card_swept_within_half_a_second_of_landing_is_counted():
    t = At()
    p, a, b = t.deal("9", 3, 70, 230), t.dealer("6"), t.dealer("T", 33)
    c = t.dealer("7", 95, wait=.4)
    t.s.sweep([a, b, c])
    t.s.sweep([p])
    t.once(p, a, b, c)


def test_card_that_only_passes_over_is_not_counted():
    t = At()
    a = t.dealer("6")
    z = t.s.layout.spots
    b = t.s.add("5", 1, z[1].x + 100, z[1].y + 150, lies=False)
    t.s.move([b], [(z[5].x + 60, z[5].y + 150, 0)], .9, hand=False)
    t.s.remove([b])
    t.once(a)


def test_two_real_equal_cards_side_by_side_stay_two():
    t = At()
    a, b = t.deal("Q", 3, 70, 230), t.deal("Q", 3, 88, 208)
    c, d = t.deal("4", 2, 60, 230), t.deal("4", 2, 125, 230)
    t.once(a, b, c, d)


def blurred(t, stretch):
    """From now on both ends of a card are read, but too far apart to be put together."""
    read = t.s.read_cards

    def off(picture, *args, **kw):
        keep = t.s.corners
        t.s.corners = [(b, x, y + (stretch if y > b.y else 0), *more) for b, x, y, *more in keep]
        try:
            return read(picture, *args, **kw)
        finally:
            t.s.corners = keep
    t.s.read_cards = off


@pytest.mark.parametrize("stretch", [22, 30])
def test_two_ends_of_one_card_read_a_little_off_are_not_two_cards(stretch):
    t = At()
    blurred(t, stretch)
    a = t.deal("8", 3, 80, 200)
    t.s.wait(6)
    t.once(a)


def test_two_equal_cards_that_show_one_corner_each_are_two():
    t = At()
    a, b = t.deal("8", 3, 70, 230), t.deal("8", 3, 92, 200)
    read = t.s.read_cards

    def upper(picture, *args, **kw):
        keep = t.s.corners
        t.s.corners = [c for c in keep if c[2] < c[0].y]
        try:
            return read(picture, *args, **kw)
        finally:
            t.s.corners = keep
    t.s.read_cards = upper
    t.s.wait(5)
    t.once(a, b)


def test_equal_card_that_hides_the_lower_corner_of_the_one_below_is_counted():
    t = At()
    a, b = t.deal("Q", 3, 70, 230), t.deal("6", 3, 88, 208)
    c = t.deal("6", 3, 106, 196)
    t.once(a, b, c)


def test_card_of_the_same_rank_on_the_same_place_in_the_next_round_is_counted():
    t = At()
    a, *rest = t.deal("5", 3, 70, 230), t.deal("K", 3, 82, 205), t.deal("9", 4, 70, 230)
    t.s.sweep([a, *rest])
    t.s.wait(1.2)
    b = t.deal("5", 3, 71, 229)
    t.once(a, *rest, b)


def test_equal_card_dealt_beside_one_that_a_hand_covers_is_counted():
    t = At()
    a = t.deal("K", 3, 70, 230)
    t.s.rest(a.x, a.y, 4, player=True)
    t.s.wait(.5)
    b = t.deal("K", 3, 125, 200)
    t.s.wait(4)
    t.once(a, b)


def test_equal_card_dealt_beside_one_that_other_cards_cover_is_counted():
    t = At()
    a, b = t.deal("6", 3, 60, 230), t.deal("2", 3, 65, 218)         # the 2 hides both corners of the 6
    c = t.deal("6", 3, 128, 215)
    t.once(a, b, c)


def test_seven_cards_running_to_the_dealer_are_each_counted_once():
    t = At()
    cards = [t.deal(r, 3, 60 + 10 * i, 250 - 34 * i) for i, r in enumerate("A2A23A2")]
    t.once(*cards)


def test_fresh_card_under_a_resting_hand_is_counted_once_when_the_hand_goes():
    t = At()
    a = t.deal("9", 3, 90, 200, wait=0)
    t.s.rest(a.x, a.y, 3)
    t.s.wait(4)
    t.once(a)


def test_card_laid_across_for_a_double_and_hole_card_from_under_the_first():
    t = At(bets=True)
    a, up, b = t.deal("6", 3, 70, 230), t.dealer("9"), t.deal("5", 3, 88, 208)
    hole = t.dealer("T", -27, face=False, under=up)
    t.s.bet(3, 2)
    c = t.deal("7", 3, 106, 186, rot=90)
    t.s.flip(hole, up.x + 66, up.y)
    t.once(a, up, b, c, hole)


def test_busted_hand_swept_early_is_not_the_end_of_the_round():
    t = At()
    a, b, up = t.deal("T", 1, 60, 230), t.deal("9", 2, 60, 230), t.dealer("7")
    c, d = t.deal("6", 1, 78, 208), t.deal("8", 2, 78, 208)
    e = t.deal("Q", 1, 96, 186)
    t.s.sweep([a, c, e])
    f = t.deal("3", 2, 96, 186)
    t.once(a, b, up, c, d, e, f)
    assert not t.s.watch.ends


def bust(t, shown):
    """Seat 1 goes over 21 with a queen that lies there for `shown` seconds."""
    a, b, up = t.deal("T", 1, 60, 230), t.deal("9", 2, 60, 230), t.dealer("7")
    c, d = t.deal("6", 1, 78, 208), t.deal("8", 2, 78, 208)
    q = t.deal("Q", 1, 96, 186, wait=shown)
    t.s.sweep([a, c, q])
    return [a, b, up, c, d, q, t.deal("3", 2, 96, 186)]


@pytest.mark.parametrize("shown", [.25, .4, .6, .8])
def test_card_that_busts_a_hand_which_is_cleared_at_once_is_counted(shown):
    t = At()
    t.once(*bust(t, shown))
    assert not t.s.watch.ends


def test_whole_hand_picked_up_for_five_seconds_and_laid_down_askew_is_not_counted_again():
    t = At()
    hand = [t.deal(r, 3, 60 + 18 * i, 230 - 22 * i) for i, r in enumerate("524")]
    other, up = t.deal("9", 4, 60, 230), t.dealer("7")
    t.s.lift(hand, off=5, dx=9, dy=-14)
    t.once(*hand, other, up)


def test_last_card_of_a_long_hand_beyond_its_zone_is_counted():
    lay = S.cramped(5)
    z = lay.dealer
    lay.dealer = S.L.Zone(z.x, z.y, z.w, 90)         # leaves a strip between the dealer and the spots that is in no zone
    t = At()
    t.s = S.Scene(lay, noise=0.0)
    hand = [t.deal(r, 3, 90, y) for r, y in (("5", 180), ("2", 115), ("3", 50), ("K", -15))]
    t.once(*hand)


def played(t):
    return [a for _, _, a in t.s.watch.actions]


def test_two_tens_laid_far_apart_are_no_split():
    t = At(bets=True)
    a, up, b = t.deal("J", 3, 60, 240), t.dealer("7"), t.deal("Q", 3, 85, 172)
    t.once(a, up, b)
    assert "split" not in played(t)


def test_pair_pulled_apart_is_a_split():
    t = At(bets=True)
    a, up, b = t.deal("8", 3, 60, 230), t.dealer("7"), t.deal("8", 3, 78, 208)
    t.s.slide(b, 60, 22)
    c = t.deal("5", 3, 78, 180)
    t.once(a, up, b, c)
    assert played(t).count("split") == 1


def test_card_laid_across_is_a_double_even_when_the_chips_cannot_be_read():
    t = At(bets=True)
    a, up, b = t.deal("6", 3, 60, 230), t.dealer("7"), t.deal("5", 3, 78, 208)
    c = t.deal("9", 3, 96, 186, rot=90)
    t.once(a, up, b, c)
    assert played(t).count("double") == 1


@pytest.mark.parametrize("rank", ["K", "8", "9"])
def test_second_half_of_a_split_draws_a_rank_of_the_busted_first_half(rank):
    t = At(bets=True)
    a, up, b = t.deal("8", 3, 60, 230), t.dealer("6"), t.deal("8", 3, 78, 208)
    t.s.bet(3, 2)
    t.s.slide(b, 72, 22, .4, what="split")
    t.s.wait(.8)
    c, d = t.deal("6", 3, 78, 208), t.deal("K", 3, 96, 186)
    t.s.sweep([a, c, d])
    t.s.wait(.8)
    e, f = t.deal(rank, 3, 168, 208), t.deal("5", 3, 186, 186)
    t.once(a, up, b, c, d, e, f)


def test_next_seat_draws_the_rank_of_a_pair_that_just_went_bust():
    t = At()
    a, b, up = t.deal("T", 1, 60, 230), t.deal("9", 2, 60, 230), t.dealer("7")
    c, d, e = t.deal("2", 1, 78, 208), t.deal("4", 2, 78, 208), t.deal("T", 1, 96, 186)
    t.s.sweep([a, c, e])
    t.s.wait(.8)
    t.once(a, b, up, c, d, e, t.deal("T", 2, 96, 186))


def test_another_dealer_lays_the_row_nearer_the_players():
    t = At()
    every, (cx, cy) = [], t.s.layout.dealer.centre
    for n in range(5):
        y = cy - 25 + (45 if n >= 3 else 0)
        cards = [t.deal("9", 3, 60, 230), t.deal("7", 4, 60, 230)]
        for i, rank in enumerate("6J5"):
            cards.append(t.s.deal(rank, "dealer", cx - 35 + 68 * i, y))
            t.s.wait(1.2)
            if i == 0:
                cards += [t.deal("T", 3, 78, 208), t.deal("K", 4, 78, 208)]
        t.s.sweep(cards)
        t.s.wait(2)
        every += cards
    t.once(*every)


@pytest.mark.parametrize("pause", [.3, .6])
def test_collected_card_that_stops_beside_the_next_hand_is_not_new(pause):
    t = At()
    a, b, up = t.deal("T", 2, 60, 230), t.deal("9", 3, 60, 230), t.dealer("7")
    c, d, hole = t.deal("6", 2, 78, 208), t.deal("8", 3, 78, 208), t.dealer("Q", 33)
    x, y = t.s.layout.spots[3].x + 145, t.s.layout.spots[3].y + 215
    t.s.reach([(t.s.t, c.x, c.y - 85), (t.s.t + .45, x, y - 85), (t.s.t + .45 + pause, x, y - 85), (t.s.t + .9 + pause, 500, 0)])
    t.s.move([a, c], [(x - 5, y + 3, 0), (x, y, 0)], .45, "swept", hand=False)
    t.s.wait(pause)
    t.s.sweep([a, c, b, d], drag=300)
    t.s.sweep([up, hole])
    t.once(a, b, up, c, d, hole)


def test_hand_nudged_while_an_arm_covers_it_for_seconds():
    t = At()
    a, b, up, c = t.deal("8", 3, 60, 230), t.deal("9", 4, 60, 230), t.dealer("7"), t.deal("5", 3, 78, 208)
    t.s.rest(a.x + 9, a.y - 10, 3.8, player=True)
    t.s.wait(3)
    t.s.slide([a, c], 25, 6, .4, hand=False)
    t.s.wait(2)
    t.once(a, b, up, c)


@pytest.mark.parametrize("left, play", [(1, "surrender"), (0, "hit")])
def test_two_cards_taken_early_are_a_surrender_when_half_the_bet_is_left(left, play):
    t = At()
    t.s.bet(3, 2)
    t.s.wait(1.5)
    a, b, up = t.deal("T", 3, 60, 230), t.deal("9", 4, 60, 230), t.dealer("9")
    c, d = t.deal("6", 3, 78, 208), t.deal("K", 4, 78, 208)
    t.s.sweep([a, c])
    t.s.bet(3, left)
    t.s.wait(3)
    t.once(a, b, up, c, d, t.dealer("8", 33))
    assert [p for _, s, p in t.s.watch.actions if s == 3] == [play]


# ---- readings that fool the tracker, laid before it directly --------------------------------------
def readings(*frames, times=10):
    """What a zone reports when it sees each of these sets of cards `times` times in turn. A card is (rank, x, y, corners seen, turned)."""
    zone, told, t = FixedZone(L.Zone(0, 0, 400, 300)), [], 0.0
    zone.empty = np.zeros((int(zone.size[1] / 8), int(zone.size[0] / 8), 3), np.float32)
    zone.previous = np.full_like(zone.empty, 200)
    zone.guessed = np.zeros(zone.empty.shape[:2], bool)
    zone._ready, zone.gone = lambda: True, lambda *_: False
    for step in frames:
        for i in range(times):
            t += 1 / 12
            cards = []
            for rank, x, y, corners, up in step[i % len(step)] if isinstance(step[0], list) else step:
                p = np.full(13, .001)
                p[RANKS.index(rank)] = 1
                cards.append(Card(x, y, up, p / p.sum(), .85, len(corners), tuple((x + 26 * a, y + 34 * b) for a, b in corners)))
            told += zone.update(cards, t)
    return [k.rank for k in told], zone


ENDS, SIDE = ((-1, -1), (1, 1)), ((-1, 1),)


def test_one_blurred_card_read_as_two_ranks_by_turns_is_one_card():
    five, three = ("5", 100, 100, ENDS, 0), ("3", 103, 103, ENDS, 9)
    assert readings([[five], [five], [three]], times=30)[0] == ["5"]
    assert readings([five, three], times=30)[0] in (["5"], ["3"])                       # both at once
    turned = ("3", 101, 101, ENDS, 9)
    assert readings([five], [turned], [turned, five], times=30)[0] == ["5"]             # and for good from some moment on


def test_a_card_whose_ends_read_as_two_ranks_is_one_card():
    jack, half, king = ("J", 100, 100, ENDS, 175), ("J", 95, 103, ENDS[:1], 3), ("K", 104, 105, SIDE, 12)
    assert readings([half, king], [jack, king], [half, king], times=5)[0] == ["J"]


def test_a_card_that_was_moved_and_shows_one_corner_since_is_compared_without_error():
    zone = readings([("5", 100, 100, ENDS, 0)], times=12)[1]
    zone.tracks[0].marks = ()                           # as after it was slid half under another
    told = [n for i in range(12) for n in zone.update([Card(100, 100, 0, zone.tracks[0].probs, .9, 1, ((74, 66),)),
                                                       Card(103, 103, 0, np.eye(13)[2], .9, 2, ((77, 69), (129, 137)))], 1.1 + i / 12)]
    assert len(told) <= 1


def test_two_cards_of_a_tight_hand_are_still_two():
    assert sorted(readings([("5", 100, 100, SIDE, 0), ("3", 112, 86, ENDS, 0)], times=30)[0]) == ["3", "5"]


def test_the_middle_of_a_card_is_put_right_when_it_had_been_made_of_two_cards_corners():
    corners = tuple((106 + 26 * a, 100 + 34 * b) for a, b in ENDS)
    zone = readings([("A", 130, 100, ENDS, 0)], times=12)[1]
    k = zone.tracks[0]
    k.points = k.marks = corners                        # they were right all along, only the middle was not
    told = [n for i in range(20) for n in zone.update([Card(106, 100, 0, k.probs, .9, 2, corners)], 2 + i / 12)]
    assert not told and [(round(q.x), round(q.y)) for q in zone.tracks] == [(106, 100)]


def test_a_known_corner_that_reads_as_another_rank_is_no_new_card():
    """Another card covers most of a 2, and what is left of it reads as a 7, with its middle elsewhere."""
    two, seven = ("2", 100, 100, SIDE, 0), ("7", 126, 119, ((-46 / 26, 14 / 34),), 60)
    assert readings([("2", 100, 100, ENDS, 0)], [two, seven], times=30)[0] == ["2"]


# ---- splits into three and four hands ----------------------------------------------------------------
def split_again(seat, gap, fan=(18, -48)):
    """8 8 split, the first half gets a third 8 and is split again. The hands lie `gap` apart and the third reaches into the next seat's place."""
    t = At(bets=True)
    lay = lambda rank, s, hand, n: t.deal(rank, s, 60 + hand * gap + n * fan[0], 235 + n * fan[1])  # noqa: E731
    z = t.s.layout.spots[seat]
    first = {s: lay(r, s, 0, 0) for s, r in ((seat - 1, "T"), (seat, "8"))}
    up = t.dealer("6")
    second = {s: lay(r, s, 0, 1) for s, r in ((seat - 1, "9"), (seat, "8"))}
    cards = [*first.values(), up, *second.values()]
    halves = [second[seat]]
    t.s.bet(seat, 2)
    t.s.slide(halves[0], 60 + gap - 78, 48)
    third = lay("8", seat, 0, 1)
    t.s.bet(seat, 3)
    t.s.slide(third, 60 + 2 * gap - 78, 48)
    assert abs(third.x - z.x - 60 - 2 * gap) < 2
    cards += [third, lay("T", seat, 0, 1), lay("7", seat, 1, 1), lay("4", seat, 1, 2), lay("9", seat, 2, 1)]
    cards.append(t.dealer("T", 33))
    t.once(*cards)
    return t


@pytest.mark.parametrize("gap", [76, 98])
def test_pair_split_twice_keeps_its_cards_and_plays(gap):
    t = split_again(3, gap)
    assert [a for _, s, a in t.s.watch.actions if s == 3] == ["split", "split", "stand", "hit", "stand", "stand"]
    assert [a for _, s, a in t.s.watch.actions if s == 2] == ["stand"]


def test_double_after_a_double_in_a_split_is_told_by_the_chips():
    from test_camera import acts, track
    from countwatch.camera.pipeline import RoundLogic
    g = RoundLogic([1])
    g.open({1: (10, 1.0)})
    for rank, x in (("8", 0), ("8", 150)):
        g.card(track(rank, x), 1, 10)
    assert acts(g.card(track("3", 20), 1, 20)) == [("split", 1.0)]
    assert acts(g.card(track("T", 40), 1, 30)) == [("double", 1.0)]
    g.card(track("5", 170), 1, 30)
    assert acts(g.card(track("4", 190), 1, 30)) == [("hit", 1.0)]                       # those are still the chips of the first double
