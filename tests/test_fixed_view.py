"""A camera that never moves and sees no markers: nobody films a clear table first."""

from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
from countwatch.camera import layout as L  # noqa: E402
from countwatch.camera.markers import FixedView  # noqa: E402
from countwatch.camera.pipeline import CameraRun  # noqa: E402
from countwatch.camera.reader import PX_MM, Card, TableReader  # noqa: E402
from countwatch.camera.tracking import MARGIN, PEEKED, FixedZone, ZoneTracker, covers  # noqa: E402
from countwatch.count import RANKS  # noqa: E402

FPS = 12
BLACK, GREEN = (22, 20, 20), (50, 90, 30)       # felt, blue-green-red
HAND = (90, 130, 200)
GRAIN = np.random.default_rng(1).normal(0, 3, (5, 500, 600, 3)).astype(np.float32)


def probs(rank):
    p = np.full(13, .001)
    p[RANKS.index(rank)] = 1
    return p / p.sum()


def card(rank, x, y):
    return Card(x, y, 0.0, probs(rank), .9, 2, ((x - 25, y - 35), (x + 25, y + 35)))


class Film:
    """A zone filmed with a little noise. Cards are read where nothing hides their corners, as a real reader would."""

    def __init__(self, felt=BLACK, printed=False, away=None, logo=None):
        self.zone = FixedZone(L.Zone(0, 0, 320, 265), *([away] if away else []))
        self.felt, self.printed, self.logo, self.light = felt, printed, logo, 0
        self.t, self.got, self.frames = 0.0, [], 0

    def show(self, seconds, *cards, hands=(), missed=()):
        for _ in range(round(seconds * FPS)):
            self.frame(cards, hands, missed)
        return self

    def frame(self, cards, hands, missed):
        w, h = self.zone.size
        im = np.empty((h, w, 3), np.float32)
        im[:] = self.felt
        if self.logo:                           # a large light print, as (x, y, half a width, half a height) in mm
            x, y, a, b = (int(v * PX_MM) for v in (self.logo[0] + MARGIN, self.logo[1] + MARGIN, *self.logo[2:]))
            im[max(y - b, 0):y + b, max(x - a, 0):x + a] = (150, 170, 190)
        if self.printed:                        # a ring of letters and a line, white on the felt
            im[330:338, 20:w - 20] = 235
            for x in range(40, w - 40, 36):
                im[60:84, x:x + 5] = im[60:65, x:x + 18] = 235
        at = lambda v: int((v + MARGIN) * PX_MM)  # noqa: E731
        for c in cards:
            x, y = at(c.x), at(c.y)
            im[max(y - 70, 0):y + 70, max(x - 50, 0):x + 50] = 235
            for dx, dy in ((-40, -56), (40, 56), (-14, -28), (14, 28), (0, 0)):
                im[max(y + dy - 7, 0):max(y + dy + 7, 0), max(x + dx - 5, 0):max(x + dx + 5, 0)] = 35
        for x, y, half_w, half_h in hands:
            im[max(at(y - half_h), 0):at(y + half_h), max(at(x - half_w), 0):at(x + half_w)] = HAND
        im = np.clip(im + self.light + GRAIN[self.frames % len(GRAIN)][:h, :w], 0, 255).astype(np.uint8)
        self.frames += 1
        seen = []
        for i, c in enumerate(cards):
            clear = [p for p in c.points if not any(abs(p[0] - x) < a and abs(p[1] - y) < b for x, y, a, b in hands)
                     and not any(covers(o, p) for o in cards[i + 1:])]
            if clear and c not in missed:
                seen.append(Card(c.x, c.y, c.up, c.probs, c.score, len(clear), tuple(clear)))
        self.t += 1 / FPS
        if self.zone.unchanged(im) and self.zone.settled:       # as CameraRun does: a still picture is not read again
            for k in self.zone.tracks:
                if any(np.hypot(k.x - c.x, k.y - c.y) < 9 for c in self.zone.cards):
                    k.last = self.t
            return
        self.got += [k.rank for k in self.zone.update(seen, self.t)]

    @property
    def here(self):
        return sorted(k.rank for k in self.zone.tracks if k.reported)


TABLES = pytest.mark.parametrize("table", [dict(felt=BLACK), dict(felt=GREEN), dict(felt=GREEN, printed=True), dict(felt=(110, 60, 40), printed=True)],
                                 ids=["black", "green", "green printed", "blue printed"])
over = lambda x, y: ((x, y, 60, 62),)   # noqa: E731  a hand that hides a whole card at x, y


@TABLES
def test_three_rounds_on_one_place(table):
    f = Film(**table).show(2)
    for _ in range(3):
        f.show(4, card("K", 90, 120)).show(4, card("K", 90, 120), card("5", 110, 138)).show(3)
        assert f.here == []
    assert f.got == ["K", "5"] * 3


@TABLES
def test_a_card_that_lies_for_a_minute_is_one_card(table):
    f = Film(**table).show(2).show(60, card("8", 150, 120))
    assert f.got == f.here == ["8"]


@pytest.mark.parametrize("seconds", [2, 20])
def test_round_that_was_under_way_when_the_film_starts_comes_to_its_end(seconds):
    """Nobody has seen yet that there is a print on the felt under these cards."""
    f = Film(GREEN, logo=(110, 130, 70, 70)).show(seconds, card("9", 90, 120), card("6", 120, 145)).show(5)
    assert sorted(f.got) == ["6", "9"] and f.here == []
    assert f.show(4, card("K", 95, 125)).show(4).got[2:] == ["K"] and f.here == []


@pytest.mark.parametrize("seconds", [.5, 5, 20])
def test_cards_that_lie_there_when_the_film_starts_are_reported(seconds):
    """A stretch of play can begin with the first cards down. No clear table is promised."""
    f = Film(GREEN).show(seconds, card("9", 90, 120)).show(4, card("9", 90, 120), card("4", 220, 120))
    assert sorted(f.got) == ["4", "9"]


def test_card_that_the_first_picture_shows_unread_is_no_part_of_the_table():
    """The table is learned from the first picture. The card must still be counted, and so must a later one in its place."""
    a = card("7", 90, 120)
    f = Film(GREEN).show(.5, a, hands=((65, 85, 9, 9), (115, 155, 9, 9))).show(2, a)      # fingers on both corners
    assert f.got == ["7"]
    f.show(4).show(2, card("4", 93, 122))
    assert f.got == ["7", "4"]


def test_cards_from_the_start_do_not_spoil_the_next_round():
    f = Film(GREEN).show(5, card("9", 90, 120)).show(4)
    f.show(4, card("9", 90, 120)).show(4)
    assert f.got[-1:] == ["9"] and f.here == [] and len(f.got) <= 2


@TABLES
@pytest.mark.parametrize("rests", [1, 4, 15])
def test_a_hand_resting_when_the_table_is_first_seen(table, rests):
    f = Film(**table).show(rests, hands=over(90, 120)).show(3)
    for _ in range(2):
        f.show(4, card("7", 90, 120))
        assert f.here == ["7"]
        f.show(5)
        assert f.here == []
    assert f.got == ["7", "7"]


def test_a_card_dealt_straight_from_under_the_resting_hand():
    f = Film(GREEN).show(4, hands=over(90, 120)).show(4, card("7", 90, 120)).show(5)
    assert f.got == ["7"] and f.here == []


@TABLES
@pytest.mark.parametrize("light", [-20, 20, 25])
def test_light_that_jumps_while_a_card_lies_there(table, light):
    f = Film(**table).show(3).show(3, card("6", 90, 120))
    f.light = light
    f.show(8, card("6", 90, 120))
    assert f.got == f.here == ["6"]
    f.show(5)
    assert f.here == []
    f.show(4, card("6", 90, 120))
    assert f.got == ["6", "6"]


@TABLES
@pytest.mark.parametrize("light", [-20, 20, 25])
def test_light_that_jumps_at_the_moment_a_card_is_taken(table, light):
    f = Film(**table).show(3).show(3, card("6", 90, 120))
    f.light = light
    f.show(5)
    assert f.here == [] and f.got == ["6"]


@TABLES
@pytest.mark.parametrize("light", [-20, 20])
def test_light_that_jumps_while_a_hand_hides_the_card(table, light):
    f = Film(**table).show(3).show(3, card("6", 90, 120))
    f.show(1, card("6", 90, 120), hands=over(90, 120))
    f.light = light
    f.show(2.5, card("6", 90, 120), hands=over(90, 120))
    assert f.here == ["6"]
    f.show(5, card("6", 90, 120))
    assert f.got == f.here == ["6"]


@TABLES
@pytest.mark.parametrize("light", [-20, 20])
def test_light_alone_never_makes_a_card_or_hides_the_table(table, light):
    f = Film(**table).show(3)
    for f.light in (light, 0, light):
        f.show(3)
    assert f.got == [] and f.zone.is_bare(90, 120)


@TABLES
@pytest.mark.parametrize("seconds", [1, 3, 4.5])
def test_a_still_hand_over_the_only_card(table, seconds):
    f = Film(**table).show(3).show(3, card("Q", 90, 120))
    f.show(seconds, card("Q", 90, 120), hands=over(90, 120))
    assert f.here == ["Q"]
    f.show(6, card("Q", 90, 120))
    assert f.got == f.here == ["Q"]


@pytest.mark.parametrize("seconds", [3, 6, 10])
def test_a_still_hand_over_one_card_of_two(seconds):
    two = card("Q", 90, 120), card("4", 250, 120)
    f = Film(GREEN).show(3).show(3, *two).show(seconds, *two, hands=over(90, 120)).show(6, *two)
    assert sorted(f.got) == f.here == ["4", "Q"]


@TABLES
@pytest.mark.parametrize("dx,dy", [(0, 4), (20, 18), (30, 0)])
def test_a_card_under_another_card(table, dx, dy):
    under, top = card("3", 90, 110), card("J", 90 + dx, 110 + dy)
    top.up = under.up
    f = Film(**table).show(3).show(3, under)
    f.show(8, under, top, missed=(under,))
    f.show(5, under, top)
    f.show(5, under)
    if dy == 4:                                 # squarely on top of it, that is a different matter from being fanned
        assert f.got.count("3") == 1
    else:
        assert f.got == ["3", "J"]
    f.show(5)
    assert f.here == []


def test_a_long_fanned_hand_is_counted_once():
    cards = [card(r, 60 + 24 * i, 90 + 14 * i) for i, r in enumerate("A23A4")]
    f = Film(GREEN, printed=True).show(3)
    for n in range(1, 6):
        f.show(3, *cards[:n])
    f.show(10, *cards)
    assert f.got == list("A23A4")
    f.show(5)
    assert f.here == []


def test_one_card_of_two_is_taken():
    two = card("Q", 90, 120), card("4", 250, 120)
    f = Film(GREEN).show(3).show(3, *two).show(5, two[0])
    assert f.here == ["Q"]
    f.show(4, two[0], card("4", 246, 126))              # nobody lays a new card exactly where the old one was
    assert sorted(f.got) == ["4", "4", "Q"]


def test_forget_starts_afresh():
    f = Film(GREEN).show(3).show(3, card("K", 90, 120))
    f.zone.forget()
    assert f.here == [] and f.zone.empty is None
    f.felt = (30, 25, 90)                       # another table, as after a cut in the film
    f.show(3).show(4, card("K", 90, 120))
    assert f.got == ["K", "K"] and f.here == ["K"]
    f.show(5)
    assert f.here == []


def test_forget_with_the_cards_still_there_reads_them_again():
    f = Film(GREEN).show(3).show(3, card("K", 90, 120))
    f.zone.forget()
    f.show(4, card("K", 90, 120)).show(5)
    assert f.got == ["K", "K"] and f.here == []


def test_a_dealer_may_turn_the_hole_card_with_the_first():
    f = Film(GREEN, away=PEEKED).show(3).show(3, card("A", 100, 120)).show(2).show(5, card("K", 200, 120), card("A", 110, 125))
    assert sorted(f.got) == f.here == ["A", "K"]


# ---- which tracker, and who owns a card where zones overlap

def bare_layout(dealer=L.Zone(80, 0, 450, 112), spots=None, bets=None, markers=None):
    return L.Layout("t", 700, 420, 10, markers or {}, dealer, spots or {1: L.Zone(400, 40, 250, 300)}, bets or {})


class Blobs:
    """Finds the white cards CameraRun is shown. The rank comes from how grey the card's middle is."""

    def read_chips(self, picture, place=None):
        return []

    def read_cards(self, picture, place=None):
        import cv2
        white = (picture.min(2) > 150).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(white)
        out = []
        for x, y, w, h, area in stats[1:]:
            cut = y + h == picture.shape[0] and 80 < h < 134           # the lower end lies outside the picture
            if abs(w - 100) < 6 and (cut or abs(h - 140) < 6):
                shade = int(picture[y + h // 2, x + w // 2].mean())
                c = card(RANKS[min((shade - 155) // 7, 12)], (x + w / 2) / PX_MM, (y + 70) / PX_MM)
                out.append(replace(c, corners=1, points=c.points[:1]) if cut else c)
        return out


def table_picture(cards, size=(700, 420)):
    im = np.empty((int(size[1] * PX_MM), int(size[0] * PX_MM), 3), np.uint8)
    im[:] = GREEN
    for rank, x, y in cards:
        u, v = int(x * PX_MM), int(y * PX_MM)
        im[max(v - 70, 0):v + 70, u - 50:u + 50] = 155 + 7 * RANKS.index(rank) + 3
    return im


def watch(layout, scenes):
    size = layout.width, layout.height
    frames, t = [], 0.0
    for seconds, cards in scenes:
        im = table_picture(cards, size)
        for _ in range(round(seconds * FPS)):
            frames.append((t, im))
            t += 1 / FPS
    s = PX_MM
    view = FixedView(layout, [(0, 0), (size[0] * s, 0), (size[0] * s, size[1] * s), (0, size[1] * s)])
    run = CameraRun(frames, layout, reader=Blobs(), finder=view)
    return run, [e for step in run.steps() for e in step.events]


def dealt(events):
    return sorted((str(e["to"]), max(e["probs"], key=e["probs"].get)) for e in events if e["type"] == "card")


def test_only_a_layout_without_markers_gets_the_new_tracker():
    for make in L.PRESETS.values():
        assert {type(z) for z in CameraRun([], make(), reader=object()).zones.values()} == {ZoneTracker}
    lay = bare_layout()
    run = CameraRun([], lay, reader=object(), finder=FixedView(lay, [(0, 0), (700, 0), (700, 420), (0, 420)]))
    assert {type(z) for z in run.zones.values()} == {FixedZone}
    assert run.zones["dealer"].away == PEEKED


def test_a_game_seen_from_a_fixed_camera():
    lay = bare_layout()
    first = [("9", 600, 240), ("6", 150, 55)]
    _, events = watch(lay, [(3, []), (3, first), (3, [*first, ("7", 460, 240)]), (3, [*first, ("7", 460, 240), ("T", 260, 55)]), (4, [])] * 2)
    assert dealt(events) == sorted([("1", "9"), ("1", "7"), ("dealer", "6"), ("dealer", "T")] * 2)
    assert [e["type"] for e in events].count("round_end") == 2


def test_a_card_where_two_zones_overlap_is_dealt_once():
    lay = bare_layout()
    first = [("9", 600, 200), ("6", 150, 55)]
    _, events = watch(lay, [(3, []), (3, first), (4, [*first, ("3", 500, 80)]), (3, [])])
    assert dealt(events) == [("1", "3"), ("1", "9"), ("dealer", "6")]


@pytest.mark.parametrize("near", ["dealer", 1])
def test_every_place_has_exactly_one_owner(near):
    """Each zone reports cards up to 6 mm outside itself, so that rim counts as overlap too."""
    run = CameraRun([], bare_layout(), reader=object())
    spots = {"dealer": (300, 50), 1: (560, 200)}
    for to, at in spots.items():
        run.zones[to].tracks = [SimpleNamespace(x=at[0], y=at[1], reported=True)] if to == near else []
    wrong = []
    for x in range(380, 545, 3):
        for y in range(20, 125, 3):
            c = SimpleNamespace(x=x, y=y)
            seen = [to for to, z in run.zones.items() if z.zone.contains(x, y, 6)]
            owners = [to for to in seen if run._owner(c, to) == to]
            if seen and len(owners) != 1:
                wrong.append((x, y, owners))
    assert not wrong, f"{len(wrong)} places, such as {wrong[:4]}"


def test_a_card_on_the_rim_of_a_zone_is_dealt_once():
    lay = bare_layout()
    first = [("9", 600, 240), ("6", 150, 55), ("5", 345, 55)]        # the next card lies 3 mm below the dealer's zone, beside the 5
    _, events = watch(lay, [(3, []), (3, first), (4, [*first, ("3", 420, 115)]), (3, [])])
    assert [r for _, r in dealt(events)].count("3") == 1


# ---- the deck's measure

def reader():
    r = object.__new__(TableReader)
    r.arm, r.arms, r.guesses, r.by_rank = (25.0, 31.0), deque(maxlen=300), deque(maxlen=200), [deque(maxlen=60) for _ in RANKS]
    return r


def ends(rank="8", ax=22.0, ay=27.0, x=100.0, y=100.0):
    """The two opposite corners of one card, as the reader lists them."""
    return [(x - ax, y - ay, x, y, 0.0, probs(rank), .9, True), (x + ax, y + ay, x, y, 180.0, probs(rank), .9, True)]


def test_four_sightings_measure_the_deck():
    r = reader()
    for n in range(1, 7):
        r._measure(ends())
        assert r.arm == pytest.approx((22, 27) if n >= 4 else (25, 31)), n


def test_one_bad_sighting_of_four_does_not_count():
    r = reader()
    for ax in (22, 22, 27, 22):
        r._measure(ends(ax=ax))
    assert r.arm == pytest.approx((22, 27))


def test_corners_of_two_cards_do_not_measure_the_deck():
    r = reader()
    for _ in range(6):
        a, b = ends("8"), ends("9")
        r._measure([a[0], b[1]])
    assert not r.arms and r.arm == (25.0, 31.0)


@pytest.mark.parametrize("dx,dy", [(-55, 22), (-48, 30), (52, 18)])
def test_a_hand_slid_aside_whole_is_not_dealt_again(dx, dy):
    """The upper card ends up over the place where the lower one lay, so that place never shows as bare table."""
    x = 100 if dx > 0 else 160
    pair = lambda a, b: (card("3", x + a, 120 + b), card("9", x - dx + 6 + a, 120 - dy - 9 + b))  # noqa: E731
    f = Film().show(3).show(3, *pair(0, 0)).show(.8, hands=over(x, 110)).show(6, *pair(dx, dy))
    assert sorted(f.got) == sorted(f.here) == ["3", "9"]


def test_an_equal_card_dealt_beside_a_covered_one_is_new():
    f = Film().show(3).show(3, card("3", 100, 120)).show(2, card("3", 100, 120), card("9", 106, 129))
    f.show(5, card("3", 100, 120), card("9", 106, 129), card("3", 150, 100))
    assert sorted(f.got) == ["3", "3", "9"]
