"""Tests for bets.py on a drawn table. Nothing here comes from real footage."""
import cv2
import numpy as np
import pytest

from countwatch.camera import bets as B
from countwatch.camera.pile import Drawn

W, H, F = 1280, 720, 1300.0
COLOURS = {5: ((40, 40, 205), (225, 225, 225)), 25: ((70, 140, 30), (60, 215, 240)), 100: ((35, 30, 30), (40, 190, 235))}


def camera(tilt=52.0, away=760.0):
    """3x4 projection of a camera `away` mm from the middle spot, looking down by `tilt` degrees. Table y runs towards it."""
    a = np.deg2rad(tilt)
    look = np.array([0, -np.cos(a), -np.sin(a)])
    right, down = np.array([1.0, 0, 0]), np.cross(look, np.array([1.0, 0, 0]))
    down = down if down[2] < 0 else -down
    R = np.stack([right, down, look])
    eye = np.array([300.0, 200.0, 0]) - look * away
    return np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]]) @ np.c_[R, -R @ eye]


def px(P, p):
    q = np.c_[np.atleast_2d(p), np.ones(len(np.atleast_2d(p)))] @ P.T
    return q[:, :2] / q[:, 2:]


def chip(im, P, x, y, z, value, turn):
    """Paints one chip lying with its foot z mm above the table."""
    base, spot = COLOURS[value]
    t = np.linspace(0, 2 * np.pi, 73)
    ring = lambda r, h: np.c_[x + r * np.cos(t), y + r * np.sin(t), np.full(73, h)]
    lo, hi = px(P, ring(B.CHIP / 2, z)), px(P, ring(B.CHIP / 2, z + B.THICK))
    for k in range(72):
        if np.sin(t[k]) > -.2:
            c = np.array(spot if (k * 5 + turn) % 60 < 22 else base) * (.62 + .25 * np.sin(t[k]))
            cv2.fillConvexPoly(im, np.int32(np.round(np.array([hi[k], hi[k + 1], lo[k + 1], lo[k]]) * 16)), c.tolist(), cv2.LINE_AA, 4)
    cv2.polylines(im, [np.int32(lo[1:36] * 16)], False, (np.array(base) * .3).tolist(), 1, cv2.LINE_AA, 4)
    face(im, lambda r, a, b: px(P, np.c_[x + r * np.cos(np.linspace(a, b, 40)), y + r * np.sin(np.linspace(a, b, 40)), np.full(40, z + B.THICK)]), value, turn)


def face(im, arc, value, turn):
    base, spot = COLOURS[value]
    fill = lambda p, c: cv2.fillPoly(im, [np.int32(np.round(p * 16))], c, cv2.LINE_AA, 4)
    fill(arc(B.CHIP / 2, 0, 2 * np.pi), base)
    for k in range(6):
        a = np.deg2rad(60 * k - turn)
        fill(np.r_[arc(B.CHIP / 2, a, a + np.deg2rad(22)), arc(B.CHIP / 2 * .75, a + np.deg2rad(22), a)], spot)
    fill(arc(B.CHIP / 2 * .62, 0, 2 * np.pi), (240, 240, 240))


def flat(value):
    im = np.zeros((244, 244, 3), np.uint8)
    face(im, lambda r, a, b: np.c_[122 + r * B.PX * 4 * np.cos(np.linspace(a, b, 40)), 122 + r * B.PX * 4 * np.sin(np.linspace(a, b, 40))], value, 10)
    return cv2.resize(im, (61, 61), interpolation=cv2.INTER_AREA)


def table(P, piles, seed=0, cloth=(45, 60, 25)):
    """piles: (x, y, values bottom to top), and optionally mm that each chip lies off the pile's foot."""
    r = np.random.default_rng(seed)
    im = np.full((H, W, 3), cloth, np.uint8)
    t = np.linspace(0, 2 * np.pi, 80)
    cv2.polylines(im, [np.int32(px(P, np.c_[300 + 50 * np.cos(t), 200 + 50 * np.sin(t), 0 * t]))], True, (200, 200, 200), 2, cv2.LINE_AA)
    for x, y, chips, *slid in sorted(piles, key=lambda p: p[1]):
        for k, v in enumerate(chips):
            dx, dy = slid[0][k] if slid else (0, 0)
            chip(im, P, x + dx + r.normal(0, .4), y + dy + r.normal(0, .4), k * B.THICK, v, int(r.integers(60)))
    im = cv2.GaussianBlur(im, (0, 0), .7)
    return np.clip(im + r.normal(0, 2, im.shape), 0, 255).astype(np.uint8)


def scene(away):
    P = camera(away=away)
    view = B.View(px(P, [(0, 0, 0), (600, 0, 0), (600, 400, 0), (0, 400, 0)]), (600, 400), (W, H))
    c, a, b = px(P, [(300, 200, 0), (350, 200, 0), (300, 250, 0)])
    return P, view, {1: B.Spot(*c, a[0] - c[0], b[1] - c[1])}, [B.Face(v, flat(v)) for v in COLOURS]


@pytest.fixture(scope="module")
def setup():
    return scene(760)                                   # a chip is 67 px wide


@pytest.fixture(scope="module")
def close():
    return scene(600)                                   # 85 px, as on a film from above the table


def play(setup, scenes, fps=8, trust=None):
    """scenes: (seconds, piles). Returns the reader after the last one, and the time."""
    P, view, spots, faces = setup
    r, t = B.BetReader(spots, view, faces, trust=trust), 0.0
    for n, (seconds, piles) in enumerate(scenes):
        im = table(P, piles, n)
        for _ in range(int(seconds * fps)):
            r.see(t, im)
            t += 1 / fps
    for zone in r.circles.values():
        assert all(q.piles is not None for q in zone.states)        # waits for the readings on the side
    return r, t


def test_view_finds_the_camera(setup):
    P, view, *_ = setup
    p = [(100, 50, 0), (300, 200, 40), (550, 380, 12)]
    assert np.abs(view.pixel(p) - px(P, p)).max() < .1
    assert np.allclose(view.table(view.pixel((123, 77, 9))[0], 9), (123, 77, 9), atol=1e-6)


def test_view_refuses_impossible_corners():
    with pytest.raises(ValueError):
        B.View([(0, 0), (100, 0), (100, 100), (0, 100)], (600, 400))


@pytest.mark.parametrize("chips", [[5], [5, 5], [25, 25], [100], [100, 100, 100], [25] * 5,
                                   *(pytest.param(c, marks=pytest.mark.xfail(reason="without the bare felt, a dark chip in the shade under others is often misread"))
                                     for c in ([100, 25, 25], [100, 100, 25, 25]))])
def test_stack(setup, chips):
    r, t = play(setup, [(1, []), (1.5, [(300, 195, chips)])])
    b = r.bets(t)[1]
    assert (b.amount, b.chips, b.how) == (sum(chips), chips, "stack")


def proven():
    """What a reader has learned where the drawings always agreed with the networks."""
    trust = B.Trust()
    trust.odds[:] = np.log(np.outer((1, .5), [1, 1, .1, 1e-3, 1e-3, 1e-3, 1e-3]))
    trust.mapped = np.log([1, 1, .1, 1e-3, 1e-3, 1e-3])
    return trust


SEEN_EMPTY = [(1, []), (1, [(300, 195, [5])]), (1, [])]         # the circle was seen without chips, twice


@pytest.mark.parametrize("chips, slid", [
    ([100, 25, 25], None), ([100, 100, 25, 25], None), ([100, 100, 100, 100], None), ([100] * 5, None), ([25, 25], None), ([5, 5], None),
    ([100, 100], [(0, 0), (0, -5)]),                    # the lower chip slid towards the camera: no more than two
    ([5, 5], [(8, 0), (0, 0)]),
    ([100, 25, 25], [(6, -4), (0, 0), (0, 0)]),         # and one that slid away still counts
    pytest.param([100, 100], [(0, 0), (0, -8)], marks=pytest.mark.xfail(reason="a chip that slid far is often read as two")),
])
def test_pile_with_the_bare_felt_known(close, chips, slid):
    r, t = play(close, [*SEEN_EMPTY, (1.5, [(300, 195, chips, slid) if slid else (300, 195, chips)])], trust=proven())
    b = r.bets(t)[1]
    assert (b.amount, b.chips) == (sum(chips), chips) and b.confidence > .5


@pytest.mark.parametrize("chips, slid", [([5, 5], [(0, 0), (13, 0)]), ([25, 25], [(0, 0), (-12, -5)]), ([100, 100], [(0, 0), (-12, 6)])])
def test_a_chip_that_slid_far_is_one_chip(close, chips, slid):
    r, t = play(close, [*SEEN_EMPTY, (1.5, [(300, 195, chips, slid)])])
    assert r.circles[1].states[-1].piles[0].chips == chips


def test_a_card_behind_the_bet_is_no_chip_that_slid(close):
    P, view, spots, faces = close
    r, t = play(close, SEEN_EMPTY)
    im = table(P, [], 4)
    card = px(P, [(270, 90, 0), (333, 90, 0), (333, 178, 0), (270, 178, 0)])
    cv2.fillConvexPoly(im, np.int32(card), (240, 240, 240), cv2.LINE_AA)
    for y in range(100, 175, 14):
        cv2.circle(im, [int(q) for q in px(P, (300, y, 0))[0]], 9, (40, 40, 205), -1, cv2.LINE_AA)
    turns = np.random.default_rng(1)
    for k in range(3):
        chip(im, P, 300, 195, k * B.THICK, 100, int(turns.integers(60)))
    for k in range(12):
        r.see(t + k / 8, im)
    assert r.circles[1].states[-1].piles[0].chips == [100] * 3


@pytest.mark.parametrize("x, y", [(290, 180), (320, 170), (280, 210)])
@pytest.mark.parametrize("chips", [[25], [5, 5], [100, 100, 100]])
def test_chips_that_lie_on_a_card(close, x, y, chips):
    P, view, spots, faces = close
    r, t = play(close, SEEN_EMPTY)
    im = table(P, [], 4)
    corners = [(x - 31, y - 44, 0), (x + 31, y - 44, 0), (x + 31, y + 44, 0), (x - 31, y + 44, 0)]
    cv2.fillConvexPoly(im, np.int32(px(P, corners)), (235, 235, 235), cv2.LINE_AA)
    turns = np.random.default_rng(1)
    for k, v in enumerate(chips):
        chip(im, P, 300, 195, k * B.THICK, v, int(turns.integers(60)))
    for k in range(12):
        r.see(t + k / 8, im)
    assert r.circles[1].states[-1].piles[0].chips == chips


def drawn(*piles):
    return [Drawn(cost, chips, []) for cost, chips in piles]


def counts(n, sure=.9):
    p = np.full(12, (1 - sure) / 11)
    p[n - 1] = sure
    return [p, p]


def by_themselves(value=25.0, most=5):
    """The piles that the networks see without any drawing."""
    return drawn(*((0, [value] * n) for n in range(1, most + 1)))


def test_drawings_must_earn_trust():
    clear = drawn((0, [25.0] * 3), (600, [25.0] * 2), (900, [25.0] * 4)) + by_themselves()
    new, agreed, contradicted = B.Trust(), B.Trust(), B.Trust()
    for k in range(12):                                 # twelve bets
        agreed.weigh(clear, counts(3), 5)
        contradicted.weigh(clear, counts(2 if k % 2 else 4), 5)
    vague = [np.full(12, 1 / 12)] * 2                   # the networks can't tell, so all hangs on the drawing
    sure = [p[[len(d.chips) == 3 for d in clear]].sum() * known for p, known in (q.weigh(clear, vague, 5, False) for q in (new, agreed, contradicted))]
    assert sure[1] > .65 > .5 > sure[0] > sure[2]


def test_a_pile_that_lies_there_for_long_teaches_once():
    trust = B.Trust()
    assert trust.new((100, 100), counts(3)) and not trust.new((101, 100), counts(3))
    assert trust.new((101, 100), counts(2)) and trust.new((150, 100), counts(3))
    odds = trust.odds.copy()
    trust.weigh(drawn((0, [25.0] * 3), (600, [25.0] * 2)) + by_themselves(), counts(3), 5, learn=False)
    assert np.array_equal(trust.odds, odds)


def test_drawings_must_earn_trust_where_the_map_is_right():
    clear = drawn((0, [25.0] * 3), (600, [25.0] * 2), (900, [25.0] * 4))
    new, agreed, contradicted = B.Trust(), B.Trust(), B.Trust()
    for k in range(12):                                 # twelve bets at other places, or lying differently
        agreed.weigh_mapped(clear, counts(3), (100 * k, 0))
        contradicted.weigh_mapped(clear, counts(2 if k % 2 else 4), (100 * k, 0))
    vague = [np.full(12, 1 / 12)] * 2
    odds = agreed.mapped
    agreed.weigh_mapped(clear, counts(3), (1101, 0))    # one that lies there for long teaches once
    assert agreed.mapped is odds
    sure = [p.max() * known for p, known in (q.weigh_mapped(clear, vague, (-100, 0)) for q in (new, agreed, contradicted))]
    assert sure[1] > .85 > .7 > sure[0] > sure[2]


def test_a_network_that_sees_two_chips_in_every_single_one_is_heeded_less():
    one, two = counts(1)[0], counts(2, .8)[0]
    trust = B.Trust()
    before = trust.count([one, two], learn=False)[0]
    for _ in range(8):
        trust.count([one, two])
    assert trust.count([one, two], learn=False)[0] > max(before, .7) and trust.sees([one, two]) is not B.Trust().sees([one, two])


def test_what_was_learned_about_the_picture_goes_when_the_camera_moves(setup, close):
    trust = B.Trust()
    trust.start(setup[1])
    trust.sizes += [1.1] * 5
    trust.lean = 60.0, 0.0
    trust.odds += 1
    trust.start(setup[1])
    assert len(trust.sizes) == 5
    trust.start(close[1])
    assert not trust.sizes and trust.lean == (0, 0) and trust.odds.max() == 1


# A camera that looks down steeply, and a map whose mm are too large, so that every chip looks wider than expected.
STEEP = 66.0


def steep(wrong):
    P = camera(STEEP, 640)
    view = B.View(px(P, [(0, 0, 0), (600, 0, 0), (600, 400, 0), (0, 400, 0)]), (600, 400), (W, H)).scaled(wrong)
    view.corrected = False
    c, a, b = px(P, [(300, 200, 0), (350, 200, 0), (300, 250, 0)])
    faces = [B.Face(v, B.cut_face(table(P, [(200, 195, [v])], 90 + v), view, px(P, (200, 195, B.THICK))[0])) for v in COLOURS]
    return P, view, {1: B.Spot(*c, a[0] - c[0], b[1] - c[1])}, faces


SINGLES = [(1, []), *((1, piles) for k in range(3) for piles in ([(296 + 3 * k, 193 + 2 * k, [(5, 25, 100)[k]])], []))]


@pytest.mark.parametrize("wrong", [1.0, 1 / 1.07, 1.07])
@pytest.mark.parametrize("chips", [[5], [100], [25, 25], [100, 25], [5, 5, 5], [100, 100, 100]])
def test_pile_seen_steeply_with_a_map_of_the_wrong_size(wrong, chips):
    r, t = play(steep(wrong), [*SINGLES, (1.5, [(300, 195, chips)])])
    assert r.circles[1].states[-1].piles[0].chips == chips
    assert abs(r.circles[1].reader.size / wrong - 1) < .03


@pytest.mark.parametrize("wrong", [1.0, 1.08])
def test_a_pile_is_read_before_the_empty_circle_is_known(wrong):
    P, view, spots, faces = steep(wrong)
    trust = B.Trust()
    trust.start(view)
    trust.sizes += [wrong] * 6
    reader = B.PileReader(view, faces, trust=trust)
    assert trust.wrong is (wrong != 1)
    pile, = reader.read(table(P, [(300, 195, [25, 25])], 3), spots[1], reader.region(spots[1]))
    assert pile.chips[-1] == 25 and pile.known == B.ALONE[trust.wrong]


def test_a_box_printed_on_the_cloth_is_no_chip(close):
    P, view, spots, faces = close
    reader = B.PileReader(view, faces)
    im = table(P, [], 3)
    cv2.polylines(im, [np.int32(px(P, [(250, 150, 0), (350, 150, 0), (350, 250, 0), (250, 250, 0)]))], True, (235, 235, 235), 9, cv2.LINE_AA)
    assert reader.read(im, spots[1], reader.region(spots[1])) == []


@pytest.mark.parametrize("bare", [True, False])
@pytest.mark.parametrize("chips", [[25], [25, 25], [100, 25]])
def test_chips_on_a_cloth_of_their_own_colour_are_found(close, chips, bare):
    P, view, spots, faces = close
    reader = B.PileReader(view, faces)
    for dark in (.88, .92):                             # the cloth is a little darker than the chip
        cloth = tuple(q * dark for q in COLOURS[25][0])
        felt = (table(P, [], 4, cloth), (0, 0)) if bare else None
        found = reader.read(table(P, [(300, 195, chips)], 3, cloth), spots[1], reader.region(spots[1]), "bet", lambda: felt)
        assert [p.chips[-1] for p in found] == [25]
        assert reader.read(table(P, [], 4, cloth), spots[1], reader.region(spots[1])) == []


@pytest.mark.parametrize("size", [.91, 1.0, 1.09])
def test_such_a_chip_is_found_where_sizes_are_known_already(size):
    """The middle and the size of a chip on such a cloth are measured less exactly than those of the chips before it."""
    P, view, spots, faces = steep(size)
    trust = B.Trust()
    trust.start(view)
    trust.sizes += [1.0] * 6
    reader = B.PileReader(view, faces, trust=trust)
    cloth = tuple(q * .9 for q in COLOURS[25][0])
    assert len(reader.found(table(P, [(300, 195, [25])], 3, cloth), spots[1], reader.region(spots[1]), "bet", lambda: None)) == 1


@pytest.mark.parametrize("behind", ["card", "ring"])
@pytest.mark.parametrize("chips", [[25], [100, 25]])
def test_a_pile_whose_far_edge_is_hidden_is_found(close, chips, behind):
    P, view, spots, faces = close
    im = table(P, [(300, 195, chips)], 3)
    alone = table(P, [], 4)
    # A white card lies against the pile, or the printed circle has the colour of the chip.
    where = [(x, y, 0) for x, y in ((270, 85), (335, 85), (335, 173), (270, 173))] if behind == "card" else [(300 + 34 * np.cos(a), 200 + 34 * np.sin(a), 0) for a in np.linspace(0, 6.2, 50)]
    colour = (240, 240, 240) if behind == "card" else COLOURS[25][0]
    mask = cv2.fillPoly(np.zeros(im.shape[:2], np.uint8), [np.int32(px(P, where))], 1) > 0
    chip = np.abs(im.astype(int) - table(P, [], 3)).max(2) > 12
    im[mask & ~chip], alone[mask] = colour, colour
    reader = B.PileReader(view, faces)
    assert [p.chips[-1] for p in reader.read(im, spots[1], reader.region(spots[1]))] == [25]
    assert reader.read(alone, spots[1], reader.region(spots[1])) == []


def test_sizes_that_swing_leave_the_view_as_the_map_gives_it(close):
    _, view, _, faces = close
    trust = B.Trust()
    reader = B.PileReader(view, faces, trust=trust)

    def measured(size):
        trust.sizes.clear()
        trust.sizes.extend([size] * B.SIZES)
        reader.resize()
        return reader.size

    for size in (1.04, 1.0, .96, 1.035):                # as chips measure on a map that is right
        assert measured(size) == 1 and np.array_equal(reader.view.P, view.P)
    assert measured(1.07) == 1.07
    trust.lean, trust.seen = (0.0, -90.0), 4            # as `look_up` leaves them
    reader.view = reader.standing(trust.lean)
    assert measured(1.035) == 1.035                       # a map found wrong isn't right again that soon
    assert trust.lean == (0, -90)
    assert measured(1.01) == 1
    assert np.array_equal(reader.view.P, view.P) and trust.lean == (0, 0) and not trust.piles and not reader.view.corrected
    trust.lean = 0.0, -90.0                             # nor does a new reader at this table bring it back
    assert np.array_equal(B.PileReader(view, faces, trust=trust).view.P, view.P)


def test_nothing_is_compiled_at_the_first_bet(close):
    from numba.core import event
    _, view, spots, faces = close
    B.BetReader(spots, view, faces)
    with event.install_recorder("numba:compile") as compiled:
        play(close, [*SEEN_EMPTY, (1, [(300, 195, [25, 25])])])
    assert not compiled.buffer


@pytest.mark.parametrize("n", range(1, 10))
def test_quick_median(n):
    a = np.random.default_rng(n).integers(0, 256, (n, 20, 30, 3)).astype(np.uint8)
    assert (B.median(a) == np.median(a, 0).astype(np.uint8)).all()


def test_an_unchanged_pile_is_read_once(close, monkeypatch):
    P, view, spots, faces = close
    r, t = play(close, [*SEEN_EMPTY, (1.5, [(300, 195, [25, 25])])])
    zone = r.circles[1]
    monkeypatch.setattr(zone.reader, "read", lambda *a: pytest.fail("read again"))
    before = zone.states[-1].piles
    pile, hand = table(P, [(300, 195, [25, 25])], 3), np.full((H, W, 3), 150, np.uint8)
    for k, im in enumerate([hand] + [pile] * 12):       # a hand passes over it
        r.see(t + k / 8, im)
    assert len(zone.states) > 1 and zone.states[-1].piles == before


def test_a_hand_seen_once_does_not_become_the_felt(setup):
    r, _ = play(setup, [(1, [])])
    zone = r.circles[1]
    bare = zone.empty[0]
    assert zone.felt is None                            # one picture is not enough
    zone.empty.extend([bare, np.full_like(bare, 200), bare])
    r2, _ = play(setup, SEEN_EMPTY)
    assert np.abs(np.median(np.stack(zone.empty), 0) - r2.circles[1].felt.astype(float)).mean() < 5


def test_a_stack_that_never_leaves_is_not_the_empty_circle(close):
    lies = 300, 195, [5] * 6
    r, t = play(close, [(1, [lies]), *((1, [lies, (300, 110 - 5 * k, [25])]) for k in range(4))])
    assert r.circles[1].felt is None and not r.circles[1].empty


def test_a_stack_taken_for_the_empty_circle_is_found_out(close, monkeypatch):
    P, view, spots, faces = close
    r, t = B.BetReader(spots, view, faces), 0.0
    zone, sees, looks = r.circles[1], r.circles[1].reader.chips, []

    def chips(*a):                                      # the first two times, it isn't recognised
        looks.extend(a[3:4] if a[3] == "bet" else ())
        return sees(*a) if len(looks) > 2 else []

    monkeypatch.setattr(zone.reader, "chips", chips)
    known = []
    for n in range(4):
        for k in range(12):                             # a hand passes over it each time
            r.see(t, table(P, [(300, 195, [5] * 3)]) if k else np.full((H, W, 3), 150, np.uint8))
            t += 1 / 8
        zone.learning.result()
        known.append(zone.felt is not None)
    assert known == [False, True, False, False] and not zone.empty
    assert r.bets(t)[1].chips == [5] * 3


def test_a_wrong_picture_of_the_empty_circle_goes_and_the_right_ones_stay(close):
    r, t = play(close, SEEN_EMPTY)
    zone, (P, *_) = r.circles[1], close
    (x0, y0), (x1, y1) = zone.low, zone.high
    zone.empty.append(table(P, [(300, 195, [100])], 3)[y0:y1, x0:x1].copy())
    before = len(zone.empty)
    shape, crop = (H, W, 3), table(P, [(300, 195, [100])], 3)[y0:y1, x0:x1]
    zone._learn(shape, [crop] * 5)
    assert len(zone.empty) == before - 1 and zone.felt is not None


def test_what_only_faintly_looks_like_a_chip_is_not_the_empty_circle(close, monkeypatch):
    monkeypatch.setattr(B, "FAR", 0.0)                  # so nothing is a chip for sure
    r, _ = play(close, [(1, []), (1, [(300, 195, [100])]), (1, [])])
    assert len(r.circles[1].empty) == 2


def test_chips_side_by_side(setup):
    r, t = play(setup, [(1, []), (1.5, [(262, 165, [100]), (305, 160, [25]), (342, 168, [25])])])
    b = r.bets(t)[1]
    assert (b.amount, b.how) == (150, "flat")
    x, y, w, h = b.box
    assert w > 2 * h > 0


def test_own_chips_are_no_bet(setup):
    own = [(260, 275, [5] * 6), (305, 280, [25] * 4)]
    r, t = play(setup, [(1.5, own)])
    assert r.bets(t) == {}
    r, t = play(setup, [(1, own), (1.5, own + [(300, 190, [25, 25])])])
    assert r.bets(t)[1].amount == 50


def test_winnings_after_the_first_card_do_not_change_the_bet(setup):
    r, _ = play(setup, [(1, []), (5, [(300, 195, [25, 25])]), (4, [(300, 195, [25, 25]), (255, 195, [25, 25])])])
    assert r.bets(3.0)[1].amount == 50
    now = r.now(1)         # two piles, each with its own doubt: the total may be unread, but not wrong
    assert now.amount in (100, None) and now.low <= 100 <= now.high and sum(now.chips) == 100


def test_last_bet_is_forgotten_when_taken(setup):
    r, t = play(setup, [(2, [(300, 195, [25, 25])]), (2, [])])
    assert r.bets(t) == {} and r.now(1) is None


def test_doubtful_count_is_unread(setup):
    P, view, spots, faces = setup
    r = B.BetReader(spots, view, faces, lambda strip: np.r_[.4, .35, .25, np.zeros(9)])
    im = table(P, [(300, 195, [25, 25])])
    for k in range(10):
        r.see(k / 8, im)
    b = r.bets(1.3)[1]
    assert b.amount is None and b.low <= 50 <= b.high and b.guess in (25, 50, 75)      # what it most likely is, but only as a guess


def test_minimum_and_habit_settle_a_doubt_only(setup):
    P, view, spots, faces = setup
    pair, one = table(P, [(300, 195, [5, 5])]), np.r_[.6, .4, np.zeros(10)]
    for counts, minimum, want in ((one, 0, 5), (one, 10, 10), (np.r_[.97, .03, np.zeros(10)], 0, 5)):
        r = B.BetReader(spots, view, faces, lambda strip: counts, minimum=minimum)
        for k in range(10):
            r.see(k / 8, pair)
        assert r.bets(1.3)[1].amount == want
    said = [np.r_[.02, .98, np.zeros(10)]] * 1
    r = B.BetReader(spots, view, faces, lambda strip: said[-1])
    for n in range(4):
        for k in range(16):
            r.see(n * 10 + k / 8, pair if k > 7 else table(P, []))
        if n == 3:
            break
        r.bets(n * 10 + 2)
        said.append(one if n == 1 else said[-1])
    assert r.bets(32)[1].amount == 10                   # in doubt, so as in the rounds before
    r = B.BetReader(spots, view, faces, lambda strip: said[-1], habit=0)
    for k in range(10):
        r.see(k / 8, pair)
    assert r.bets(1.3)[1].amount == 5


def test_only_frames_already_given_are_used(setup):
    r, _ = play(setup, [(1.5, [(300, 195, [25, 25])])])
    first = r.bets(1.5)[1]
    P = setup[0]
    for k in range(12):
        r.see(5 + k / 8, table(P, [(300, 195, [100])], 9))
    assert r.bets(1.5)[1].amount == first.amount == 50
