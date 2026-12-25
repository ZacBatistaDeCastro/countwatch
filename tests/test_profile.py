"""What is kept about a table from one game to the next, on drawn tables."""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from test_bets import COLOURS, H, W, camera, chip, flat, px  # noqa: E402

from countwatch.camera import bets as B, layout as L, profile as F, run as run_module  # noqa: E402
from countwatch.camera.table import Look, Table  # noqa: E402

LAYOUT = L.Layout("t", 600, 400, 10, {}, L.Zone(150, 0, 300, 90), {1: L.Zone(150, 20, 300, 130)}, {1: L.Zone(250, 150, 100, 100)})
EDGE = [(0, 0, 0), (600, 0, 0), (600, 400, 0), (0, 400, 0)]
SPOT = np.array([300.0, 200.0])


def cloth(words=("BLACKJACK PAYS 3 TO 2", "Dealer must stand on 17"), seed=0):
    """The print of a table from straight above, 2 px per mm, with 300 mm more all round."""
    r = np.random.default_rng(seed)
    im = np.full((2000, 2400, 3), (45, 60, 25), np.uint8)
    for k in range(9):
        cv2.putText(im, words[k % 2], (int(r.integers(20, 500)), 160 + 220 * k), int(r.integers(0, 5)), 3.2, (200, 210, 215), 8, cv2.LINE_AA)
    cv2.circle(im, tuple(int(v) for v in 2 * SPOT + 600), 100, (45, 60, 25), -1)
    cv2.circle(im, tuple(int(v) for v in 2 * SPOT + 600), 100, (60, 60, 200), 8, cv2.LINE_AA)
    return im


CLOTH = cloth()


def picture(P, chips=(), seed=0, light=1.0, print_=CLOTH):
    r = np.random.default_rng(seed)
    im = cv2.warpPerspective(print_, P[:, [0, 1, 3]] @ np.array([[.5, 0, -300], [0, .5, -300], [0, 0, 1]]), (W, H), flags=cv2.INTER_AREA, borderValue=(20, 20, 20))
    for k, v in enumerate(chips):
        chip(im, P, *SPOT, k * B.THICK, v, int(r.integers(60)))
    im = cv2.GaussianBlur(im, (0, 0), .7) * light
    return np.clip(im + r.normal(0, 2, im.shape), 0, 255).astype(np.uint8)


def photos():
    t = Table()
    for v in COLOURS:
        t.add(v, "top", [Look(flat(v), np.full(6, 1 / 6))])
    return t


def reader(P, trust=None, corners=None):
    view = B.View(px(P, EDGE) if corners is None else corners, (600, 400), (W, H))
    c, a, b = view.pixel([(*SPOT, 0), (350, 200, 0), (300, 250, 0)])
    return B.BetReader({1: B.Spot(*c, a[0] - c[0], b[1] - c[1])}, view, B.faces_from_table(photos()), trust=trust), view


def watch(r, P, scenes, learner=None, t=0.0, **look):
    for n, (seconds, chips) in enumerate(scenes):
        im = picture(P, chips, n, **look)
        for _ in range(int(seconds * 8)):
            r.see(t, im)
            if learner:
                learner.see(t, im, cv2.getPerspectiveTransform(np.float32([p[:2] for p in EDGE]), np.float32(px(P, EDGE))), r)
            t += 1 / 8
    for z in (*r.circles.values(), *r.lines.values()):
        if z.learning:
            z.learning.result()
    return t


@pytest.fixture(scope="module")
def known(tmp_path_factory):
    """A profile learned from a short game, written to a file and read again."""
    P = camera(away=760)
    r, _ = reader(P)
    learner = F.Learner(LAYOUT, photos(), 3.45)
    watch(r, P, [(6, ()), (3, (5, 5)), (4, ()), (3, (25, 5, 5)), (4, ()), (3, (5,)), (4, ())], learner)
    r.circles[1].reader.trust.sizes.extend(np.linspace(.99, 1.01, 40))
    path = tmp_path_factory.mktemp("p") / "t.json"
    learner.profile().save(path)
    return F.load(path), r, path


def test_everything_comes_back_from_the_file(known):
    p, r, _ = known
    trust = r.circles[1].reader.trust
    assert p.layout.to_dict() == LAYOUT.to_dict() and p.stacked == 3.45 and set(p.chips.values) == {"5", "25", "100"}
    assert np.allclose(p.learned["odds"], trust.odds) and p.tops == dict(trust.top)
    assert p.widths and abs(np.median(p.widths) - np.median(trust.sizes)) < .01
    assert np.array_equal(p.empty["bet", 1][0], r.circles[1].felt)


def test_table_is_found_by_its_print(known):
    p, *_ = known
    for P, chips, light in ((camera(away=760), (5, 5, 5), 1.0), (camera(58, 700), (25,), .8)):
        assert np.abs(p.find(picture(P, chips, 3, light)) - px(P, EDGE)).max() < 4      # px, at corners far outside most of the print


def test_another_table_is_refused(known):
    p, *_ = known
    for other in (cloth(("VEGAS NIGHTS", "Insurance pays 2 to 1"), 5), np.full_like(CLOTH, 70)):
        with pytest.raises(ValueError, match="not the table"):
            p.find(picture(camera(), (), print_=other))


def test_a_bet_that_never_leaves_is_read_from_the_first_round(known):
    """Without a profile the empty circle is never seen here."""
    p, *_ = known
    P = camera(away=760)
    fresh, _ = reader(P)
    watch(fresh, P, [(4, (25, 25, 5))])
    assert fresh.circles[1].felt is None
    r, _ = reader(P, p.trust())
    assert p.fill(r, picture(P, (25, 25, 5))) >= 1
    t = watch(r, P, [(4, (25, 25, 5))])
    assert r.circles[1].felt is not None
    assert r.bets(t)[1].amount == 55


def test_empty_place_follows_the_camera_and_the_light(known):
    p, *_ = known
    P = camera(55, 720)
    corners = p.find(picture(P, (5, 5), 1, .8))
    r, _ = reader(P, p.trust(), corners)
    assert p.fill(r, picture(P, (5, 5), 1, .8)) >= 1
    zone = r.circles[1]
    (x0, y0), (x1, y1) = zone.low, zone.high
    truth = picture(P, (), 2, .8)[y0:y1, x0:x1].astype(int)
    assert np.percentile(np.abs(cv2.blur(zone.felt, (3, 3)).astype(int) - cv2.blur(truth.astype(np.uint8), (3, 3))).max(-1), 90) < 12


def test_a_changed_cloth_gives_no_empty_place(known):
    p, *_ = known
    P = camera(away=760)
    r, _ = reader(P, p.trust())
    assert p.fill(r, np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)) == 0
    assert r.circles[1].felt is None


def test_camera_place_is_kept_only_while_the_camera_stays(known):
    p, *_ = known
    here, there = (B.View(px(q, EDGE), (600, 400), (W, H)) for q in (camera(away=760), camera(56, 760)))
    before = p.learned["lean"]
    p.learned["lean"] = (30.0, -15.0)
    try:
        trust = p.trust()
        trust.start(here)
        assert trust.lean == (30.0, -15.0) and len(trust.sizes) == len(p.widths)
        trust.start(there)
        assert trust.lean == (0.0, 0.0) and len(trust.sizes) == len(p.widths)       # chips are as wide as before
        assert not trust.piles and not trust.learned
    finally:
        p.learned["lean"] = before


def test_broken_files_are_refused(known, tmp_path):
    good = json.loads(known[2].read_text())
    for change in ({"countwatch_profile": 2}, {"corners": [[0, 0]]}, {"bare": "x"}, {"widths": [9]}, {"size": [0, 0]}, {"camera": [[1]]}, {"layout": None}, {"empty": [{}]}):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(good | change))
        with pytest.raises(ValueError, match="not a table profile"):
            F.load(path)
    path.write_text(json.dumps(good | {"learned": {**good["learned"], "odds": [1, 2], "something_new": 3}}))       # from another version: leave that part out
    assert "odds" not in F.load(path).learned


def test_command_finds_the_table_in_a_film(known, tmp_path):
    p, *_ = known
    P, film = camera(away=760), str(tmp_path / "f.avi")
    out = cv2.VideoWriter(film, cv2.VideoWriter_fourcc(*"MJPG"), 5, (W, H))
    for im in [np.zeros((H, W, 3), np.uint8)] * 8 + [picture(P)] * 10:          # it fades in
        out.write(im)
    out.release()
    assert np.abs(run_module.find_table(p, film) - px(P, EDGE)).max() < 4


def test_a_moved_camera_is_followed_and_a_passing_hand_is_not(known):
    p, *_ = known
    here, there = camera(away=760), camera(54, 740)
    view = F.KnownView(p, px(here, EDGE))
    jumps = []
    hidden = np.zeros((H, W, 3), np.uint8)
    before, after = picture(here, (), 1), picture(there, (), 2)
    for n in range(500):
        view.update(hidden if 50 < n < 70 else before if n < 200 else after)
        if view.moved:
            jumps.append(n)
    assert len(jumps) == 1 and jumps[0] > 200
    assert np.abs(view.corners - px(there, EDGE)).max() < 3


def test_corners_far_outside_the_picture_may_waver(known):
    p, *_ = known
    here = px(camera(away=760), EDGE)
    view = F.KnownView(p, here)
    assert view._off(here, here) == 0
    assert view._off(px(camera(54, 740), EDGE), here) > F.MOVED
    middle = here.mean(0)
    wide = middle + (here - middle) * 1.004          # a hair wider
    assert view._off(wide, here) < np.hypot(*(wide - here).T).max()
