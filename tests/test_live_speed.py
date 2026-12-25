"""What makes the live run keep up must not change what it says."""

import gc
import json
import random
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from countwatch import dashboard, generate, moments, strategies
from countwatch.features import features
from countwatch.manual import ManualTable
from countwatch.tracker import TC, PlayerLog, Tracker

cv2 = pytest.importorskip("cv2")
from countwatch.camera import patches  # noqa: E402
from countwatch.camera.bets import Pile, Spot, Zone  # noqa: E402
from countwatch.camera.capture import on_the_side  # noqa: E402
from countwatch.camera.patches import Patchwork  # noqa: E402


# the darkest channel ---------------------------------------------------------
def test_darkest_is_the_smallest_of_the_three_colours():
    from countwatch.camera.spots import darkest
    picture = np.random.default_rng(38).integers(0, 256, (97, 131, 3), np.uint8)
    assert np.array_equal(darkest(picture), picture.min(2)) and darkest(picture).dtype == np.uint8
    part = picture[10:60, 5:90]                     # a piece of a larger picture does not lie in one block of memory
    assert np.array_equal(darkest(part), part.min(2))


# reading only what changed ---------------------------------------------------
class Model:
    """Every number depends on the picture up to 20 px away, and the edge of what it is shown counts as black."""

    def __init__(self):
        self.shown = []

    def __call__(self, picture):
        self.shown.append(picture.shape[:2])
        assert picture.shape[0] % 16 == picture.shape[1] % 16 == 0
        soft = cv2.blur(picture.astype(np.float32), (41, 41), borderType=cv2.BORDER_CONSTANT)
        return soft[2::4, 2::4].transpose(2, 0, 1)


def felt(h=320, w=480):
    return cv2.GaussianBlur(np.random.default_rng(1).integers(0, 255, (h, w, 3), np.uint8), (0, 0), 3)


def with_card(im, x, y, w=60, h=90):
    im = im.copy()
    im[max(y, 0):y + h, max(x, 0):x + w] = 240
    return im


def test_a_still_picture_is_read_once_in_a_while():
    model = Model()
    p, im = Patchwork(model, 16), felt()
    for _ in range(3 * patches.FRESH):
        assert np.array_equal(p(im), Model()(im))
    assert model.shown == [(320, 480)] * 3


@pytest.mark.parametrize("x,y", [(200, 120), (0, 0), (430, 250), (-20, 100), (97, 203)])
def test_a_new_card_gives_what_reading_everything_gives(x, y):
    model = Model()
    p, im = Patchwork(model, 16), felt()
    p(im)
    for now in (with_card(im, x, y), im):           # laid down, and taken away again
        assert np.allclose(p(now), Model()(now), atol=1e-3)
    assert len(model.shown) == 3 and all(h * w < 320 * 480 for h, w in model.shown[1:])


def test_two_places_far_apart_are_read_apart():
    model = Model()
    p, im = Patchwork(model, 16), felt()
    p(im)
    now = with_card(with_card(im, 0, 0, 30, 30), 440, 280, 30, 30)
    assert np.allclose(p(now), Model()(now), atol=1e-3)
    assert len(model.shown) == 3


def test_slow_changes_add_up():
    """Each step is too small to count. The answer may lag, but never by more than the least change that counts."""
    p, im = Patchwork(Model(), 16), np.full((160, 160, 3), 100, np.uint8)
    for k in range(60):
        now = im + np.uint8(k)
        assert np.abs(p(now) - Model()(now)).max() <= patches.CHANGED + .01


def test_less_change_counts_in_dim_light():
    """A card that would show plainly in good light is not missed in bad light."""
    model, im = Model(), np.full((320, 480, 3), 20, np.uint8)
    p = Patchwork(model, 16)
    p(im)
    im[100:190, 200:260] = 26
    assert np.allclose(p(im), Model()(im), atol=.01) and len(model.shown) == 2


def test_another_size_is_read_whole():
    model = Model()
    p = Patchwork(model, 16)
    p(felt())
    p(felt(160, 160))
    assert model.shown == [(320, 480), (160, 160)]


# piles read on the side ---------------------------------------------------------
class SlowPiles:
    """Says how many frames the picture was made of, after a while."""

    def __init__(self, wait):
        self.wait, self.calls = wait, 0

    def region(self, spot, place):
        return np.dstack(np.meshgrid(np.arange(100, 200.), np.arange(50, 150.))), np.zeros(2)

    def chips(self, frame, spot, region, place):
        return [(np.array([150.0, 100.0]), 1.0)]

    def read(self, frame, spot, region, place, felt):
        self.calls += 1
        time.sleep(self.wait)
        return [Pile([(1.0, [5.0 * self.calls])], (0.0, 0.0), (0, 0, 9, 9), 1.0)]


def test_a_slow_pile_reading_holds_up_no_frame_and_changes_no_answer():
    answers = []
    for wait in (0, .3):
        with ThreadPoolExecutor(1) as aside:
            zone, slowest = Zone(SlowPiles(wait), Spot(150, 100, 30, 30), "bet", aside), 0
            for k in range(8):
                start = time.perf_counter()
                zone.see(k / 10, np.full((300, 300, 3), 90, np.uint8))
                slowest = max(slowest, time.perf_counter() - start)
            assert len(zone.states) == 1 and slowest < .2
            answers.append((zone.states[-1].start, zone.states[-1].end, zone.states[-1].frames, bool(zone.states[-1].piles)))
    assert answers[0] == answers[1] and answers[0][2:] == (5, True)


def lying_there(reader, aside, *scenes):
    """A zone that has seen each scene, (seconds, brightness), at ten pictures a second."""
    zone, t = Zone(reader, Spot(150, 100, 30, 30), "bet", aside), 0.0
    for seconds, light in scenes:
        for _ in range(round(seconds * 10)):
            zone.see(t, np.full((300, 300, 3), light, np.uint8))
            t += .1
    return zone


def test_a_pile_is_only_read_when_somebody_asks():
    with ThreadPoolExecutor(1) as aside:
        reader = SlowPiles(0)
        zone = lying_there(reader, aside, (1, 60), (1, 120), (1, 180))
        assert len(zone.states) == 3 and reader.calls == 0
        assert zone.states[1].piles is zone.states[1].piles and reader.calls == 1


def test_a_pile_is_given_as_it_was_known_then():
    with ThreadPoolExecutor(1) as aside:
        zone = lying_there(SlowPiles(0), aside, (1, 60), (1, 120))
        early, late = zone.known(.35), zone.known(1.5)
        assert [(q.start, q.frames) for q in early] == [(0, 4)] and early[0].end <= .35
        assert len(late) == 2 and late[0].frames == 5 and len(zone.known(1.1)) == 1


def test_nobody_waits_longer_for_a_pile_than_they_said():
    with ThreadPoolExecutor(1) as aside:
        zone = lying_there(SlowPiles(.5), aside, (1, 60))
        take = zone.states[-1].takes[-1]
        start = time.monotonic()
        assert take.piles(start + .1) is None and time.monotonic() - start < .3
        assert take.piles()                     # it was being read all the while


def test_pictures_go_with_their_zone():
    with ThreadPoolExecutor(1) as aside:
        zone = lying_there(SlowPiles(0), aside, (1, 60))
        assert zone.states[-1].piles
        gone = weakref.ref(zone)
        gc.disable()                            # as good as never run between two shoes
        try:
            del zone
            assert gone() is None
        finally:
            gc.enable()


def test_long_past_piles_are_forgotten():
    with ThreadPoolExecutor(1) as aside:
        zone = lying_there(SlowPiles(0), aside, *((1, 60 + 60 * (k % 3)) for k in range(40)))
        assert 20 <= len(zone.states) <= 23


# made in a thread of its own --------------------------------------------------
def test_slow_use_does_not_hold_up_the_making():
    made = []

    def items():
        for k in range(20):
            made.append(k)
            yield k

    side = on_the_side(items())
    assert next(side) == 0
    limit = time.time() + 5
    while len(made) < 20 and time.time() < limit:
        time.sleep(.01)
    assert len(made) == 20 and list(side) == list(range(1, 20))


def test_an_error_arrives_after_what_was_made_before_it():
    def items():
        yield 1
        raise ValueError("cable out")

    side = on_the_side(items())
    assert next(side) == 1
    with pytest.raises(ValueError, match="cable out"):
        next(side)


def test_stopping_early_stops_the_making():
    closed = threading.Event()

    def items():
        try:
            while True:
                time.sleep(.001)
                yield 0
        finally:
            closed.set()

    side = on_the_side(items())
    next(side)
    side.close()
    assert closed.wait(5)


# scoring round by round --------------------------------------------------------
def fresh(log):
    return PlayerLog(log.player, [list(r) for r in log.rows], list(log.decisions), list(log.choices))


@pytest.mark.parametrize("kind,seed", [("counter_cover", 99_500_001), ("counter_1_8", 99_500_002), (None, 99_500_103)])
def test_scoring_on_from_the_last_round_gives_the_same_numbers(kind, seed):
    table, events, _, _ = generate.simulate(kind, seed, rounds=45)
    tracker, checked = Tracker(strict=False), 0
    for e in events:
        if tracker.feed(e) != "round":
            continue
        for log in tracker.logs.values():
            if not log.rows:
                continue
            X, _ = features(log, table.rules.decks)
            if len(log.rows) % 7 == 0:
                checked += 1
                assert np.array_equal(X, features(fresh(log), table.rules.decks)[0])
    assert checked >= 6


def test_a_recount_is_not_scored_from_the_old_count():
    table, events, _, _ = generate.simulate("counter_1_8", 99_500_002, rounds=45)
    tracker = Tracker(strict=False)
    for e in events:
        tracker.feed(e)
    log = tracker.logs["P1"]
    before = features(log, table.rules.decks)[0]
    for d in log.decisions:                         # as Tracker._recount does, in place
        d.tc -= 2
    only_plays = features(log, table.rules.decks)[0]
    assert np.array_equal(only_plays, features(fresh(log), table.rules.decks)[0])
    for row in log.rows:
        row[TC] += 1
    after = features(log, table.rules.decks)[0]
    assert np.array_equal(after, features(fresh(log), table.rules.decks)[0]) and not np.array_equal(after, before)


def misread(events, seed, share=0.35):
    """A camera that reads some tens as sevens. The count is then corrected, and every earlier round recounted."""
    rng = random.Random(seed)
    return [{**e, "rank": "7"} if e["type"] == "card" and e.get("rank") == "T" and rng.random() < share else e
            for e in events]


def page(live):
    state = live.state()
    state.pop("version", None)
    for later in ("can_undo", "recent"):           # what was typed, which a new page can't know
        state["live"].pop(later)
    return json.dumps(state)


def from_nothing(live):
    return page(dashboard._Live(ManualTable(events=list(live.table.events)), None))


@pytest.mark.parametrize("kind,seed,wrong", [("counter_1_8", 99_500_004, False), ("back_counter", 99_500_005, True)])
def test_the_page_carried_on_is_the_page_made_from_nothing(kind, seed, wrong):
    _, events, _, _ = generate.simulate(kind, seed, rounds=60)
    events = misread(events, seed) if wrong else events
    live, rounds = dashboard._Live(ManualTable(events=events[:1]), None), 0
    for e in events[1:]:
        live.table.add_events([e])
        if e["type"] != "round_end":
            continue
        rounds += 1
        now = page(live)
        if rounds % 12 == 0:
            assert now == from_nothing(live)
    assert (live.table.tracker.recounted is not None) == wrong


def test_the_page_follows_a_step_back_and_a_different_past():
    _, events, _, _ = generate.simulate("counter_1_8", 99_500_002, rounds=40)
    live = dashboard._Live(ManualTable(events=events), None)
    page(live)
    ends = [i for i, e in enumerate(events) if e["type"] == "round_end"]
    live.table.rebuild(events[:ends[-3] + 1])                      # the last two rounds taken back
    assert page(live) == from_nothing(live)
    card = next(i for i in range(ends[9], ends[-1]) if events[i]["type"] == "card" and events[i].get("rank") == "5")
    other = [*events[:card], {**events[card], "rank": "6"}, *events[card + 1:]]
    live.table.rebuild(other)                                      # one early card put right
    assert page(live) == from_nothing(live)


def test_a_round_late_in_a_session_takes_no_more_work_than_an_early_one(monkeypatch):
    table, events, _, _ = generate.simulate("counter_1_8", 99_500_002, rounds=120)
    steps, real = [], strategies._bell
    monkeypatch.setattr(strategies, "_bell", lambda *a: steps.append(1) or real(*a))
    judged, whole = [], moments._likelihood
    monkeypatch.setattr(moments, "_likelihood", lambda did, *a: judged.append(len(did)) or whole(did, *a))
    tracker, work = Tracker(strict=False), []
    for e in events:
        if tracker.feed(e) == "round" and tracker.logs["P1"].rows:
            steps.clear()
            judged.clear()
            features(tracker.logs["P1"], table.rules.decks)
            work.append(len(steps))
            assert not work[1:] or max(judged) <= 2          # rounds looked at for raises, big money, coming and going
    assert tracker.recounted is None and max(work[-40:]) <= max(work[:40]) < 30
