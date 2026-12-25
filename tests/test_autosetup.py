"""The automatic setup of a film: table map, seats, bet circles, camera moves and shoes, and the page that confirms them."""

import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from drawn_table import camera, off, table  # noqa: E402

from countwatch.camera import autosetup, filmsetup  # noqa: E402
from countwatch.camera.capture import open_source, recording_id  # noqa: E402
from countwatch.camera.filmsetup import FilmSetup, Place, Question, View, change, join, load, split  # noqa: E402
from countwatch.camera.markers import project  # noqa: E402


def right_shoes(setup, drawn):
    """Every shoe is found, none of its cards is cut off, and the shuffle beside it is left out."""
    assert len(setup.shoes) == len(drawn.shoes)
    for (a, b), (first, last) in zip(setup.shoes, drawn.shoes):
        assert first - 14 < a <= first + 1 and last - 1 <= b < last + 14


def asked(setup):
    return [q.about for q in setup.questions]


def test_two_shoes_at_a_table_whose_camera_is_bumped():
    d = table(seats=3, shoes=(5, 4), bump=(150, 9, -6), seed=3)
    s = autosetup.from_shots(d.shots, "film", 6)
    right_shoes(s, d)
    assert len(s.seats) == 3 and all(p.printed for p in s.seats)
    assert asked(s) == ["table", "shuffles", "shuffle"]                 # nine rounds would fit in one shoe, so it asks
    assert off(s, d, s.shoes[0][0] + 5) < 14 and off(s, d, s.shoes[1][0] + 5) < 14         # a circle is about 60 px wide


def test_a_camera_behind_the_players_and_betting_places_that_are_not_printed():
    d = table(seats=4, mark="", view=camera((960, 540), tilt=30, turn=180), shoes=(5,), felt=(110, 60, 30), seed=5)
    s = autosetup.from_shots(d.shots, "film", 6)
    right_shoes(s, d)
    assert len(s.seats) == 4
    assert [q for q in asked(s) if q.startswith("bet")] == ["bet 1", "bet 2", "bet 3", "bet 4"]    # guessed, so a person is asked


def test_a_long_pause_is_asked_about():
    d = table(seats=2, shoes=(7,), pause=((4, 50),), seed=2)
    s = autosetup.from_shots(d.shots, "film", 6)
    assert len(s.shoes) == 1
    k = asked(s).index("shuffle")
    assert s.questions[k].guess == "no"
    change(s, {"answer": [k, "yes"]})
    assert len(s.shoes) == 2 and s.shoes[0][1] < s.shoes[1][0]
    change(s, {"answer": [k, "no"]})
    assert len(s.shoes) == 1


def answer(setup, about, what):
    change(setup, {"answer": [next(i for i, q in enumerate(setup.questions) if q.about == about and not q.answer), what]})


@pytest.mark.parametrize("after", [1, 6])
def test_rounds_beside_a_long_pause_are_kept_and_asked_about(after):
    """They used to be dropped as no game, so the count began at zero with their cards gone."""
    d = table(seats=2, shoes=(7,), pause=((after, 80),), seed=6)
    s = autosetup.from_shots(d.shots, "film", 6)
    (first, last), = d.shoes
    assert len(s.shoes) == 2 and s.shoes[0][0] <= first + 1 and s.shoes[1][1] >= last - 1
    assert asked(s)[-3:] == ["shuffles", "play", "shuffle"]
    for about in asked(s):
        with pytest.raises(ValueError, match="still open"):
            change(s, {"checked": True})
        answer(s, about, "no" if about == "shuffle" else "yes")
    right_shoes(s, d)                                       # one shoe again, with every round in it
    change(s, {"checked": True})


def test_the_small_circles_for_side_bets_are_not_taken_for_the_betting_places():
    d = table(seats=5, side=True, shoes=(4,), seed=7)
    s = autosetup.from_shots(d.shots, "film", 6)
    assert len(s.seats) == 5 and all(p.printed for p in s.seats) and off(s, d, s.shoes[0][0] + 5) < 14
    assert "side bets" in asked(s)


@pytest.mark.parametrize("side", [False, "line"])
def test_betting_boxes_are_found_beside_the_players_chips_and_in_front_of_side_bets(side):
    """The circle used to be put on a player's own chips, or on the side bet."""
    d = table(seats=4, mark="box", side=side, chips=not side, shoes=(5,), seed=11)
    s = autosetup.from_shots(d.shots, "film", 6)
    assert len(s.seats) == 4 and all(p.printed for p in s.seats) and off(s, d, s.shoes[0][0] + 5) < 14
    assert "side bets" in asked(s) or not side              # piles of chips may bring the question up too


def test_a_felt_without_boxes_has_none():
    bare = np.zeros((900, 1800, 3), np.uint8)
    assert autosetup.boxes(bare) == []
    bare[:] = 60, 110, 40
    cv2.rectangle(bare, (800, 500), (880, 620), (220, 230, 230), 5)
    for x in (300, 600):
        cv2.rectangle(bare, (x, 40), (x + 80, 160), (220, 230, 230), 5)         # beside the dealer
        cv2.circle(bare, (x, 600), 46, (220, 230, 230), 5)
    assert autosetup.boxes(bare) == []                      # one alone may be anything
    cv2.rectangle(bare, (1000, 500), (1080, 620), (220, 230, 230), 5)
    assert sorted(round(q.x) for q in autosetup.boxes(bare)) == [pytest.approx(-60, abs=3), pytest.approx(140, abs=3)]
    bare[560:600, 990:1010] = 60, 110, 40                   # a pile of chips on one side
    assert len(autosetup.boxes(bare)) == 2


def test_piles_of_chips_on_the_boxes_are_not_the_betting_places():
    """Two of the three boxes have a pile on one side. The bets used to go to the piles, as if circles were printed there."""
    d = table(seats=3, mark="box", chips=True, pile=True, shoes=(6,), seed=606)
    s = autosetup.from_shots(d.shots, "film", 6)
    assert len(s.seats) == 3 and off(s, d, s.shoes[0][0] + 5) < 14


def test_a_shuffle_that_was_cut_out_shows_in_the_pile_of_played_cards():
    d = table(seats=3, mark="box", chips=True, pile=True, cut=True, shoes=(6, 7, 5), seed=12)
    s = autosetup.from_shots(d.shots, "film", 2)
    assert len(s.shoes) == 3
    for (a, b), (first, last) in zip(s.shoes, d.shoes):
        assert a <= first + 2 and last - 2.1 <= b
    cuts = [i for i, q in enumerate(s.questions) if q.about == "shuffle"]
    assert len(cuts) == 2 and all(s.questions[i].guess == "yes" for i in cuts)
    for about in asked(s):
        answer(s, about, "yes")
    change(s, {"checked": True})
    change(s, {"answer": [cuts[0], "no"]})                  # the person knows better
    assert len(s.shoes) == 2 and s.shoes[0][1] >= d.shoes[1][1] - 2.1


def test_one_long_shoe_beside_a_pile_is_not_cut():
    d = table(seats=2, pile=True, chips=True, shoes=(14,), seed=13)
    s = autosetup.from_shots(d.shots, "film", 6)
    assert len(s.shoes) == 1 and "shuffle" not in asked(s)


def test_a_pile_that_falls_back_at_once_is_a_shuffle():
    assert autosetup._fell(np.array([0, 40, 45, 50, 60, 2, 41, 44, 52, 58, 60]))[0] == [5]
    assert autosetup._fell(np.array([0, 5, 9, 16, 22, 1, 4, 11, 19, 25, 0]))[0] == [5, 10]
    assert autosetup._fell(np.array([0, 5, 9, 16, 22, 26, 33, 41, 50]))[0] == []            # it only grows
    assert autosetup._fell(np.array([0, 60, 0, 1, 2, 1, 0, 2, 1]))[0] == []                 # an arm in one round
    assert autosetup._fell(np.array([0, 40, 10, 50, 13, 48, 12, 55, 14, 60.]))[1] > autosetup.STRAY         # it goes up and down all the time


def fading(tmp_path, dark):
    film = tmp_path / f"{dark}.mp4"
    out = cv2.VideoWriter(str(film), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 180))
    for i in range(160):
        out.write(np.full((180, 320, 3), int(110 * min(1, max(0, i / 20 - dark))) if dark else 110, np.uint8))
    out.release()
    return film


def test_a_film_that_fades_in_starts_when_there_is_something_to_see(tmp_path):
    assert autosetup.after_fade(fading(tmp_path, 1), 0.0, 8.0) == pytest.approx(2, abs=.15)
    assert autosetup.after_fade(fading(tmp_path, 0), 0.0, 8.0) == 0
    assert autosetup.after_fade(fading(tmp_path, 1), 4.0, 8.0) == 4


def test_a_film_without_cards_is_refused():
    d = table(seats=2, shoes=(4,), seed=1)
    empty = autosetup.Shots(np.arange(40) * 2.0, [d.shots.jpegs[0]] * 40, d.shots.size, d.shots.scale, 80.0)
    with pytest.raises(autosetup.NotFound):
        autosetup.from_shots(empty)


# -- the file and what a person does with it ----------------------------------

TO_PX = [[1., .1, 640], [0, .9, 200], [0, .0002, 1]]


def made(**more):
    given = dict(film="", size=[1280, 720], row=[-120, 260], seats=[Place([200, 260], [220, 380, 45]), Place([-200, 260], [-220, 380, 45])],
                 views=[View(0, 300, TO_PX), View(300, 900, [[1., .1, 650], [0, .9, 195], [0, .0002, 1]])], shoes=[[10., 280.], [400., 800.]],
                 questions=[Question("table", "Is it right?")])
    return FilmSetup(**{**given, **more})


def test_the_file_keeps_everything(tmp_path):
    s = made()
    s.save(tmp_path / "s.json")
    assert load(tmp_path / "s.json") == s
    (tmp_path / "s.json").write_text('{"countwatch_setup": 1, "seats": 3}')
    with pytest.raises(ValueError, match="not a setup file"):
        load(tmp_path / "s.json")


def test_the_map_lies_where_the_seats_are():
    s = made()
    layout = s.layout()
    for t in (20, 500):
        finder, circles = s.finder(t), s.circles(t)
        for spot, z in layout.bets.items():
            assert np.allclose(project(finder.homography, [z.centre])[0], circles[spot][:2], atol=.5)
    assert s.circles(500)[1][0] - s.circles(20)[1][0] == pytest.approx(9, abs=2)
    assert layout.spots[1].x > layout.spots[2].x            # spot 1 is on the dealer's left


def test_a_long_hand_of_the_dealer_stays_in_the_dealers_box():
    s = made()
    assert s.layout().dealer.w >= 640                       # six cards, whichever way they are laid
    for x in (-290, 290):
        assert s._dealer().x < x < s._dealer().x + s._dealer().w


def test_nothing_runs_on_guesses_nobody_confirmed(tmp_path):
    film = tmp_path / "f.mp4"
    film.write_bytes(b"film" * 100)
    s = made(film=recording_id(film))
    s.save(tmp_path / "s.json")
    with pytest.raises(ValueError, match="nobody has confirmed"):
        filmsetup.ready(tmp_path / "s.json", film)
    with pytest.raises(ValueError, match="still open"):
        change(s, {"checked": True})
    change(s, {"answer": [0, "yes"]})
    change(s, {"checked": True})
    s.save(tmp_path / "s.json")
    assert filmsetup.ready(tmp_path / "s.json", film).shoes == s.shoes
    with pytest.raises(ValueError, match="leave out"):
        filmsetup.ready(tmp_path / "s.json", film, "1,2 3,4 5,6 7,8")
    film.write_bytes(b"other" * 100)
    with pytest.raises(ValueError, match="another film"):
        filmsetup.ready(tmp_path / "s.json", film)
    change(s, {"shoes": [[10, 280]]})
    assert not s.checked                                    # a change has to be confirmed again


@pytest.mark.parametrize("body", [
    {"seats": []}, {"seats": [{"hand": [0, 100], "bet": [0, 50, 45]}]}, {"seats": [{"hand": [0, 100], "bet": [0, float("nan"), 45]}]},
    {"shoes": [[10, 5]]}, {"shoes": [[0, 50], [40, 90]]}, {"answer": [4, "yes"]}, {"answer": [0, "maybe"]}, {"answer": 3}, {}, {"checked": 1}])
def test_changes_that_make_no_sense_are_refused(body):
    s = made()
    with pytest.raises(ValueError):
        change(s, body)
    assert s == made()


def test_a_setup_seen_from_the_wrong_side_cannot_be_confirmed():
    s = made(questions=[Question("dealer", "Is that the dealer?", answer="no")])
    with pytest.raises(ValueError, match="by hand"):
        change(s, {"checked": True})


def test_a_shoe_that_hides_a_shuffle_has_to_be_split():
    s = made(questions=[Question("shoe 1", "Is it one shoe?", 10., 280., answer="no")])
    with pytest.raises(ValueError, match="split first"):
        change(s, {"checked": True})
    change(s, {"shoes": [[10, 150], [150, 280], [400, 800]]})
    change(s, {"checked": True})
    assert s.checked


def test_a_round_that_was_left_out_has_to_be_taken_in():
    s = made(questions=[Question("no round", "Was that no round?", 300., 340., answer="no")])
    with pytest.raises(ValueError, match="300 to 340"):
        change(s, {"checked": True})
    change(s, {"shoes": [[10, 345], [400, 800]]})
    change(s, {"checked": True})
    assert s.checked


def pieces():
    """Two shoes with two rounds between them that may be play, and may have a shuffle on either side."""
    return made(shoes=[[10., 280.], [360., 400.], [480., 800.]], questions=[
        Question("play", "Was it play?", 360., 400.), Question("shuffle", "?", 280., 360.), Question("shuffle", "?", 400., 480.)])


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2), (1, 2, 0)])
@pytest.mark.parametrize("answers, shoes", [
    (("yes", "yes", "yes"), [[10, 280], [360, 400], [480, 800]]), (("yes", "no", "yes"), [[10, 400], [480, 800]]),
    (("yes", "yes", "no"), [[10, 280], [360, 800]]), (("yes", "no", "no"), [[10, 800]]),
    (("no", "yes", "yes"), [[10, 280], [480, 800]]), (("no", "no", "yes"), [[10, 280], [480, 800]]),
    (("no", "yes", "no"), [[10, 280], [480, 800]]), (("no", "no", "no"), [[10, 800]])])
def test_the_answers_give_the_same_shoes_in_any_order(order, answers, shoes):
    s = pieces()
    for first in (("no", "no", "no"), ("yes", "no", "yes"), answers):       # a person may think again
        for i in order:
            change(s, {"answer": [i, first[i]]})
    assert s.shoes == shoes
    change(s, {"checked": True})


def test_the_shoes_must_agree_with_the_answers():
    s = pieces()
    for i, a in enumerate(("yes", "no", "yes")):
        change(s, {"answer": [i, a]})
    for shoes, says in (([[10, 280], [360, 400], [480, 800]], "were not shuffled"), ([[10, 800]], "runs on"), ([[10, 280], [480, 800]], "360 to 400")):
        change(s, {"shoes": shoes})
        with pytest.raises(ValueError, match=says):
            change(s, {"checked": True})


def test_rounds_that_were_left_out_come_back_with_the_answer():
    s = made(questions=[Question("no round", "Was that no round?", 320., 350.)])
    change(s, {"answer": [0, "no"]})
    assert s.shoes == [[10, 280], [320, 350], [400, 800]] and [(q.t, q.until) for q in s.questions[1:]] == [(280, 320), (350, 400)]
    with pytest.raises(ValueError, match="still open"):
        change(s, {"checked": True})
    change(s, {"answer": [2, "no"]})
    change(s, {"answer": [1, "yes"]})
    assert s.shoes == [[10, 280], [320, 800]]
    change(s, {"checked": True})
    change(s, {"answer": [0, "yes"]})                       # no round after all
    assert s.shoes == [[10, 280], [400, 800]] and len(s.questions) == 1
    s = made(questions=[Question("no round", "Was that no round?", 285., 350.)])
    change(s, {"answer": [0, "no"]})                        # five seconds after the shoe, so it belongs to it
    assert s.shoes == [[10, 350], [400, 800]] and len(s.questions) == 2
    s = made(questions=[Question("play", "Was it play?", 10., 40.)], shoes=[[10., 40.]])
    with pytest.raises(ValueError):                         # nothing would be left
        change(s, {"answer": [0, "no"]})
    assert not s.questions[0].answer and s.shoes == [[10, 40]]


def test_a_shuffle_that_was_cut_out_is_asked_for():
    s = made(questions=[Question("shuffles", "Is every shuffle marked?")])
    change(s, {"answer": [0, "no"]})
    with pytest.raises(ValueError, match="still missing"):
        change(s, {"checked": True})
    change(s, {"shoes": [[10, 150], [150, 280], [400, 800]]})
    change(s, {"answer": [0, "yes"]})
    change(s, {"checked": True})


def test_splitting_a_shoe_at_a_pause_and_joining_it_again():
    two = split([[0, 100], [200, 300]], 40, 80)
    assert two == [[0, 43], [70, 100], [200, 300]]
    assert join(two, 40, 80) == [[0, 100], [200, 300]]


# -- while a film is read -----------------------------------------------------

@pytest.fixture(scope="module")
def felt():
    rng = np.random.default_rng(4)
    im = np.full((540, 960, 3), (60, 110, 40), np.uint8)
    for _ in range(140):
        cv2.putText(im, "ABKJ1723"[rng.integers(8)], tuple(int(v) for v in rng.integers((0, 20), (930, 540))), 0, .8, (220, 230, 230), 2)
    return im


def test_the_view_follows_a_bump_and_ignores_a_hand(felt):
    s = made(size=[960, 540])
    finder = s.finder(20)
    first = finder.homography.copy()
    for _ in range(finder.LEARN * finder.EVERY):
        finder.update(felt)
    hand = felt.copy()
    cv2.circle(hand, (500, 300), 130, (120, 150, 200), -1)
    for _ in range(6 * finder.EVERY):
        finder.update(hand)
        assert not finder.moved
    assert np.allclose(finder.homography, first)
    bumped = cv2.warpAffine(hand, np.float32([[1, 0, 11], [0, 1, -7]]), (960, 540))
    moves = 0
    for _ in range(6 * finder.EVERY):
        finder.update(bumped)
        moves += finder.moved > 0
    assert moves == 1
    assert np.allclose(project(finder.homography, [(200, 200)]) - project(first, [(200, 200)]), [[11, -7]], atol=.7)


def test_only_play_is_read_and_each_shoe_starts_with_a_shuffle(tmp_path, felt):
    film = tmp_path / "f.mp4"
    out = cv2.VideoWriter(str(film), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for _ in range(120):
        out.write(cv2.resize(felt, (320, 180)))
    out.release()
    pressed = []
    cam = SimpleNamespace(finder=None, piles="old", press=pressed.append)
    s = made(shoes=[[1, 3], [6, 9]])
    times = [t for t, _ in filmsetup.frames(film, s, lambda: cam, open_source)]
    assert all(1 <= t <= 3.2 or 6 <= t <= 9.2 for t in times) and max(times) > 8
    assert pressed == ["shuffle"] and cam.piles is None and cam.finder is not None


def test_the_page_shows_the_guesses_and_saves_what_a_person_says(tmp_path, felt):
    film = tmp_path / "f.mp4"
    out = cv2.VideoWriter(str(film), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for _ in range(20):
        out.write(cv2.resize(felt, (320, 180)))
    out.release()
    path = tmp_path / "s.json"
    made(film=recording_id(film)).save(path)
    server = filmsetup.review(path, film, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    at = f"http://127.0.0.1:{server.server_port}"

    def post(body):
        return json.load(urllib.request.urlopen(urllib.request.Request(at + "/api/setup", json.dumps(body).encode(), {"Content-Type": "application/json"})))
    try:
        assert b"Check the film" in urllib.request.urlopen(at + "/").read()
        assert set(json.load(urllib.request.urlopen(at + "/api/setup"))["zones"]["spots"]) == {"1", "2"}
        assert urllib.request.urlopen(at + "/frame.jpg?t=1").read()[:2] == b"\xff\xd8"
        with pytest.raises(urllib.error.HTTPError) as e:
            post({"checked": True})
        assert e.value.code == 400 and not load(path).checked
        post({"answer": [0, "yes"]})
        assert post({"checked": True})["checked"] and load(path).checked
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ValueError, match="another film"):
        made(film="other").save(path) or filmsetup.review(path, film, 0)
