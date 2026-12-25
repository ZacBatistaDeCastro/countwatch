"""Chips and deck from photos. Pretend readers stand in for the models, so no model file is needed."""

import base64
import json
import threading
from http.client import HTTPConnection

import cv2
import numpy as np
import pytest

from countwatch.__main__ import main
from countwatch.camera import setup as make
from countwatch.camera import setup_page
from countwatch.camera import table as tables
from countwatch.camera.layout import PRESETS
from countwatch.camera.pipeline import CameraRun
from countwatch.camera.reader import PX_MM, Card, Chip
from countwatch.camera.stacks import Edge, pile_up, total
from countwatch.camera.table import TOP_CHIP, UNKNOWN, Look, Table, cut
from countwatch.count import RANKS
from countwatch.events import validate

GREEN, BLUE, PINK, FELT = (70, 125, 30), (165, 85, 30), (170, 120, 235), (60, 60, 60)
GUESS = np.full(6, 1 / 6, np.float32)
GUESS8 = np.full(8, 1 / 8, np.float32)


def picture(colours, light=1.0, size=(300, 160)):
    im = np.full((size[1], size[0], 3), FELT, np.uint8)
    for i, c in enumerate(colours):
        cv2.circle(im, (60 + 90 * i, 80), round(TOP_CHIP / 2), c, -1, cv2.LINE_AA)
        cv2.circle(im, (60 + 90 * i, 80), 22, (230, 230, 230), 2, cv2.LINE_AA)
    return np.clip(im * light, 0, 255).astype(np.uint8)


def look(colour, light=1.0):
    return Look(cut(picture([colour], light), 60, 80, "top"), GUESS)


def two_chips():
    t = Table()
    t.add(25, "top", [look(GREEN)])
    t.add(50, "top", [look(BLUE)])
    return t


def test_a_chip_gets_the_value_of_the_photo_it_looks_like():
    t = two_chips()
    for light in (.5, .75, 1.0, 1.3):
        assert t.name(look(GREEN, light).patch, GUESS, "top") == "25"
        assert t.name(look(BLUE, light).patch, GUESS, "top") == "50"


def test_a_chip_nobody_photographed_is_unknown():
    assert two_chips().name(look(PINK).patch, GUESS, "top") == UNKNOWN
    assert Table().name(look(PINK).patch, GUESS, "top") == UNKNOWN


def test_a_photo_in_other_light_does_not_hurt():
    t = two_chips()
    yellow = np.clip(look(GREEN).patch * np.array([.5, .9, 1.2]), 0, 255).astype(np.uint8)
    t.add(25, "top", [Look(yellow, GUESS)])
    assert t.rank(look(GREEN).patch, GUESS, "top")[0][1] == "25" and t.name(yellow, GUESS, "top") == "25"


def test_the_models_guess_tells_white_from_black():
    t = Table()
    white, black = np.eye(6, dtype=np.float32)[0], np.eye(6, dtype=np.float32)[3]
    t.add(1, "top", [Look(look((220, 220, 220)).patch, white)])
    t.add(100, "top", [Look(look((35, 35, 35)).patch, black)])
    assert t.name(look((200, 200, 200)).patch, white, "top") == "1"
    assert t.name(look((45, 45, 45)).patch, black, "top") == "100"


def test_warnings():
    t = two_chips()
    assert t.problems() == []
    t.add(500, "top", [look(GREEN)])
    assert any("25 and 500" in p for p in t.problems())
    t.remove(500)
    t.add(5, "side", [Look(np.full((9, 112, 3), 90, np.uint8), GUESS)])
    text = " ".join(t.problems())
    assert "No photo from above of: 5" in text and "No photo from the side of: 25, 50" in text


def tinted(colour, blue, red, spots=None, turn=0.0):
    """A plain chip, or one with that many blue spots on its rim, in light of that tint."""
    im = np.full((160, 160, 3), FELT, np.uint8)
    cv2.circle(im, (80, 80), round(TOP_CHIP / 2), colour, -1, cv2.LINE_AA)
    for i in range(spots or 0):
        cv2.ellipse(im, (80, 80), (27, 27), turn + i * 360 / spots, 0, 150 / spots, (170, 60, 40), 7, cv2.LINE_AA)
    grain = np.random.default_rng(sum(colour) + int(turn)).normal(0, 4, (61, 61, 3))
    return Look(np.clip(cut(im, 80, 80, "top") * np.array([blue, 1, red]) + grain, 0, 255).astype(np.uint8), GUESS)


def test_warns_of_chips_that_only_the_light_of_their_photos_sets_apart():
    white, grey = (225, 225, 225), (135, 135, 135)
    t = Table()
    t.add(1, "top", [tinted(white, 1.05, .95)])
    t.add(100, "top", [tinted(grey, .95, 1.05)])
    assert t.alike() == [] and t.alike_in_other_light() == [("1", "100")]
    assert any("1 and 100" in p and "light changes" in p for p in t.problems())


def test_the_print_tells_chips_apart_when_the_light_of_their_photos_misleads():
    white, grey = (225, 225, 225), (135, 135, 135)
    t = Table()
    t.add(1, "top", [tinted(white, .97, 1.03, spots=6)])
    t.add(100, "top", [tinted(grey, 1.03, .97, spots=4)])
    for turn in (0, 17, 40, 200):               # the film has the light of the other photo
        assert t.name(tinted(white, 1.03, .97, spots=6, turn=turn).patch, GUESS, "top") == "1"
        assert t.name(tinted(grey, .97, 1.03, spots=4, turn=turn).patch, GUESS, "top") == "100"
    assert t.problems() == []


def test_the_print_does_not_overrule_a_clear_colour():
    t = Table()
    t.add(5, "top", [tinted((40, 40, 190), 1, 1, spots=6)])
    t.add(25, "top", [tinted(GREEN, 1, 1, spots=4)])
    assert t.name(tinted((40, 40, 190), 1, 1, spots=4).patch, GUESS, "top") != "25"


def test_no_warning_of_clearly_different_chips_in_tinted_photos():
    t = Table()
    kinds = {1: (225, 225, 225), 5: (40, 40, 190), 25: GREEN, 50: BLUE, 500: PINK, 1000: (50, 200, 235)}
    for i, (value, colour) in enumerate(kinds.items()):
        t.add(value, "top", [tinted(colour, 1 + .06 * (-1) ** i, 1 - .06 * (-1) ** i)])
    assert t.problems() == []


def test_a_pair_is_warned_of_once():
    t = two_chips()
    t.add(500, "top", [look(GREEN)])
    assert len(t.problems()) == 1


@pytest.mark.parametrize("value", [0, -5, float("nan"), float("inf"), "25", 1.23456789])
def test_bad_values(value):
    with pytest.raises(ValueError):
        Table().add(value, "top", [look(GREEN)])


def test_save_and_load(tmp_path):
    t = two_chips()
    t.add(2.5, "side", [Look(np.full((9, 112, 3), 90, np.uint8), np.full(8, .125, np.float32))])
    t.deck = {"red": ["The 3 is read as a 8."], "black": []}
    t.save(tmp_path / "t.json")
    u = tables.load(tmp_path / "t.json")
    assert u.values == {"25": 25, "50": 50, "2.5": 2.5} and u.deck == t.deck
    assert (u.looks["25"]["top"][0].patch == t.looks["25"]["top"][0].patch).all()
    assert u.name(look(BLUE).patch, GUESS, "top") == "50"


def damage(kind):
    d = two_chips().to_dict()
    chip = d["chips"][0]
    if kind == "png":
        chip["top"][0]["png"] = ""
    elif kind == "guess":
        chip["top"][0]["guess"] = [.5, .5]
    elif kind == "nan":
        chip["top"][0]["guess"] = [float("nan")] * 6
    elif kind == "empty":
        chip["top"] = []
    elif kind == "deck":
        d["deck"] = 5
    return json.dumps(d)


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"countwatch_table": 2}', *map(damage, ("png", "guess", "nan", "empty", "deck"))])
def test_a_file_that_is_not_a_table(tmp_path, text):
    (tmp_path / "t.json").write_text(text)
    with pytest.raises(ValueError, match="not a table file"):
        tables.load(tmp_path / "t.json")


def test_black_and_white_pictures():
    im = picture([GREEN])
    grey = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    with pytest.raises(ValueError, match="black and white"):
        make.open_photo(cv2.imencode(".png", grey)[1].tobytes())
    assert make.open_photo(cv2.imencode(".png", im)[1].tobytes()).shape == im.shape
    large = np.full((1500, 2000, 3), 128, np.uint8)             # one chip on a grey cloth is not much colour
    cv2.circle(large, (1000, 700), 60, (40, 40, 190), -1)
    assert make.open_photo(cv2.imencode(".png", large)[1].tobytes()).shape == large.shape


# the camera --------------------------------------------------------------
class Finder:
    quality, visible, shuffle_visible, homography = 1.0, (0, 1, 2, 3), False, np.eye(3)

    def update(self, frame):
        return np.eye(3)


class Eyes:
    """Finds the chips by their place and calls them all blue, as the model does with green ones."""

    def __init__(self, at):
        self.at = at

    def read_cards(self, im, place=None):
        return []

    def read_chips(self, im, place=None):
        return [Chip(x, y, "blue", .9, GUESS) for x, y in self.at]


def bets_seen(colour, table):
    lay = PRESETS["home_2p"]()
    z = lay.bets[1]
    frame = np.full((700, 920, 3), FELT, np.uint8)
    bare = frame.copy()
    # one pixel per mm here, so the chip is drawn in mm
    cv2.circle(frame, (int(z.x + 40), int(z.y + 40)), 20, colour, -1, cv2.LINE_AA)
    eyes = Eyes([])
    run = CameraRun([(i / 12, bare if i < 20 else frame) for i in range(50)], lay, reader=eyes, finder=Finder(), table=table)
    warnings = set()
    for s in run.steps():
        if s.t > 19 / 12:
            eyes.at = [(40 + 18, 40 + 18)]
        warnings |= set(s.status.get("warnings", ()))
    return run.amounts[1], warnings


def test_the_camera_uses_the_photos():
    t = Table()
    for value, colour in ((25, GREEN), (50, BLUE)):
        im = np.full((160, 160, 3), FELT, np.uint8)
        cv2.circle(im, (80, 80), round(20 * PX_MM), colour, -1, cv2.LINE_AA)
        t.add(value, "top", [Look(cut(im, 80, 80, "top"), GUESS)])
    assert bets_seen(GREEN, t)[0] == 25
    amount, warnings = bets_seen(PINK, t)
    assert amount == 0 and any("P1" in w and "none in the table" in w for w in warnings)
    amount, warnings = bets_seen(GREEN, None)
    assert amount == 0 and not any("table file" in w for w in warnings)        # as before


def test_a_bet_of_unknown_chips_is_left_out_and_said_so():
    from countwatch.camera.pipeline import RoundLogic
    from countwatch.tracker import run
    logic = RoundLogic([1, 2])
    events = [{"type": "shuffle"}]
    for r in range(6):                      # P1 is unread in rounds 0, 2, 3, 4 and 5. P2 sits out from round 1 on
        events += logic.open({2: (5, 1.0)} if r == 0 else {1: (25, 1.0)}, [1] if r != 1 else [])
        events += [{"type": "card", "to": 1, "rank": "9"}, *logic.end()]
    assert [e["unread"] for e in events if "unread" in e] == [["P1"]] * 5
    assert sum(e["type"] == "bet" for e in events) == 2 and not any(e.get("player") == "P1" for e in events if e["type"] == "player_left")
    t = run([validate(e) for e in events], strict=True)
    assert [row[:2] for row in t.logs["P1"].rows] == [[1, 25]]              # nothing low, and no rounds sat out
    assert len(t.logs["P2"].rows) == 6
    assert sum("could not be read" in w["text"] for w in t.warnings) == 1


def test_the_bet_is_judged_over_the_seconds_before_the_first_card():
    run = CameraRun([], PRESETS["home_2p"](), reader=Eyes([]), finder=Finder())
    def bets(*seen):
        run.votes.clear()
        run.votes.extend((i / 12, {1: v, 2: 0.0}) for i, v in enumerate(seen))
        return run._bets(2.0)[:2]
    assert bets(*[25] * 24, *[None] * 10) == ({1: (25, 1.0)}, [])          # unknown only once the card lay there
    assert bets(*[None] * 24, *[25] * 10) == ({}, [1])                      # and the other way round
    run.votes.append((3.0, {1: None, 2: 0.0}))
    assert 1 not in run._steady(3.0)


def test_a_double_with_unknown_chips_leaves_the_round_out():
    from countwatch.camera.pipeline import RoundLogic
    from countwatch.tracker import run
    logic = RoundLogic([1])
    events = [{"type": "shuffle"}]
    for r in range(2):
        events += logic.open({1: (25, 1.0)})
        events += [{"type": "card", "to": to, "rank": c} for to, c in ((1, "6"), ("dealer", "9"), (1, "5"), (1, "T"), ("dealer", "9"))]
        logic.lost |= {1} if r else set()
        events += logic.end()
    assert [e.get("unread") for e in events if e["type"] == "round_end"] == [None, ["P1"]]
    t = run([validate(e) for e in events], strict=True)
    assert len(t.logs["P1"].rows) == 1 and any("could not be read" in w["text"] for w in t.warnings)


# the deck ------------------------------------------------------------------
def cards(ranks):
    return [Card(100 * i, 0, 0, np.eye(13)[RANKS.index(r)], .9, 2) for i, r in enumerate(ranks)]


def test_deck_in_any_order():
    assert make.judge_deck(cards(RANKS[::-1])) == []
    for true in RANKS:
        for read in RANKS:
            if read != true:
                note, = make.judge_deck(cards([read if r == true else r for r in RANKS]))
                assert f"The {make.rank_name(true)} is read as a {make.rank_name(read)}" in note
    assert "moves the count" in make.judge_deck(cards(["8" if r == "3" else r for r in RANKS]))[0]
    assert "misread: 3, 5" in make.judge_deck(cards(["A" if r in "35" else r for r in RANKS]))[0]
    assert "12 cards" in make.judge_deck(cards(RANKS[1:]))[0]


def test_a_good_photo_does_not_wipe_out_a_bad_one_of_the_other_suit(monkeypatch):
    s = make.Setup(reader=TopReader())
    reads = iter([cards(["8" if r == "3" else r for r in RANKS]), cards(RANKS), cards(RANKS[1:]), cards(RANKS)])
    monkeypatch.setattr(make, "thirteen", lambda photo, reader: (next(reads), 1.0))
    suits = iter(["red", "black", "red"])
    monkeypatch.setattr(make, "ink", lambda *a: next(suits))
    im = picture([])
    assert not s.deck([im])["good"] and s.deck([im])["good"]
    assert "Deck, red suit: The 3 is read as a 8" in s.table.problems()[0]
    assert not s.deck([im])["good"]                     # 12 cards: nothing learned
    assert len(s.table.problems()) == 1
    assert s.deck([im])["good"] and s.table.problems() == []


def test_two_photos_of_one_colour_count_together(monkeypatch):
    s = make.Setup(reader=TopReader())
    reads = iter([cards(["8" if r == "3" else r for r in RANKS]), cards(RANKS), cards(RANKS)])
    monkeypatch.setattr(make, "thirteen", lambda photo, reader: (next(reads), 1.0))
    monkeypatch.setattr(make, "ink", lambda *a: "red")
    s.deck([picture([])] * 2)
    assert len(s.table.problems()) == 1
    assert "add its photo again" in s.deck([picture([])])["replaced"] and s.table.problems() == []


def test_ink():
    for colour, name in (((40, 30, 200), "red"), ((25, 25, 25), "black")):
        im = np.full((400, 400, 3), 245, np.uint8)
        cv2.circle(im, (160, 160), 12, colour, -1)
        assert make.ink(im, [Card(100, 100, 0, np.eye(13)[4], .9)], 1.0) == name


# from the side -------------------------------------------------------------
def pile(x, n, value="5", foot=200):
    return [Edge(x, foot - 8 * i, 100, 8, .9, GUESS, (x, foot), np.zeros((9, 112, 3), np.uint8), value) for i in range(n)]


def test_piles():
    a, b = pile(100, 5), pile(300, 2, UNKNOWN)
    twice = pile(100, 1)[0]
    twice.y -= 1
    piles = pile_up(a + b + [twice])
    assert sorted(len(p) for p in piles) == [2, 5]
    assert total(piles) == (25, 2)


# photos and page -------------------------------------------------------------
class TopReader:
    """Finds the round things drawn by `picture`, when they are about the size the model knows."""

    def read_chips(self, im, place=None):
        mask = (np.abs(im.astype(int) - FELT).max(2) > 25).astype(np.uint8)
        out = []
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            (x, y), r = cv2.minEnclosingCircle(c)
            if .8 < 2 * r / TOP_CHIP < 1.25:
                out.append(Chip(x / PX_MM, y / PX_MM, "blue", .9, GUESS))
        return out


def jpeg(im):
    return base64.b64encode(cv2.imencode(".png", im)[1]).decode()


@pytest.mark.parametrize("scale", [1, 2.5, 6])
def test_the_scale_of_a_photo_is_found(scale):
    im = cv2.resize(picture([GREEN, GREEN]), None, fx=scale, fy=scale)
    s = make.Setup(reader=TopReader())
    said = s.chip(25, im, "top")
    assert said["added"] and said["found"] == 2 and s.table.name(look(GREEN).patch, GUESS, "top") == "25"


def test_one_stray_chip_is_left_out():
    s = make.Setup(reader=TopReader())
    s.table.add(50, "top", [look(BLUE)])
    im = np.vstack([picture([GREEN] * 4, size=(400, 160))] * 2)
    im[160:] = picture([GREEN, GREEN, GREEN, PINK], size=(400, 160))
    said = s.chip(25, im, "top")
    assert said["added"] and said["found"] == 8 and "1 of 8 chips looked different" in said["notes"][0]
    assert s.table.name(look(PINK).patch, GUESS, "top") == UNKNOWN


def test_a_photo_given_the_wrong_value():
    s = make.Setup(two_chips(), reader=TopReader())
    said = s.chip(50, picture([GREEN, GREEN]), "top")
    assert not said["added"] and "look like your 25 chips" in said["notes"][0]
    assert s.table.name(look(GREEN).patch, GUESS, "top") == "25"


def test_chips_cut_by_the_edge_are_mentioned(monkeypatch):
    s = make.Setup(two_chips(), reader=TopReader())
    with monkeypatch.context() as m:
        real = make.flat_chips
        m.setattr(make, "flat_chips", lambda *a: (real(*a)[0], 1))
        said = s.bet(picture([GREEN, BLUE]), "top")
    assert said["amount"] == 75 and said["notes"] == ["1 more at the edge of the photo is not counted."]
    with pytest.raises(ValueError, match="no chips were found"):
        s.bet(picture([]), "top")


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(make, "TableReader", TopReader)
    paths = {n: tmp_path / f"{n}.png" for n in ("green", "blue", "bet", "none")}
    for n, c in (("green", [GREEN]), ("blue", [BLUE, BLUE]), ("bet", [GREEN, BLUE, GREEN]), ("none", [])):
        cv2.imwrite(str(paths[n]), picture(c))
    cv2.imwrite(str(paths["none"]), cv2.cvtColor(picture([GREEN]), cv2.COLOR_BGR2HSV)[:, 100:])
    table = str(tmp_path / "t.json")
    main(["setup", table, "--top", f"25={paths['green']}", "--top", f"2.5={paths['blue']}"])
    assert tables.load(table).values == {"25": 25, "2.5": 2.5}
    main(["bet", str(paths["bet"]), "--table", table, "--view", "top", "--out", str(tmp_path / "out.jpg")])
    assert "Total 52.5" in capsys.readouterr().out and (tmp_path / "out.jpg").exists()
    with pytest.raises(SystemExit):                             # what worked is kept, whatever else fails
        main(["setup", table, "--top", f"7={paths['green']}", "--top", "8=typo.png", "--deck", str(tmp_path)])
    assert "7" in tables.load(table).values and "typo.png: No such file" in capsys.readouterr().out
    for argv in (["setup", table, "--top", f"5={paths['none']}"], ["setup", table, "--top", "green.png"],
                 ["bet", str(paths["bet"]), "--table", table, "--view", "top", "--out", str(tmp_path / "out.nonsense")]):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert "error" in str(stop.value.code)


def test_two_kinds_in_one_photo_are_refused():
    s = make.Setup(reader=TopReader())
    said = s.chip(25, picture([GREEN, PINK]), "top")
    assert not said["added"] and "more than one kind" in said["notes"][0] and not s.table.looks
    with pytest.raises(ValueError, match="no chips were found"):
        s.chip(25, picture([]), "top")


@pytest.fixture
def page(tmp_path):
    server = setup_page.make_server(tmp_path / "table.json", 0, make.Setup(reader=TopReader()))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method, path, body=None, **headers):
        c = HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        data = r.read()
        return r.status, json.loads(data) if r.getheader("Content-Type").startswith("application/json") else data.decode()
    ask.server = server
    yield ask, tmp_path / "table.json"
    server.shutdown()
    server.server_close()


def test_page(page):
    ask, file = page
    assert "Set up this table" in ask("GET", "/")[1]
    status, d = ask("POST", "/api/chip", {"value": 25, "view": "top", "photo": jpeg(picture([GREEN, GREEN]))})
    assert status == 200 and d["found"] == 2 and d["table"]["chips"][0]["name"] == "25"
    assert tables.load(file).values == {"25": 25}
    status, d = ask("POST", "/api/bet", {"view": "top", "photo": jpeg(picture([GREEN, PINK]))})
    assert status == 200 and d["amount"] == 25 and d["unknown"] == 1
    assert ask("POST", "/api/remove", {"value": 25})[1]["table"]["chips"] == []


def missing():
    raise FileNotFoundError("the model file stacks.onnx is missing")


def test_page_refuses(page, monkeypatch):
    ask, file = page
    good = {"value": 25, "view": "top", "photo": jpeg(picture([GREEN]))}
    for change in ({"value": -1}, {"value": "x"}, {"value": True}, {"value": None}, {"view": "below"}, {"photo": "!!"}, {"photo": 5}, {"photo": base64.b64encode(b"text").decode()}):
        status, d = ask("POST", "/api/chip", {**good, **change})
        assert status == 400 and d["error"], change
    assert not file.exists()
    assert ask("POST", "/api/chip", good, Origin="http://evil.example")[0] == 403
    assert ask("GET", "/api/table", None, Host="evil.example")[0] == 403
    assert ask("POST", "/api/deck", {"photos": []})[0] == 400
    ask.server.setup._stacks = None
    monkeypatch.setattr(make, "StackReader", missing)
    status, d = ask("POST", "/api/chip", {**good, "view": "side"})
    assert status == 500 and "model file" in d["error"]
    assert ask("GET", "/api/state")[0] == 404 and ask("POST", "/api/other", {})[0] == 404


def test_two_values_that_match_equally_well_are_not_guessed_between():
    """From a drawn film: a grey $1 chip in poor light was as near to the photo of the brown $25 chip."""
    from countwatch.camera.table import UNKNOWN, Table
    assert Table.pick([(1.06, "25"), (1.10, "1")], "top") == UNKNOWN
    assert Table.pick([(.8, "1"), (1.9, "25")], "top") == "1"
    assert Table.pick([(.8, "1")], "top") == "1"


def bets_with(*votes, step=1 / 12):
    """The bet on one spot, given what lay there in the pictures before the first card, oldest first."""
    from types import SimpleNamespace
    from countwatch.camera.pipeline import CameraRun
    n = len(votes)
    run = SimpleNamespace(asked=None, trays={1: None}, votes=[(10 - (n - i) * step, {1: v}) for i, v in enumerate(votes)])
    return CameraRun._bets(run, 10.0)[:2]


def test_a_chip_put_down_just_before_the_first_card_counts():
    """From a drawn film: a chip that lay there for half a second was read well and outvoted by the empty table."""
    (bet, sure), = bets_with(*[0] * 9, *[1] * 5)[0].values()
    assert bet == 1 and sure < .5
    assert bets_with(*[5] * 11, *[30] * 3)[0][1][0] == 30


def test_a_moment_before_the_first_card_does_not_lower_the_bet_or_hide_an_unknown_chip():
    assert bets_with(*[25] * 10, 0, 0, 0, 0)[0][1][0] == 25        # the dealer's hand is over it
    assert bets_with(*[25] * 13, 125)[0][1][0] == 25                # one bad picture
    assert bets_with(*[None] * 10, 5, 5, 5, 5) == ({}, [1])
