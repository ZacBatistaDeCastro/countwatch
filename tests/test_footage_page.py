"""The `footage` command from film to page, with a stand-in for the models, and scripts/camera/evaluate_video.py."""

import base64
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from countwatch import __main__ as cli  # noqa: E402
from countwatch.camera import footage as F  # noqa: E402
from countwatch.camera.capture import open_source  # noqa: E402
from countwatch.camera.markers import FixedView  # noqa: E402
from countwatch.events import read_jsonl, write_jsonl  # noqa: E402
from countwatch.rules import Rules  # noqa: E402
from countwatch.tracker import Tracker  # noqa: E402
from test_fixed_view import Blobs, bare_layout, dealt, table_picture  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
CORNERS = "0,0 1120,0 1120,672 0,672"           # the drawn table fills the picture
ONE = [("9", 600, 240), ("6", 150, 55)]
HAND = [*ONE, ("7", 460, 240), ("T", 260, 55)]
SPREAD = [("K", 90, 55), ("Q", 180, 55), ("J", 500, 240), ("A", 610, 240)]
# A deck spread between two shoes is not play. Play: 1 to 9 s and 12 to 20 s.
SCENES = [(1, SPREAD), (2.5, []), (4, HAND), (1.5, []), (3, SPREAD), (2.5, []), (4, HAND), (1.5, []), (1, SPREAD)]
PLAY = [(1.0, 9.0), (12.0, 20.0)]


@pytest.fixture(scope="session")
def film(tmp_path_factory):
    path = tmp_path_factory.mktemp("film") / "table.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1120, 672))
    for seconds, cards in SCENES:
        im = table_picture(cards)
        for _ in range(round(10 * seconds)):
            w.write(im)
    w.release()
    return path


@pytest.fixture
def layout_file(tmp_path):
    (tmp_path / "in").mkdir()
    bare_layout().save(tmp_path / "in" / "layout.json")
    return str(tmp_path / "in" / "layout.json")


def view():
    return FixedView(bare_layout(), [[float(v) for v in p.split(",")] for p in CORNERS.split()])


# ---- read_parts and join

@pytest.mark.parametrize("cut,starts", [(True, (0, 8)), (False, (1, 12))])
def test_two_stretches_are_read_as_two_shoes(film, cut, starts):
    events, frames, seats = F.read_parts(film, bare_layout(), Rules(decks=2), [view()], parts=PLAY, cut=cut, reader=Blobs())
    assert dealt(events) == sorted([("1", "9"), ("1", "7"), ("dealer", "6"), ("dealer", "T")] * 2)     # nothing of the spread decks
    kinds = [e["type"] for e in events]
    assert kinds.count("table_open") == 1 and kinds.count("shuffle") == 2
    assert [e["round"] for e in events if e["type"] == "deal_start"] == [0, 1]
    for start, e in zip(starts, (e for e in events if e["type"] == "deal_start")):
        assert start + 2.5 < e["t"] < start + 4
    second = kinds.index("shuffle", kinds.index("shuffle") + 1)
    assert events[second]["t"] == starts[1] and kinds.index("round_end") < second
    at = [t for t, _ in frames]
    assert at == sorted(at) and at[0] == starts[0] and at[-1] <= starts[1] + 8
    shown = next(t for t, boxes in frames if t > starts[1] + 1 and len(boxes) == 4)
    assert shown == pytest.approx(starts[1] + 2.5, abs=.25)
    assert seats == {}


def test_each_stretch_has_its_own_corners_and_only_the_first_can_be_mid_shoe(monkeypatch):
    asked = []

    def read(source, layout, rules, finder, table, mid_shoe, scale, start, end, **more):
        asked.append((finder, mid_shoe, start, end))
        return [{"type": "table_open", "rules": {}}, {"type": "mid_shoe_start" if mid_shoe else "shuffle"}], [[0.0, []]], {}
    monkeypatch.setattr(F, "read", read)
    parts = [(5, 10), (20, 30), (40, 41)]
    events, frames, _ = F.read_parts("x", None, None, ["a", "b", "c"], mid_shoe=True, parts=parts)
    assert asked == [("a", True, 5, 10), ("b", False, 20, 30), ("c", False, 40, 41)]
    assert [e["type"] for e in events] == ["table_open", "mid_shoe_start", "shuffle", "shuffle"]
    assert [e.get("only") for e in events] == [None, None, True, True]     # whoever gave the times knows that nobody shuffled in between
    assert [f[0] for f in frames] == [0, 5, 15]
    _, frames, _ = F.read_parts("x", None, None, ["a"], parts=parts, cut=False)
    assert [f[0] for f in frames] == [5, 20, 40]


OPEN = [{"type": "table_open", "table": "x", "rules": {"decks": 2}}, {"type": "shuffle"}]
SIT = {"type": "player_joined", "player": "P1", "spot": 1, "t": 5.0}
LEFT = {"type": "player_left", "player": "P1", "t": 30.0}


def a_round(n, t, amount=25, dealer=("6", "T", "5")):
    return [{"type": "bet", "player": "P1", "spot": 1, "amount": amount, "t": t}, {"type": "deal_start", "round": n, "t": t},
            {"type": "card", "to": 1, "rank": "9", "t": t + 1}, {"type": "card", "to": "dealer", "rank": dealer[0], "t": t + 2},
            {"type": "card", "to": 1, "rank": "T", "t": t + 3}, *({"type": "card", "to": "dealer", "rank": r, "t": t + 4} for r in dealer[1:]),
            {"type": "round_end", "t": t + 6}]


def test_joining_three_shoes():
    one = [*OPEN, SIT, *a_round(0, 5.0), *a_round(1, 15.0)]
    before = json.dumps(one)
    out = F.join(F.join(one, one, 100.0), one, 200.0)
    assert json.dumps(one) == before
    assert [e["round"] for e in out if e["type"] == "deal_start"] == [0, 1, 2, 3, 4, 5]
    kinds = [e["type"] for e in out]
    assert (kinds.count("table_open"), kinds.count("shuffle"), kinds.count("player_joined")) == (1, 3, 1)
    assert [e["t"] for e in out if e["type"] == "deal_start"] == [5, 15, 105, 115, 205, 215]


def test_a_player_who_left_may_come_back():
    one = [*OPEN, SIT, *a_round(0, 5.0), LEFT]
    out = F.join(one, [*OPEN, SIT, *a_round(0, 5.0)], 100.0)
    assert [e["type"] for e in out if e["type"].startswith("player")] == ["player_joined", "player_left", "player_joined"]
    one = [*OPEN, SIT, *a_round(0, 5.0)]
    out = F.join(one, [*OPEN, SIT, *a_round(0, 5.0), LEFT, {**SIT, "t": 40.0}, *a_round(1, 40.0)], 100.0)
    assert [e["type"] for e in out if e["type"].startswith("player")] == ["player_joined", "player_left", "player_joined"]


# ---- typed bets

def typed(t, who="ann", amount=100, spot=1, *more):
    return [{"type": "bet", "player": who, "spot": spot, "amount": amount, "t": t}, {"type": "deal_start", "round": 0, "t": t}, *more,
            {"type": "round_end", "t": t + 5}]


def test_bets_come_from_the_typed_record_and_cards_from_the_camera():
    seen = [*OPEN, SIT, *a_round(0, 10.0, 5), *a_round(1, 40.0, 5)]
    out = F.with_typed_bets(seen, [*OPEN, *typed(9.0), *typed(39.0, amount=300)])
    assert [e["amount"] for e in out if e["type"] == "bet"] == [100, 300]
    assert [e for e in out if e["type"] == "card"] == [e for e in seen if e["type"] == "card"]
    assert {e["player"] for e in out if "player" in e} == {"ann"}
    assert [e["player"] for e in out if e["type"] == "player_joined"] == ["ann"]


def test_a_round_the_camera_missed_does_not_shift_the_bets():
    seen = [*OPEN, *a_round(0, 10.0), *a_round(1, 70.0)]
    out = F.with_typed_bets(seen, [*typed(9.0), *typed(39.0, amount=200), *typed(69.0, amount=300)])
    assert [e["amount"] for e in out if e["type"] == "bet"] == [100, 300]


def test_a_round_split_in_two_is_bet_on_once():
    seen = [*OPEN, *a_round(0, 10.0), *a_round(1, 20.0), *a_round(2, 40.0)]
    out = F.with_typed_bets(seen, [*typed(9.0), *typed(39.0, amount=300)])
    assert [e["amount"] for e in out if e["type"] == "bet"] == [100, 300]


def test_typed_insurance_is_scored():
    """Taking insurance at a high count is one of the signs, so it has to reach the score."""
    ins = {"type": "insurance", "player": "ann", "spot": 1, "t": 13.0}
    out = F.with_typed_bets([*OPEN, SIT, *a_round(0, 10.0, dealer=("A", "9"))], typed(9.0, "ann", 100, 1, ins))
    assert [e["type"] for e in out].count("insurance") == 1
    t = Tracker(strict=True)
    for e in out:
        t.feed(e)
    assert t.history[0]["bets"] == {"ann": 100}
    assert [d.high for d in t.logs["ann"].decisions if d.name == "insurance"] == [True]


def test_a_seat_that_changes_hands_keeps_each_players_own_decisions():
    act = lambda t: {"type": "action", "player": "P1", "spot": 1, "hand": 0, "action": "stand", "t": t}  # noqa: E731
    one, two = a_round(0, 10.0), a_round(1, 40.0)
    seen = [*OPEN, *one[:-1], act(15.0), one[-1], *two[:-1], act(45.0), two[-1]]
    out = F.with_typed_bets(seen, [*typed(9.0, "ann"), *typed(39.0, "bob")])
    assert [e["player"] for e in out if e["type"] == "action"] == ["ann", "bob"]


# ---- the command

def footage(*args):
    cli.main(["footage", *map(str, args)])


@pytest.fixture
def no_reading(monkeypatch):
    """Mistakes in the options must show before a film is read, which can take an hour."""
    def stop(*a, **k):
        raise AssertionError("the film was being read before the options were checked")
    monkeypatch.setattr(F, "read", stop)
    monkeypatch.setattr(F, "shrink_film", stop)


FOUR = "1,1 900,1 900,600 1,600"


@pytest.mark.parametrize("bad,named", [
    (["--limits", "500-25"], "--limits"), (["--limits", "high"], "--limits"), (["--limits", "25"], "--limits"),
    (["--limits", "25-inf"], "--limits"), (["--play", "90-10"], "--play"), (["--play", "10"], "--play"), (["--play", "a-b"], "--play"),
    (["--play", "0-5", "5"], "--play"), (["--corners", "1,2 3,4"], "--corners"), (["--corners", "a,b c,d e,f g,h"], "--corners"),
    (["--corners", "5,5 5,5 5,5 5,5"], "--corners"), (["--corners", "nan,1 900,1 900,600 1,600"], "--corners"),
    (["--corners", FOUR, FOUR], "--corners"), (["--corners", FOUR, FOUR, "--play", "0-1", "2-3", "4-5"], "--corners"),
    (["--truth", "P1"], "P1"), (["--link", "nowhere"], "nowhere"), (["--decks", "9"], "decks"), (["--layout", "nonsense"], "layout"),
    (["--typed-bets", "/no/such/file.jsonl"], "file.jsonl"), (["--table", "/no/such/table.json"], "table.json")],
    ids=lambda v: " ".join(v) if isinstance(v, list) else "")
def test_wrong_options_are_named_and_nothing_is_written(film, tmp_path, no_reading, bad, named):
    out = tmp_path / "page.html"
    with pytest.raises(SystemExit) as err:
        footage(film, "--out", out, *bad)
    assert str(err.value).startswith("error:") and named in str(err.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("play", [["10-19", "1-9"], ["1-9", "5-14"]], ids=["back to front", "overlapping"])
def test_stretches_that_the_cut_film_cannot_follow_are_refused(film, tmp_path, no_reading, play):
    """The film is cut in its own order, each moment once. The boxes would run beside another part of it."""
    with pytest.raises(SystemExit) as err:
        footage(film, "--out", tmp_path / "page.html", "--play", *play)
    assert "--play" in str(err.value)


def test_a_folder_that_does_not_exist_is_noticed_before_the_film_is_read(film, tmp_path, no_reading):
    with pytest.raises(SystemExit):
        footage(film, "--out", tmp_path / "missing" / "page.html")


def test_the_film_itself_is_never_overwritten(tmp_path, no_reading):
    (tmp_path / "a.mp4").write_bytes(b"film")
    with pytest.raises(SystemExit, match="overwrite"):
        footage(tmp_path / "a.mp4", "--out", tmp_path / "a.html")
    assert (tmp_path / "a.mp4").read_bytes() == b"film"


def test_a_page_named_mp4_is_refused(film, tmp_path, no_reading):
    """Page and film would be one file."""
    with pytest.raises(SystemExit):
        footage(film, "--out", tmp_path / "page.mp4")


def test_without_a_reading_there_is_nothing_to_write_again(tmp_path):
    with pytest.raises(SystemExit, match="reading.json"):
        footage("--out", tmp_path / "page.html")
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def quick(monkeypatch):
    """Reads with the stand-in, and copies the film instead of encoding it."""
    monkeypatch.setattr(F, "TableReader", Blobs)
    monkeypatch.setattr(F, "shrink_film", lambda source, out, *a: Path(out).write_bytes(b"\x00film </script>\xff"))


PARTS = ["--play", "1-9", "12-20", "--corners", CORNERS]


def test_from_film_to_page(film, tmp_path, layout_file, quick, capsys):
    out, bets = tmp_path / "page.html", tmp_path / "in" / "bets.jsonl"
    write_jsonl([*typed(2.0, "ann", 25), *typed(10.0, "ann", 400)], bets)
    footage(film, "--out", out, "--layout", layout_file, *PARTS, "--limits", "25-500", "--typed-bets", bets, "--truth", "ann=a=b", "--embed")
    html = out.read_text(encoding="utf-8")
    data = session(html)
    assert [r["shoe"] for r in data["rounds"]] == [1, 2] and [r["bets"] for r in data["rounds"]] == [{"ann": 25}, {"ann": 400}]
    assert (data["rules"]["min_bet"], data["rules"]["max_bet"]) == (25, 500) and data["truth"] == {"ann": "a=b"}
    assert data["film"]["size"] == [1120, 672] and data["film"]["typed"] is True
    assert "2 rounds" in capsys.readouterr().out
    footage("--out", out)                       # and once more from its reading, now with the film beside it
    again = session(out.read_text(encoding="utf-8"))
    assert again["film"]["src"] == "page.mp4" and {**again, "film": 0} == {**data, "film": 0}


def session(html):
    return json.loads(re.search(r'<script type="application/json" id="session">(.*?)</script>', html, re.S)[1])


def test_typed_bets_without_times_are_refused_clearly_or_used(film, tmp_path, layout_file, quick):
    """`t` is optional in an event file, and `countwatch manual` saves none."""
    out, bets = tmp_path / "page.html", tmp_path / "in" / "bets.jsonl"
    from countwatch.manual import ManualTable
    table = ManualTable(Rules(decks=2), 1)
    for line in ("b 1 25", "1 9 T, d 6", "d T 5", "end"):
        table.command(line)
    write_jsonl(table.events, bets)
    try:
        footage(film, "--out", out, "--layout", layout_file, *PARTS, "--typed-bets", bets)
    except SystemExit as err:
        assert str(err).startswith("error:")
        assert [p.name for p in tmp_path.iterdir()] == ["in"]


def test_a_missing_ffmpeg_does_not_spoil_a_finished_page(film, tmp_path, layout_file, monkeypatch):
    monkeypatch.setattr(F, "TableReader", Blobs)
    old = {"page.html": b"page", "page.mp4": b"film", "page.reading.json": b"{}"}
    for name, content in old.items():
        (tmp_path / name).write_bytes(content)

    def run(*a, **k):
        raise subprocess.CalledProcessError(1, "ffmpeg")
    monkeypatch.setattr(F.subprocess, "run", run)
    with pytest.raises(SystemExit) as err:
        footage(film, "--out", tmp_path / "page.html", "--layout", layout_file, *PARTS)
    assert "ffmpeg" in str(err.value)
    assert {n: (tmp_path / n).read_bytes() for n in old} == old


# ---- the page

BAD = '</script><script>window.pwned=1</script><img src=x onerror="window.pwned=1">'


def kept(**change):
    events = [*OPEN, SIT, *a_round(0, 5.0), *a_round(1, 15.0, 50)]
    return {"events": events, "typed": [], "frames": [[0.0, []], [6.0, [[0, "9", 97, 10, 10, 40, 60]]]], "seats": {"P1": [50, 90]}, "size": [320, 180],
            "name": "a.mp4", "about": "Drawn video", "truth": {}, "links": {}, **change}


def page(folder, embed=False, name="page.html", film_bytes=b"\x00\x01film \xff\xfe", **change):
    out = folder / name
    F.reading_of(out).write_text(json.dumps(kept(**change)), encoding="utf-8")
    out.with_suffix(".mp4").write_bytes(film_bytes)
    F.write_page(out, embed)
    return out


def test_a_film_inside_the_page_comes_before_the_script_that_plays_it(tmp_path):
    film_bytes = bytes(range(256)) * 9
    html = page(tmp_path, True, film_bytes=film_bytes).read_text(encoding="utf-8")
    inside = re.search(r'<script type="text/plain" id="film-file">([A-Za-z0-9+/=]*)</script>', html)
    assert base64.b64decode(inside[1]) == film_bytes
    assert inside.end() <= html.index('id="session"') < html.index('$("film-file")')
    assert session(html)["film"]["src"] == ""


def test_text_from_outside_cannot_close_the_script(tmp_path):
    events = json.loads(json.dumps([*OPEN, SIT, *a_round(0, 5.0)]).replace("P1", "XX").replace("XX", BAD.replace('"', "'")))
    clean = page(tmp_path).read_text(encoding="utf-8")
    html = page(tmp_path, True, events=events, name="b.html", about=BAD, truth={BAD: BAD}, links={BAD: "x.html"}).read_text(encoding="utf-8")
    assert "pwned=1</script>" not in html and "<img src=x" not in html
    assert html.count("<script") == clean.count("<script") + 1


@pytest.fixture(scope="module")
def browser():
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        own = next(filter(None, map(shutil.which, ("google-chrome", "chromium"))), None)
        try:
            b = p.chromium.launch(executable_path=own)
        except sync.Error:
            pytest.skip("no browser")
        yield b
        b.close()


def visit(browser, out):
    tab = browser.new_page()
    tab.errors, tab.said = [], []
    tab.on("pageerror", lambda e: tab.errors.append(str(e)))
    tab.on("console", lambda m: tab.said.append(m.text))
    tab.goto(out.as_uri())
    return tab


def test_the_page_opens_and_its_text_stays_text(browser, tmp_path):
    who = BAD.replace('"', "'")
    events = json.loads(json.dumps([*OPEN, SIT, *a_round(0, 5.0)]).replace("P1", "XX").replace("XX", who))
    out = page(tmp_path, events=events, about=BAD, truth={who: BAD}, links={BAD: "x.html"}, name="page.html")
    tab = visit(browser, out)
    tab.check("#truth")
    tab.click("#next")
    assert not tab.errors and tab.evaluate("window.pwned") is None
    assert BAD in tab.inner_text("#kind") and BAD in tab.inner_text("#links")
    tab.close()


@pytest.mark.parametrize("embed", [False, True])
def test_the_page_finds_its_film(browser, tmp_path, embed):
    tab = visit(browser, page(tmp_path, embed))
    src = tab.evaluate('document.getElementById("film").src')
    assert src.startswith("blob:") if embed else src.endswith("/page.mp4")
    assert tab.is_visible("#film-box") and not tab.is_visible("#felt-box")
    assert not tab.errors and not [s for s in tab.said if "Content Security" in s]
    tab.close()


@pytest.mark.parametrize("name", ["table #2.html", "50% off.html"])
def test_the_page_finds_a_film_with_an_odd_name(browser, tmp_path, name):
    from urllib.parse import unquote, urlsplit
    tab = visit(browser, page(tmp_path, name=name))
    src = tab.evaluate('document.getElementById("film").src')
    tab.close()
    assert unquote(urlsplit(src).path) == str(tmp_path / name).replace(".html", ".mp4")


def test_a_page_without_any_player_still_opens(browser, tmp_path):
    events = [e for e in kept()["events"] if e["type"] not in ("bet", "player_joined")]
    tab = visit(browser, page(tmp_path, events=events, seats={}))
    assert not tab.errors
    tab.close()


@pytest.mark.parametrize("typed_in", [False, True])
def test_the_page_says_when_bets_were_typed_in(browser, tmp_path, typed_in):
    tab = visit(browser, page(tmp_path, typed=[SIT, *typed(5.0, "P1"), *typed(15.0, "P1")] if typed_in else []))
    key = tab.inner_text("#film-key")
    assert ("Bets typed in" in key) is typed_in
    assert not tab.is_visible("#foot")
    tab.close()


@pytest.mark.parametrize("to", ["javascript:window.pwned=1", " JaVaScRiPt:window.pwned=1", "java\tscript:window.pwned=1", "data:text/html,<script>alert(1)</script>",
                                "vbscript:x"])
def test_links_that_run_code_are_refused(browser, film, tmp_path, layout_file, quick, to):
    out = tmp_path / "page.html"
    try:
        footage(film, "--out", out, "--layout", layout_file, "--play", "1-9", "--corners", CORNERS, "--link", f"More={to}")
    except SystemExit as err:
        assert str(err).startswith("error:")
        return
    tab = visit(browser, out)
    schemes = tab.evaluate('[...document.querySelectorAll("#links a")].map(a => a.protocol)')
    tab.close()
    assert not {s for s in schemes if s not in ("http:", "https:", "file:", ":")}


def test_plain_links_are_kept(browser, tmp_path):
    links = {"Simulated": "simulated.html", "Code": "https://example.org/x?a=1&b=2"}
    tab = visit(browser, page(tmp_path, links=links))
    assert tab.evaluate('[...document.querySelectorAll("#links a")].map(a => [a.textContent, a.getAttribute("href")])') == [list(p) for p in links.items()]
    tab.close()


# ---- the film's clock and the page's copy

def length(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout)


@ffmpeg
@pytest.mark.parametrize("uneven", [False, True], ids=["even", "uneven frame rate"])
def test_the_cut_film_keeps_the_clock_of_the_reading(tmp_path, uneven):
    """Phones vary their frame rate. The boxes are timed by the film's own clock."""
    source, out = tmp_path / "a.mp4", tmp_path / "b.mp4"
    drop = ["-vf", "select='gte(t,4)+not(mod(n,3))'"] if uneven else []
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x90:r=30:d=8", *drop, "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast",
                    str(source)], check=True)
    F.shrink_film(source, out, 90, 30, [(1.0, 3.0), (5.0, 7.0)])
    assert length(out) == pytest.approx(4.0, abs=.15)


@ffmpeg
def test_the_cut_film_shows_what_was_read(film, tmp_path):
    """The table is bare just before, and full just after, the moment the boxes appear."""
    out = tmp_path / "b.mp4"
    F.shrink_film(film, out, 336, 30, PLAY)
    size, scale = F.film_size(film, 336)
    assert (size, scale) == ([560, 336], .5) and F.film_size(out, 336)[0] == size
    cards = [t for t, im in open_source(out) if (im.min(2) > 140).mean() > .05]
    assert min(cards) == pytest.approx(2.5, abs=.2) and max(cards) == pytest.approx(8 + 6.5, abs=.2)


# ---- scripts/camera/evaluate_video.py

@pytest.fixture
def E(monkeypatch):
    spec = importlib.util.spec_from_file_location("evaluate_video", ROOT / "scripts" / "camera" / "evaluate_video.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TableReader", lambda *a, **k: Blobs())
    return module


def true_round(n, t):
    """One of the two rounds in the drawn film: the cards of HAND go down at t."""
    out = [{"type": "bet", "player": "P1", "spot": 1, "amount": 5, "t": t}, {"type": "deal_start", "round": n, "t": t}]
    out += [{"type": "card", "to": to, "rank": r, "t": t} for to, r in ((1, "9"), ("dealer", "6"), (1, "7"), ("dealer", "T"))]
    return [*out, {"type": "round_end", "t": t + 4}]


def spread(n, t):
    return [{"type": "deal_start", "round": n, "t": t}, *({"type": "card", "to": 1, "rank": r, "t": t} for r in "KQJA"), {"type": "round_end", "t": t}]


def score(E, film, tmp_path, layout_file, truth, **options):
    here = tmp_path / film.name
    shutil.copy(film, here)
    write_jsonl(truth, here.with_suffix(".truth.jsonl"))
    return E.evaluate(here, layout_file, corners=[CORNERS], **options), here


START = [{"type": "table_open", "table": "t", "rules": Rules(decks=2).to_dict(), "t": 0.0}, {"type": "shuffle", "t": 0.0},
         {"type": "player_joined", "player": "P1", "spot": 1, "t": 0.0}]


def test_only_the_stretches_of_play_are_scored(E, film, tmp_path, layout_file):
    truth = [*START, *spread(0, .5), *true_round(1, 3.5), *spread(2, 10.0), {"type": "shuffle", "t": 12.0}, *true_round(3, 14.5), *spread(4, 20.5)]
    r, here = score(E, film, tmp_path, layout_file, truth, play=["1-9", "12-20"])
    assert (r["cards"], r["missed"], r["misread"], r["extra"], r["rounds"], r["rounds_seen"]) == (8, 0, 0, 0, 2, 2)
    assert (r["shoes"], r["shoes_seen"]) == (2, 2)
    seen = [e["t"] for e in read_jsonl(here.with_suffix(".seen.jsonl")) if e["type"] == "deal_start"]
    assert seen == pytest.approx([3.5, 14.5], abs=1.2)
    assert "table.avi: 8 cards" in E.line(r)


def test_a_shuffle_between_two_stretches_still_starts_a_new_shoe(E, film, tmp_path, layout_file):
    """The dealer shuffles where nobody plays, so the truth has the shuffle outside every stretch."""
    truth = [*START, *true_round(0, 3.5), {"type": "shuffle", "t": 10.5}, *true_round(1, 14.5)]
    r, _ = score(E, film, tmp_path, layout_file, truth, play=["1-9", "12-20"])
    assert (r["shoes"], r["shoes_seen"]) == (2, 2)
    assert (r["cards"], r["missed"], r["extra"]) == (8, 0, 0)


def test_one_stretch_is_scored_on_its_own(E, film, tmp_path, layout_file):
    truth = [*START, *true_round(0, 3.5), {"type": "shuffle", "t": 12.0}, *true_round(1, 14.5)]
    r, _ = score(E, film, tmp_path, layout_file, truth, play=["12-20"])
    assert (r["cards"], r["missed"], r["extra"], r["rounds"]) == (4, 0, 0, 1)


def test_the_evaluation_takes_corners_and_play_as_options(E, monkeypatch, capsys):
    asked = {}

    def evaluate(video, layout, model, threads, card_model, corners, play):
        asked.update(video=video, corners=corners, play=play)
        return {"errors": []}
    monkeypatch.setattr(E, "evaluate", evaluate)
    monkeypatch.setattr(E, "line", lambda r: "done")
    monkeypatch.setattr("sys.argv", ["evaluate_video.py", "a.mp4", "--corners", FOUR, "--play", "1-9", "12-20"])
    E.main()
    assert asked == {"video": "a.mp4", "corners": [FOUR], "play": ["1-9", "12-20"]}


def test_a_wrong_stretch_is_named(E, film, tmp_path, layout_file):
    with pytest.raises(ValueError, match="--play"):
        score(E, film, tmp_path, layout_file, START, play=["9-1"])


@pytest.mark.parametrize("pays, word, banner", [(1.5, "ALERT", True), (1.0, "note", False)])
def test_only_a_counter_who_beats_the_house_gets_the_banner(browser, tmp_path, pays, word, banner):
    import random
    from countwatch import dashboard
    from countwatch.players import make_player
    from countwatch.rules import PRESETS
    from countwatch.sim import Seat, Table
    rules, rng = PRESETS["vegas_6d_s17"].with_(blackjack_pays=pays), random.Random(7)
    write_jsonl(Table(rules, [Seat("P1", make_player("counter_1_12", rng, rules))], rng).run(80), tmp_path / "s.jsonl")
    dashboard.export(tmp_path / "s.jsonl", tmp_path / "s.html")
    tab = visit(browser, tmp_path / "s.html")
    tab.evaluate("pause(); seek(data.rounds.length - 1)")
    assert tab.inner_text("#players tbody .state") == word and tab.is_visible("#alarm") == banner
    log = tab.inner_text("#log")            # the alert is on record either way
    assert "Round 27: P1" in log and ("Now: counting and beating" if banner else "Now: counting but not beating") in log
    tab.evaluate("seek(5)")
    assert tab.inner_text("#players tbody .state") == "too early" and not tab.is_visible("#alarm") and not tab.errors
