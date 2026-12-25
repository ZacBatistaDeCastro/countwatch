"""The page that plays a film with the reader's boxes on it."""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("cv2")
from countwatch import dashboard  # noqa: E402
from countwatch.camera import footage as F  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"


def round_of(t, n, bets, cards):
    out = [{"type": "bet", "player": p, "spot": s, "amount": a, "t": t} for s, (p, a) in bets.items()]
    out.append({"type": "deal_start", "round": n, "t": t})
    out += [{"type": "card", "to": to, "hand": 0, "rank": r, "t": t + 1 + i} for i, (to, r) in enumerate(cards)]
    return [*out, {"type": "round_end", "t": t + 20}]


HAND = [(1, "9"), ("dealer", "6"), (1, "T"), ("dealer", "T"), ("dealer", "5")]
OPEN = [{"type": "table_open", "table": "x", "rules": {"decks": 2}}, {"type": "shuffle"}]
SAT = {"type": "player_joined", "player": "P1", "spot": 1, "t": 10}


def film(**change):
    events = [*OPEN, SAT, *round_of(10, 0, {1: ("P1", 25)}, HAND), *round_of(40, 1, {1: ("P1", 50)}, HAND)]
    return {"events": events, "typed": [], "frames": [[0.0, []], [11.0, [[1, "9", 97, 10, 10, 40, 60]]]], "seats": {"P1": [50, 90]}, "size": [320, 180],
            "name": "a.mp4", "about": "Drawn video", "truth": {}, "links": {}, **change}


def test_the_film_clock_has_a_time_for_every_step():
    data = F.page_data(film())
    f = data["film"]
    assert [len(r) for r in f["steps"]] == [len(r) for r in data["deals"]] == [6, 6]
    assert f["steps"][0] == [10, 11, 12, 13, 14, 15] and f["ends"] == [30, 60]


def test_typed_bets_replace_what_the_camera_read():
    kept = film(typed=[{"type": "player_joined", "player": "anna", "spot": 1, "t": 9}, *round_of(9, 0, {1: ("anna", 100)}, ()), *round_of(39, 1, {1: ("anna", 300)}, ())])
    data = F.page_data(kept)
    assert [r["bets"] for r in data["rounds"]] == [{"anna": 100}, {"anna": 300}]
    assert data["film"]["typed"] is True
    assert [s[3] for s in data["deals"][0] if s[0] == "card"] == ["9", "6", "T", "T", "5"]        # the cards stay the camera's


def test_a_round_split_in_two_is_bet_on_once():
    events = [*OPEN, *round_of(10, 0, {}, HAND[:3]), *round_of(32, 1, {}, HAND[3:])]
    out = F.with_typed_bets(events, [*round_of(9, 0, {1: ("P1", 100)}, ()), *round_of(60, 1, {1: ("P1", 5)}, ())])
    assert [e["amount"] for e in out if e["type"] == "bet"] == [100]


def test_shoes_are_joined_into_one_session():
    one, two = ([*OPEN, SAT, *round_of(10, 0, {1: ("P1", 25)}, HAND)] for _ in range(2))
    data = F.page_data(film(events=F.join(one, two, 100.0)))
    assert [r["shoe"] for r in data["rounds"]] == [1, 2] and [r["round"] for r in data["rounds"]] == [0, 1]
    assert data["film"]["ends"] == [30, 130]
    assert [r["tc_before"] for r in data["rounds"]] == [0, 0]


def test_the_stretches_of_play_are_checked():
    assert F.spell("112-898.5") == (112, 898.5)
    for bad in ("898-112", "5", "a-b", "1-2-3"):
        with pytest.raises(ValueError):
            F.spell(bad)


def test_a_box_is_written_again_only_when_it_changes():
    a = [1, "9", 97, 10, 10, 40, 60]
    assert F.same([a], [[1, "9", 95, 12, 10, 40, 60]])
    for other in ([1, "9", 97, 20, 10, 40, 60], [1, "8", 97, 10, 10, 40, 60], [1, "9", 60, 10, 10, 40, 60]):
        assert not F.same([a], [other])
    assert not F.same([a], [a, a])


def test_a_part_of_a_film_is_read_from_its_own_start(tmp_path):
    import cv2
    import numpy as np
    from countwatch.camera.capture import open_source
    w = cv2.VideoWriter(str(tmp_path / "a.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(50):
        w.write(np.full((48, 64, 3), 5 * i, np.uint8))
    w.release()
    got = [(round(t, 1), int(f.mean() / 5 + .5)) for t, f in open_source(tmp_path / "a.avi", start=2.0, end=3.0)]
    assert got[0] == (0.0, 20) and got[-1][0] <= 1.0 and len(got) in (10, 11)


@pytest.mark.parametrize("page", sorted(DOCS.glob("*.reading.json")), ids=lambda p: p.name)
def test_published_film_pages_are_up_to_date(page):
    """Write them again with: python -m countwatch footage --out docs/<page>.html"""
    out = page.with_name(page.name.replace(".reading.json", ".html"))
    data = F.page_data(json.loads(page.read_text(encoding="utf-8")))
    data["film"]["src"] = out.with_suffix(".mp4").name
    assert out.with_suffix(".mp4").stat().st_size < 25e6
    text = out.read_text(encoding="utf-8")
    shown = json.loads(re.search(r'id="session">(.*?)</script>', text, re.S)[1])
    want = json.loads(json.dumps({**data, "results": dashboard.results_data()}))
    assert shown == want
    assert text.replace(re.search(r'id="session">(.*?)</script>', text, re.S)[1], dashboard.SLOT) == dashboard.PAGE.read_text(encoding="utf-8")


def test_a_long_hand_that_climbs_to_the_dealer_keeps_its_cards():
    from types import SimpleNamespace as Card
    from countwatch.camera.layout import Layout, Zone
    from countwatch.camera.pipeline import CameraRun
    run = CameraRun([], Layout("t", 600, 400, 10, {}, Zone(80, 0, 450, 112), {1: Zone(469, 40, 200, 300)}, {}), reader=object())
    run.zones["dealer"].tracks = [Card(x=300, y=50, reported=True), Card(x=640, y=60, reported=False)]
    run.zones[1].tracks = [Card(x=560, y=160, reported=True)]
    assert run._owner(Card(x=520, y=95), "dealer") == run._owner(Card(x=520, y=95), 1) == 1      # beside the hand
    assert run._owner(Card(x=475, y=45), "dealer") == run._owner(Card(x=475, y=45), 1) == 1
    run.zones["dealer"].tracks[0].x = 420
    assert run._owner(Card(x=475, y=45), "dealer") == run._owner(Card(x=475, y=45), 1) == "dealer"
    assert run._owner(Card(x=300, y=50), "dealer") == "dealer" and run._owner(Card(x=600, y=300), 1) == 1
    run.zones["dealer"].tracks, run.zones[1].tracks = [], []
    assert run._owner(Card(x=520, y=95), 1) == 1                                                 # no hand yet: the zone it lies deeper in


def test_a_letter_read_as_two_ranks_by_two_zones_is_one_card():
    from countwatch.camera.layout import Layout, Zone
    from countwatch.camera.pipeline import CameraRun
    from countwatch.camera.reader import Card
    run = CameraRun([], Layout("t", 600, 400, 10, {}, Zone(80, 0, 450, 112), {1: Zone(300, 60, 200, 300)}, {}), reader=object())
    probs = lambda rank: [float(r == rank) for r in range(13)]  # noqa: E731
    import numpy as np
    two = Card(379, 149, 0, np.array(probs(1)), .72, 1, ((358, 127),))            # half covered, at the edge of the dealer's picture
    seven = Card(385, 105, 0, np.array(probs(6)), .62, 1, ((358, 121),))
    other = Card(385, 105, 0, np.array(probs(6)), .62, 1, ((410, 75),))           # another card of this hand
    run._owner = lambda c, seen_in: 1
    looks = {"dealer": [seven], 1: [two]}
    run._share(looks)
    assert looks == {"dealer": [], 1: [two]}
    looks = {"dealer": [other], 1: [two]}
    run._share(looks)
    assert looks[1] == [two, other]


def test_rules_from_the_command_line():
    from types import SimpleNamespace

    from countwatch.camera.run import rules_of
    given = dict(rules="vegas_6d_s17", decks=None, dealt=None, burn=None)
    assert rules_of(SimpleNamespace(**given)) == rules_of(SimpleNamespace(**given), min_bet=None)
    r = rules_of(SimpleNamespace(**{**given, "dealt": .84, "burn": 0, "decks": 8}), min_bet=10)
    assert (r.penetration, r.burn_cards, r.decks, r.min_bet, r.dealer_hits_soft_17) == (.84, 0, 8, 10, False)
    for wrong in (dict(dealt=1.5), dict(burn=-1), dict(decks=0)):
        with pytest.raises(ValueError):
            rules_of(SimpleNamespace(**{**given, **wrong}))
