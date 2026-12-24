import json
import re
import threading
import urllib.error
import urllib.request
from itertools import islice
from pathlib import Path

import pytest

from countwatch.dashboard import export, make_server, session_data
from countwatch.detector import Detector
from countwatch.events import read_jsonl, write_jsonl
from countwatch.monitor import LiveMonitor, replay
from countwatch.tracker import Tracker

SAMPLE = Path(__file__).parent.parent / "data/samples/counter_1_8.jsonl"
NASTY = "</script><img src=x onerror=alert(1)>"


def embedded(html):
    return json.loads(re.search(r'<script type="application/json" id="session">(.*?)</script>', html, re.S)[1])


@pytest.fixture(scope="module")
def sample():
    return list(read_jsonl(SAMPLE))


@pytest.fixture
def server(tmp_path):
    s = make_server(port=0, save=tmp_path / "s.jsonl")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def ask(server, path, body=None, **headers):
    data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
    headers = {"Content-Type": "application/json", **headers}
    request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data, headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode()


def test_export_embeds_the_replay(tmp_path, sample):
    export(SAMPLE, tmp_path / "r.html", {"P1": "counter_1_8"})
    data = embedded((tmp_path / "r.html").read_text())
    expected = replay(sample)
    assert data["rounds"] == json.loads(json.dumps(expected["rounds"]))
    for p in data["players"]:
        assert p["scores"] == expected["players"][p["player"]]["scores"]
        assert len(p["reason_log"]) == len(p["scores"])
        assert [data["reason_text"][i] for i in p["reason_log"][-1]] == p["reasons"]
    assert data["truth"] == {"P1": "counter_1_8"}


def test_page_needs_nothing_from_the_network(tmp_path):
    export(SAMPLE, tmp_path / "r.html")
    html = (tmp_path / "r.html").read_text()
    assert set(re.findall(r"https?://[^\s\"'<]+", html)) == {"http://www.w3.org/2000/svg"}
    assert "innerHTML" not in html


def test_hostile_player_id_cannot_leave_the_data(tmp_path, sample):
    events = json.loads(json.dumps(sample[:400]).replace('"P1"', json.dumps(NASTY)))
    write_jsonl(events, tmp_path / "e.jsonl")
    export(tmp_path / "e.jsonl", tmp_path / "r.html")
    html = (tmp_path / "r.html").read_text()
    assert NASTY not in html and "<img" not in html
    assert NASTY in [p["player"] for p in embedded(html)["players"]]


def test_nothing_shown_at_a_round_depends_on_later_rounds(sample):
    """Scores and reasons at the alert match what a live monitor said then."""
    detector = Detector.load()
    monitor, live = LiveMonitor(detector=detector), []
    ends = (i for i, e in enumerate(sample) if e["type"] == "round_end")
    part = sample[:next(islice(ends, 39, None)) + 1]
    for e in part:
        live += monitor.feed(e)
    full = Tracker()
    for e in sample:
        full.feed(e)
    data = session_data(full, detector)
    players = {p["player"]: p for p in data["players"]}
    for name, a in monitor.latest.items():
        assert players[name]["scores"][:a.hands] == a.scores
    for a in live:
        p = players[a.player]
        assert p["alert_hand"] == a.hands
        assert [data["reason_text"][i] for i in p["reason_log"][a.hands - 1]] == a.reasons


def test_manual_entry_over_http(server, tmp_path):
    status, page = ask(server, "/")
    assert status == 200 and embedded(page)["mode"] == "manual"
    for text in ("b 1 10", "1 K 9, d K 8", "end"):
        status, body = ask(server, "/api/command", {"text": text})
        assert status == 200, body
    state = json.loads(body)["state"]
    assert state["rounds"][0]["net"] == {"P1": 10}
    assert state["live"]["running"] == -2
    assert list(read_jsonl(tmp_path / "s.jsonl"))[-1] == {"type": "round_end"}
    assert json.loads(ask(server, f"/api/state?since={state['version']}")[1]) == {"version": state["version"]}
    assert json.loads(ask(server, "/api/command", {"text": "undo"})[1])["state"]["rounds"] == []
    status, body = ask(server, "/api/events", {"events": [{"type": "round_end"}, {"type": "shuffle"}]})
    assert status == 200 and len(json.loads(body)["state"]["rounds"]) == 1


def test_typed_rounds_can_be_looked_back_at(server):
    for text in ("b 1 10", "1 K 9, d K 8", "end"):
        body = ask(server, "/api/command", {"text": text})[1]
    steps = json.loads(body)["state"]["deals"][0]
    assert steps[0] == ["bet", 1, "P1", 10] and sorted(s[3] for s in steps if s[0] == "card") == ["8", "9", "K", "K"]


def test_the_page_says_when_a_feed_cannot_be_judged(sample):
    shuffles, broken = 0, Tracker()
    for e in sample:
        shuffles += e["type"] == "shuffle"
        if e["type"] != "shuffle" or shuffles == 1:
            broken.feed(e)
    data = session_data(broken, Detector.load())
    assert data["rounds"][0]["scored"] and not data["rounds"][-1]["scored"]


def test_only_this_machine_may_ask(server):
    port = server.server_port
    assert server.server_address[0] == "127.0.0.1"
    command = {"text": "K"}
    assert ask(server, "/api/command", command, Origin=f"http://127.0.0.1:{port}")[0] == 200
    assert ask(server, "/api/command", command, Origin=f"http://localhost:{port}")[0] == 200
    for origin in ("https://evil.example", "null", f"http://127.0.0.1:{port + 1}", f"https://localhost:{port}"):
        assert ask(server, "/api/command", command, Origin=origin)[0] == 403
    assert ask(server, "/api/state", Host="evil.example")[0] == 403
    assert json.loads(ask(server, "/api/state")[1])["live"]["running"] == -2


@pytest.mark.parametrize("body, status", [
    (b"{", 400), (b"[]", 400), (b"", 400), (b"\xff", 400), (b'{"text": NaN}', 400), (b"[" * 90000, 400), ({"text": 5}, 400),
    ({"text": "nonsense"}, 400), ({"text": "K" * 3000}, 400),
])
def test_bad_requests_are_answered_cleanly(server, body, status):
    code, answer = ask(server, "/api/command", body)
    assert code == status and json.loads(answer)["error"]


def test_other_refusals(server):
    assert ask(server, "/api/command", {"text": "K"}, **{"Content-Type": "text/plain"})[0] == 415
    assert ask(server, "/api/other", {"text": "K"})[0] == 404
    assert ask(server, "/../model.json")[0] == 404
    assert ask(server, "/api/events", {"events": [{"type": "card"}]})[0] == 400


def test_replay_server_is_read_only():
    s = make_server(SAMPLE, port=0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        assert embedded(ask(s, "/")[1])["mode"] == "replay"
        assert ask(s, "/api/command", {"text": "K"})[0] == 404
    finally:
        s.shutdown()
        s.server_close()


def test_a_line_that_could_not_be_saved_was_not_taken(tmp_path):
    from countwatch.dashboard import _Live
    from countwatch.manual import open_table
    live = _Live(open_table(None, 2), tmp_path / "missing" / "s.jsonl")
    for _ in range(2):
        with pytest.raises(OSError):
            live.change(lambda t: t.command("5 5 5"))
    assert live.table.snapshot()["cards_dealt"] == 0 and not live.table.can_undo


@pytest.mark.parametrize("line", [
    "[1]", "5", '{"type":"table_open","rules":5}', '{"type":"table_open","rules":{"decks":"two"}}',
    '{"type":"table_open","rules":{"decks":null}}', '{"type":"mid_shoe_start","cards_gone":1e999}',
    '{"type":"bet","player":["a"],"spot":1,"amount":5}', '{"type":"bet","player":"a","spot":[1],"amount":5}',
    '{"type":"round_end","net":[1]}', '{"type":"round_end","net":{"a":1e999}}', '{"type":"card","to":1,"probs":[1]}'])
def test_a_malformed_line_is_an_error_with_its_place(tmp_path, line):
    from countwatch.monitor import replay
    from countwatch.events import read_jsonl
    (tmp_path / "g.jsonl").write_text(line + "\n")
    with pytest.raises(ValueError):
        replay(read_jsonl(tmp_path / "g.jsonl"))
