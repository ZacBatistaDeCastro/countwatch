"""The operator screen: a file to replay, or a local server for live entry."""

from __future__ import annotations

import json
import threading
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from . import trials
from .detector import (ALERT_LINE, FADED_NOTE, HUNCH_NOTE, SECOND_NOTE, WATCH_LINE, Detector, badly_read, enough_evidence, evidence,
                       maybe_hunch, patience, reasons)
from .edge import LEVEL, in_words
from .events import read_jsonl
from .features import _recent_cards, features
from .manual import HELP, CommandError, ManualTable, open_table, save_events
from .rules import Rules
from .tracker import CHECK, PLAYED, ROUND, SHOE, TC, PlayerLog, Tracker, big_bets_unread, read_for_sure

PAGE = Path(__file__).with_name("dashboard.html")
RECORDER = Path(__file__).resolve().parents[1] / "docs" / "record.html"
SIMULATED = Path(__file__).with_name("simulated.json")
SLOT = "__SESSION_DATA__"
MAX_BODY = 1_000_000


@dataclass
class _Hands:
    """What the page says about each hand, kept in `PlayerLog.memo`. A hand only looks back, so it is worked out once."""
    X: np.ndarray
    rows: np.ndarray
    said: list = field(default_factory=list)        # reasons after each hand, None where the score was not worth watching yet
    poor: list = field(default_factory=list)        # hands after which the feed was too poor to clear anyone
    judged: int = 0                                 # hands looked at for `poor`,
    tried: int = 0                                  # and for `enough`
    enough: int | None = None                       # first hand after which a low score means something


def _hands(log: PlayerLog, X: np.ndarray, idx: np.ndarray, rows: np.ndarray, watched) -> _Hands:
    new, old = _Hands(X, rows), log.memo.pop("page", None)      # taken out while in use, as in strategies.py
    if not len(X):
        return new
    if old and len(old.rows) <= len(rows) and len(old.X) <= len(X):
        before = rows[:len(old.rows)]
        if np.array_equal(before, old.rows) and np.array_equal(X[:len(old.X)], old.X):
            new.said, new.tried, new.enough = old.said, old.tried, old.enough
        if np.array_equal(before[:, [PLAYED, SHOE, CHECK]], old.rows[:, [PLAYED, SHOE, CHECK]]):    # all that badly_read uses
            new.poor, new.judged = old.poor, old.judged
    new.said += [None] * (len(X) - len(new.said))
    lately = _recent_cards(rows[:, TC], rows[:, SHOE]) if watched[-1] and None in new.said else None
    for k, (x, i, on) in enumerate(zip(X, idx, watched)):
        if on and new.said[k] is None:
            new.said[k] = reasons(x, rows[:i + 1], lately[:i + 1]) + ([HUNCH_NOTE] if maybe_hunch(x) else [])
    new.poor += [k for k, i in enumerate(idx[new.judged:], new.judged) if badly_read(rows[:i + 1])]
    new.judged = len(X)
    while new.enough is None and new.tried < len(X):
        if enough_evidence(rows[:idx[new.tried] + 1]):
            new.enough = new.tried
        new.tried += 1
    log.memo["page"] = new
    return new


def session_data(tracker: Tracker, detector: Detector) -> dict:
    """Everything the page shows about finished rounds.

    Same content as monitor.replay, plus the reasons as they stood after every
    hand (`reason_log`, indices into `reason_text`). Features only look back, so
    nothing at round n depends on a later round, with one exception: when the
    deck check corrects a misread rank, every earlier count is worked out again.
    `recounted` is the last round after which that happened, and the page says so.
    """
    texts: dict[str, int] = {}
    players = []
    for log in tracker.logs.values():
        entry = detector.assess(log, tracker.rules).to_dict()
        X, idx = features(log, tracker.rules.decks)
        rows = np.asarray(log.rows, float)
        # As in Detector.assess: no reasons until the score has been worth watching.
        watched = np.maximum.accumulate(entry["scores"]) >= WATCH_LINE if len(X) else []
        hands = _hands(log, X, idx, rows, watched)
        # Rounds after which the big bets start or stop being the ones that can't be read, as [round, 0 or 1].
        rounds, hidden = big_bets_unread(*read_for_sure(log, rows))
        turns = np.flatnonzero(np.diff(np.r_[False, hidden]))
        entry["hidden"] = [[int(rounds[k]), int(hidden[k])] for k in turns]
        unseen = np.r_[False, hidden][np.searchsorted(rounds, rows[idx, ROUND], side="right")] if len(X) else []
        # Whether the counting beats the house, as it stood after each hand from the alert on.
        first = (entry["alert_hand"] or np.inf)
        named = detector.named(log, tracker.rules, X, idx, entry["alert_hand"]) if len(X) else []
        entry["levels"] = [LEVEL[name] for name, _ in named]
        entry["reason_log"] = [
            [texts.setdefault(t, len(texts))
             for t in said + ([in_words(named[k - first][1], named[k - first][0], unseen[k - 1])] if k >= first else [])
             + ([FADED_NOTE] if k > first and entry["scores"][k - 1] < ALERT_LINE else [])
             + ([SECOND_NOTE] if k >= (entry["second_hand"] or np.inf) else [])] if on else []
            for k, (said, on) in enumerate(zip(hands.said, watched), 1)]
        # What each of the nine numbers adds to the score, and the total an alert needs at that hand.
        entry["parts"] = (evidence(X) * detector.weights).round(2).tolist() if len(X) else []
        entry["needed"] = (detector.threshold - patience(X)).round(2).tolist() if len(X) else []
        # Hands after which the feed was too poor to clear anyone.
        entry["poor"] = list(hands.poor)
        # First hand at which an alert is possible.
        entry["alert_from"] = next((k for k, ok in enumerate(detector.enough_hands(X)) if ok), None) if len(X) else None
        # First hand after which a low score means something.
        entry["enough_from"] = hands.enough
        players.append(entry)
    return {"rules": tracker.rules.to_dict(), "alert_line": ALERT_LINE, "watch_line": WATCH_LINE,
            "min_hands": detector.min_hands, "rounds": tracker.history, "players": players,
            "reason_text": list(texts), "warnings": tracker.warnings, "left_out": tracker.left_out(), "recounted": tracker.recounted}


def results_data(trial_file=trials.DEFAULT) -> dict:
    """Measured results for the results view. Real and simulated never share a number."""
    simulated = json.loads(SIMULATED.read_text(encoding="utf-8"))
    try:
        rows = trials.load(trial_file)
    except (ValueError, OSError):       # a damaged results file must not stop a live table
        return {"simulated": simulated, "real": {"rows": [], "error": f"{Path(trial_file).name} cannot be read. "
                                                 "Run python -m countwatch trial to see what is wrong with it."}}
    return {"simulated": simulated,
            "real": {"rows": [{**r, "tested": trials.tested(r)} for r in rows], **trials.summary(rows)}}


def render(data: dict) -> str:
    """The page with `data` embedded so that no string in it can close the script."""
    data = {**data, "results": results_data()}
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    for char in "<>&":
        text = text.replace(char, f"\\u{ord(char):04x}")
    return PAGE.read_text(encoding="utf-8").replace(SLOT, text, 1)


class _Deals:
    """The cards and bets of each round in the order they were seen, for the replay.

    One short list per step: ["bet", spot, player, amount, 1 if unsure], ["card", to, hand, rank, running
    count, true count, decks left], ["act", spot, hand, action] or ["ins", spot]. An amount
    of null is a bet that was seen but could not be read.
    """

    def __init__(self):
        self.rounds: list[list] = []
        self.steps: list[list] = []
        self.seats: dict[str, int] = {}
        self.cards: list[tuple[list, np.ndarray, float]] = []

    def add(self, e: dict, tracker: Tracker) -> None:
        kind = e["type"]
        while len(self.rounds) < len(tracker.history):      # a round has just closed
            self.rounds.append(self.steps)
            self.steps = []
        if kind in ("bet", "player_joined"):
            self.seats[e["player"]] = e["spot"]
        for player in e.get("unread", ()):
            (self.rounds[-1] if kind == "round_end" and self.rounds else self.steps).append(
                ["bet", self.seats.get(player), player, None])
        if kind == "bet":
            self.steps.append(["bet", e["spot"], e["player"], e["amount"], *([1] if e.get("unsure") else [])])
        elif kind == "card":
            rank = e.get("rank") or (max(e["probs"], key=e["probs"].get) if e.get("probs") else "?")
            c = tracker.count
            self.steps.append(["card", e["to"], e.get("hand", 0), str(rank).upper(), round(c.running, 1), round(c.true_count, 1),
                               round(c.decks_remaining, 2)])
            self.cards.append((self.steps[-1], np.array(c.tally), c.decks_unread))
        elif kind == "action":
            self.steps.append(["act", e["spot"], e.get("hand", 0), e["action"]])
        elif kind == "insurance":
            self.steps.append(["ins", e["spot"]])
        elif kind in ("shuffle", "table_open", "mid_shoe_start") and not tracker.dealing:
            self.steps = [s for s in self.steps if s[0] == "bet"]


class _Replay:
    """The deals of a session that is still growing. Only new events are followed."""

    def __init__(self):
        self._start()

    def _start(self):
        self.events, self.tracker, self.deals = [], Tracker(strict=False), _Deals()
        self.tags, self.counted = None, 0       # the tags the first `counted` cards were counted with

    def rounds(self, events: list[dict]) -> list[list]:
        if events[:len(self.events)] != self.events:        # something was taken back or corrected
            self._start()
        for e in events[len(self.events):]:
            if e["type"] == "table_open":
                self.deals, self.counted = _Deals(), 0
            self.tracker.feed(e)
            self.deals.add(e, self.tracker)
        self.events = list(events)
        # If a misread rank was corrected later, the replay shows the corrected count throughout.
        tags = self.tracker.count.tags
        if tags is not self.tags:
            self.tags, self.counted = tags, 0
        for step, tally, decks in self.deals.cards[self.counted:]:
            step[4], step[5] = round(float(tally @ tags), 1), round(float(tally @ tags) / decks, 1)
        self.counted = len(self.deals.cards)
        # A copy, as a page may still be sending the last answer when a count is corrected.
        return [[list(step) for step in steps] for steps in self.deals.rounds]


def _deals(events) -> list[list]:
    return _Replay().rounds(list(events))


def replay_data(events_path, truth: dict[str, str] | None = None, detector: Detector | None = None,
                demo: bool = False) -> dict:
    events, tracker, table = list(read_jsonl(events_path)), Tracker(strict=True), None
    for e in events:
        if e["type"] == "table_open":
            table = e.get("table")
        tracker.feed(e)
    return {"mode": "replay", "source": Path(events_path).name, "table": table, "truth": truth, "demo": demo,
            "deals": _deals(events), **session_data(tracker, detector or Detector.load())}


def export(events_path, out_html, truth: dict[str, str] | None = None, demo: bool = False) -> None:
    """Write a self-contained replay page. `truth` names what each simulated player really is."""
    trials.load()       # better to stop here than to publish a page without its results
    Path(out_html).write_text(render(replay_data(events_path, truth, demo=demo)), encoding="utf-8")


class _Live:
    """A ManualTable shared by request threads, with scores cached per round."""

    def __init__(self, table: ManualTable, save=None):
        self.table, self.save = table, save
        self.detector = Detector.load()
        self.lock = threading.Lock()
        self._scored = None
        self._replay = _Replay()

    def state(self) -> dict:
        t = self.table
        if self._scored is None or self._scored[0] != t.round_revision:
            self._scored = (t.round_revision, {**session_data(t.tracker, self.detector), "deals": self._replay.rounds(t.events)})
        return {"mode": "manual", "version": t.revision, "table": "manual entry", "help": HELP,
                "saved_to": str(self.save) if self.save else None, **self._scored[1],
                "rules": t.rules.to_dict(), "live": t.snapshot()}

    def change(self, change) -> dict:
        with self.lock:
            t = self.table
            events, undo = list(t.events), list(t._undo)
            said = change(t)
            if self.save:
                try:
                    save_events(t, self.save)
                except OSError:         # not saved, so not done: typing it again must not count it twice
                    t.rebuild(events)
                    t._undo = undo
                    raise
            return {"message": said or "", "state": self.state()}


class _Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class _Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def _send(self, status, body, kind="application/json", **headers):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def _check_local(self):
        """Only this machine's own page may talk to the server.

        The Host check stops another site from pointing its name at 127.0.0.1.
        """
        hosts = [f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")]
        if self.headers.get("Host") not in hosts:
            raise _Refused(403, "unknown host")
        origin = self.headers.get("Origin")
        if origin is not None and origin not in [f"http://{h}" for h in hosts]:
            raise _Refused(403, "requests from other sites are not accepted")

    def _answer(self, action):
        try:
            self._check_local()
            action()
        except _Refused as err:
            self._send(err.status, {"error": str(err)})
        except CommandError as err:
            self._send(400, {"error": str(err)})
        except OSError as err:
            self._send(500, {"error": f"could not save: {err.strerror}"})

    def do_GET(self):
        self._answer(self._get)

    def do_POST(self):
        self._answer(self._post)

    def _get(self):
        url = urlsplit(self.path)
        live = self.server.live
        if url.path == "/":
            if live:
                with live.lock:
                    page = render(live.state())
            else:
                page = self.server.page
            self._send(200, page.encode(), "text/html")
        elif url.path == "/record.html" and RECORDER.exists():
            self._send(200, RECORDER.read_bytes(), "text/html")
        elif url.path == "/api/state" and live:
            with live.lock:
                known = parse_qs(url.query).get("since", [""])[0]
                same = known == str(live.table.revision)
                body = {"version": live.table.revision} if same else live.state()
            self._send(200, body)
        elif url.path == "/api/session.jsonl" and live:
            with live.lock:
                lines = "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in live.table.events)
            self._send(200, lines.encode(), "application/x-ndjson",
                       Content_Disposition='attachment; filename="session.jsonl"')
        else:
            raise _Refused(404, "not found")

    def _body(self, limit: int = MAX_BODY) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise _Refused(415, "send application/json")
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            raise _Refused(411, "Content-Length is required")
        if int(length) > limit:
            raise _Refused(413, "too much data in one request")

        def no_constants(name):
            raise ValueError(name)
        try:
            body = json.loads(self.rfile.read(int(length)), parse_constant=no_constants)
        except (ValueError, RecursionError):
            raise _Refused(400, "the request is not valid JSON") from None
        if not isinstance(body, dict):
            raise _Refused(400, "send a JSON object")
        return body

    def _post(self):
        live = self.server.live
        path = urlsplit(self.path).path
        if not live or path not in ("/api/command", "/api/events"):
            raise _Refused(404, "not found")
        body = self._body()
        if path == "/api/command":
            text = body.get("text")
            if not isinstance(text, str) or len(text) > 2000:
                raise _Refused(400, "text must be a command")
            self._send(200, live.change(lambda t: t.command(text)))
        else:
            events = body.get("events")
            if not isinstance(events, list) or not events:
                raise _Refused(400, "events must be a list of events")
            self._send(200, live.change(lambda t: t.add_events(events)))


def make_server(events_path=None, port: int = 8765, rules: Rules | None = None, players: int | list[str] = 2,
                save=None, truth: dict[str, str] | None = None, demo: bool = False) -> ThreadingHTTPServer:
    """The server without starting it. Port 0 picks a free one."""
    page = render(replay_data(events_path, truth, demo=demo)) if events_path else None
    live = None if events_path else _Live(open_table(rules, players, save), save)
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.daemon_threads = True
    server.page = page
    server.live = live
    return server


def serve(events_path=None, port: int = 8765, rules: Rules | None = None, players: int | list[str] = 2,
          save=None, truth: dict[str, str] | None = None, demo: bool = False) -> None:
    """Replay a file, or without one open manual entry. Blocks until Ctrl-C."""
    with make_server(events_path, port, rules, players, save, truth, demo) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {address} (Ctrl-C to stop)")
        if demo:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
