"""The `camera` command: a table video or live camera, scored as it plays."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from .. import dashboard
from ..events import write_jsonl
from ..manual import ManualTable, _status, state_word
from ..edge import alert_word
from ..monitor import seen_betting
from ..rules import named_rules
from . import decktest, filmsetup
from . import layout as layouts
from .capture import is_camera, on_the_side, open_source, recording_id
from .markers import FixedView, project
from .pipeline import CameraRun
from . import profile as profiles
from . import table as tables
from .reader import TableReader

PICTURE = """<section class="panel" aria-label="Camera"><img id="camera" alt="What the camera sees" style="display:block;width:100%;">
<script>(()=>{const i=document.getElementById("camera"),next=()=>{i.src="/camera.jpg?"+Date.now()};
i.onload=()=>setTimeout(next,250);i.onerror=()=>setTimeout(next,1500);next()})()</script></section>"""

AGAIN = 120.0       # seconds before the same warning is printed again


def camera_page(html: str) -> str:
    """The operator page with the camera's picture on top."""
    for old, new in (("img-src data:", "img-src 'self' data:"), ('manual ? "manual entry"', 'manual ? "camera"'), ('<div class="side">', '<div class="side">' + PICTURE)):
        if old not in html:
            raise RuntimeError(f"dashboard.html changed: {old} is gone")
        html = html.replace(old, new, 1)
    return html


class _Handler(dashboard._Handler):
    def _get(self):
        if self.path.split("?")[0] == "/camera.jpg":
            jpeg = self.server.camera.snapshot_jpeg()
            if jpeg is None:
                raise dashboard._Refused(404, "no picture yet")
            self._send(200, jpeg, "image/jpeg")
            return
        super()._get()

    def _send(self, status, body, kind="application/json", **headers):
        if kind == "text/html":
            body = camera_page(body.decode()).encode()
        super()._send(status, body, kind, **headers)


class KnownTable(CameraRun):
    """A camera run that starts with what a profile knows about the table, collects one for the next game, or both."""

    def __init__(self, *a, known: profiles.Profile | None = None, learner: profiles.Learner | None = None, **k):
        super().__init__(*a, **k)
        self.known, self.learner = known, learner
        if known:
            self.trust = known.trust()

    def _pile_reader(self, frame, h):
        reader = super()._pile_reader(frame, h)
        if self.known:
            self.known.fill(reader, frame)
        return reader

    def _see(self, t, frame):
        sight = super()._see(t, frame)
        if self.learner and self.finder.homography is not None:
            self.learner.see(t, frame, self.finder.homography, self.piles)
        return sight


SEARCH = 20.0       # seconds of pictures in which a known table must be found


def find_table(known: profiles.Profile, source) -> np.ndarray:
    """Where the table's corners are, from the first picture that shows enough of it. Hands and cards may hide it at first."""
    pictures, tried = open_source(source, max_fps=1), None
    try:
        for t, frame in pictures:
            try:
                return known.find(frame)
            except ValueError as err:
                tried = err
            if t > SEARCH:
                break
    finally:
        pictures.close()
    raise ValueError(f"{tried or 'no picture came'}. Set this table up first, see docs/LIVE_VIDEO.md")


def get_layout(name: str) -> layouts.Layout:
    if name in layouts.PRESETS:
        return layouts.PRESETS[name]()
    if Path(name).is_file():
        return layouts.load(name)
    raise ValueError(f"unknown layout {name!r}: use {', '.join(layouts.PRESETS)} or a layout file")


def rules_of(a, **more):
    """The table's rules as given on the command line."""
    if a.burn is not None and not 0 <= a.burn <= 52:
        raise ValueError(f"--burn {a.burn} should be a number of cards")
    given = {"decks": a.decks, "penetration": a.dealt, "burn_cards": a.burn, **more}
    return named_rules(a.rules).with_(**{k: v for k, v in given.items() if v is not None})


def fixed_view(text, layout):
    if not text:
        return None
    try:
        corners = [[float(v) for v in p.split(",")] for p in text.split()]
        if not np.isfinite([v for p in corners for v in p]).all():
            raise ValueError("every corner needs two numbers")
        return FixedView(layout, corners)
    except ValueError as err:
        raise ValueError(f"--corners: {err}") from None


def check(source, layout, out, finder=None, seconds: float = 4.0, table=None) -> None:
    """Draws the zones and what was read over one picture, and says what is wrong with the view."""
    camera = CameraRun(open_source(source), layout, preview=True, finder=finder, table=table)
    last, best = None, 0
    for step in camera.steps():
        best = max(best, len(camera.finder.visible))
        if camera.finder.homography is not None and step.t:
            last = camera.finder.homography
        if step.t > seconds:
            break
    if last is None:
        raise ValueError("no table marker was found. Are all four in view, flat and in focus?")
    im = cv2.imdecode(_bytes(camera.snapshot_jpeg()), 1)
    a, b = project(last, [layout.dealer.centre, (layout.dealer.centre[0] + layouts.CARD_W, layout.dealer.centre[1])])
    card = float(((a - b) ** 2).sum() ** .5)
    f = im.shape[1] / camera.frame_width if camera.frame_width > im.shape[1] else 1.0
    for z in (layout.dealer, *layout.spots.values(), *layout.bets.values()):
        p = project(last, [(z.x, z.y), (z.x + z.w, z.y), (z.x + z.w, z.y + z.h), (z.x, z.y + z.h)]) * f
        cv2.polylines(im, [p.astype("int32")], True, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), im)
    print(("Fixed camera, no markers." if finder else f"{best} of {len(layout.markers)} markers seen.") + f" A card is {card:.0f} pixels wide"
          + (": too few. Move closer or film in a higher resolution." if card < 80 else "."))
    print(f"Wrote {out}. The white boxes must sit where the cards and chips will lie.")


def _bytes(jpeg):
    import numpy as np
    return np.frombuffer(jpeg, np.uint8)


def run(a) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)         # scores must show at once, also in a log file
    profile = profiles.load(a.profile) if a.profile else None
    if profile and (a.setup or a.table or a.layout != "home_2p"):
        raise ValueError("--profile already holds the table map and the chips, so leave out --setup, --layout and --table")
    setup = filmsetup.ready(a.setup, a.source, a.corners, a.layout != "home_2p") if a.setup else None
    layout = profile.layout if profile else setup.layout() if setup else get_layout(a.layout)
    finder = setup.finder(setup.shoes[0][0]) if setup else fixed_view(a.corners, layout)
    if profile and finder is None:
        finder = profiles.KnownView(profile, find_table(profile, a.source))
        print("This is the table of the profile. Found it by the print on its cloth.")
    table = profile.chips if profile else tables.load(a.table) if a.table else None
    if table and not table.has("top"):
        raise ValueError(f"{a.table or a.profile} has no photos of chips from above, which is what this camera sees")
    for line in table.problems() if table else ():
        print(f"NOTE from {a.table or a.profile}: {line}")
    if a.deck_test:
        good, lines = decktest.report(decktest.deck_test(a.source, layout, finder))
        print("\n".join(lines))
        sys.exit(0 if good else 1)
    if a.check:
        check(a.source, layout, a.check, finder, table=table)
        return
    rules = rules_of(a)
    pictures = filmsetup.frames(a.source, setup, lambda: camera, open_source, realtime=a.realtime) if setup else open_source(a.source, realtime=a.realtime)
    stacked = a.stacked or (profile.stacked if profile else None)
    options = {"preview": bool(a.show), "finder": finder, "table": table, "stacked": stacked, "live": a.realtime or is_camera(a.source)}
    learner = profiles.Learner(layout, table, stacked) if a.learn else None
    if profile or learner:
        camera = KnownTable(pictures, layout, rules, TableReader(), a.mid_shoe, known=profile, learner=learner, **options)
    else:
        camera = CameraRun(pictures, layout, rules, TableReader(), a.mid_shoe, **options)
    steps = camera.steps()

    def known(events):          # a person has confirmed where each shoe of the film starts and ends
        return [{**e, "only": True} if setup and e["type"] == "shuffle" else e for e in events]
    opening = known(next(steps).events)
    opening[0]["recording"] = recording_id(a.source)
    live = dashboard._Live(ManualTable(events=opening), a.save)
    if a.show:
        server = dashboard.ThreadingHTTPServer(("127.0.0.1", a.show), _Handler)
        server.daemon_threads, server.live, server.camera, server.page = True, live, camera, None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Open http://127.0.0.1:{server.server_port}/ to watch. Corrections can be typed there.")
    if Path(a.save).exists():
        Path(a.save).replace(f"{a.save}.old")
        print(f"{a.save} existed. The old one is now {a.save}.old")
    raw, warned, said, alerted = list(opening), (), {}, set()
    try:
        for step in on_the_side(steps):
            for w in step.status.get("warnings") or ():
                # Chips come and go every round, so a warning about one is not repeated each time.
                if step.t - said.get(w, -AGAIN) >= AGAIN if "table file" in w else w not in warned:
                    print(f"{step.t:7.1f}s  WARNING: {w}")
                    said[w] = step.t
            warned = step.status.get("warnings") or ()
            if not step.events:
                continue
            events = known(step.events)
            raw += events
            before = live.table.round_revision
            with live.lock:
                live.table.add_events(events)
            if live.table.round_revision != before and any(e["type"] == "round_end" for e in events):
                report(live, step.t, alerted)
                write_jsonl(live.table.events, a.save)
    except KeyboardInterrupt:
        print()
    write_jsonl(live.table.events, a.save)
    print(f"Saved {len(live.table.tracker.history)} rounds in {a.save}. To step through them: python -m countwatch replay {a.save}")
    if live.table.tracker.left_out():
        print(f"NOTE: {live.table.tracker.left_out()}")
    if learner:
        learner.profile().save(a.learn)
        print(f"Wrote {a.learn}. Next time at this table: --profile {a.learn}. It holds pictures of the table, so keep it as private as the film.")
    if live.table.events != raw:
        write_jsonl(raw, f"{a.save}.uncorrected")
    if a.show:
        try:
            input("The page stays open. Press Enter to stop.\n")
        except (EOFError, KeyboardInterrupt):
            pass


def report(live, t: float, alerted: set) -> None:
    table = live.table
    with live.lock:
        last = table.tracker.history[-1]
        print(f"{t:7.1f}s  round {last['round'] + 1}: {_status(table).strip()}")
        for w in table.tracker.warnings:
            if w["round"] == last["round"]:
                print(f"          WARNING: {w['text']}")
        for player, bet in seen_betting(table.tracker).items():
            a = live.detector.assess(table.tracker.logs[player], table.rules)
            print(f"          {player} bet {'unread' if bet is None else format(bet, 'g')} at true count {last['tc_before']:+.1f}: {a.points}, "
                  f"{state_word(a, live.detector.min_hands)}")
            if a.alert and (player, a.flag) not in alerted:       # said once for each name an alert is given
                alerted.add((player, a.flag))
                print(f"          {alert_word(a.level)}: {player}, {a.flag}. A person should review this:")
                for r in a.reasons:
                    print(f"            - {r}")
