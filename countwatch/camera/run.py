"""The `camera` command: a table video or live camera, scored as it plays."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2

from .. import dashboard
from ..events import write_jsonl
from ..manual import ManualTable, _status, state_word
from ..rules import PRESETS as RULES
from . import decktest
from . import layout as layouts
from .capture import open_source, recording_id
from .markers import FixedView, project
from .pipeline import CameraRun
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


def get_layout(name: str) -> layouts.Layout:
    if name in layouts.PRESETS:
        return layouts.PRESETS[name]()
    if Path(name).is_file():
        return layouts.load(name)
    raise ValueError(f"unknown layout {name!r}: use {', '.join(layouts.PRESETS)} or a layout file")


def fixed_view(text, layout):
    if not text:
        return None
    try:
        return FixedView(layout, [[float(v) for v in p.split(",")] for p in text.split()])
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
    layout = get_layout(a.layout)
    finder = fixed_view(a.corners, layout)
    table = tables.load(a.table) if a.table else None
    if table and not table.has("top"):
        raise ValueError(f"{a.table} has no photos of chips from above, which is what this camera sees")
    for line in table.problems() if table else ():
        print(f"NOTE from {a.table}: {line}")
    if a.deck_test:
        good, lines = decktest.report(decktest.deck_test(a.source, layout, finder))
        print("\n".join(lines))
        sys.exit(0 if good else 1)
    if a.check:
        check(a.source, layout, a.check, finder, table=table)
        return
    rules = RULES[a.rules].with_(**({"decks": a.decks} if a.decks else {}))
    camera = CameraRun(open_source(a.source, realtime=a.realtime), layout, rules, TableReader(), a.mid_shoe, preview=bool(a.show),
                       finder=finder, table=table)
    steps = camera.steps()
    opening = next(steps).events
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
        for step in steps:
            for w in step.status.get("warnings") or ():
                # Chips come and go every round, so a warning about one is not repeated each time.
                if step.t - said.get(w, -AGAIN) >= AGAIN if "table file" in w else w not in warned:
                    print(f"{step.t:7.1f}s  WARNING: {w}")
                    said[w] = step.t
            warned = step.status.get("warnings") or ()
            if not step.events:
                continue
            raw += step.events
            before = live.table.round_revision
            with live.lock:
                live.table.add_events(step.events)
            if live.table.round_revision != before and any(e["type"] == "round_end" for e in step.events):
                report(live, step.t, alerted)
                write_jsonl(live.table.events, a.save)
    except KeyboardInterrupt:
        print()
    write_jsonl(live.table.events, a.save)
    print(f"Saved {len(live.table.tracker.history)} rounds in {a.save}. To step through them: python -m countwatch replay {a.save}")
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
        for player, bet in last["bets"].items():
            a = live.detector.assess(table.tracker.logs[player], table.rules.decks)
            print(f"          {player} bet {bet:g} at true count {last['tc_before']:+.1f}: score {a.score:.0f}, "
                  f"{state_word(a, live.detector.min_hands)}")
            if a.alert and player not in alerted:
                alerted.add(player)
                print(f"          ALERT for {player}. A person should review this:")
                for r in a.reasons:
                    print(f"            - {r}")
