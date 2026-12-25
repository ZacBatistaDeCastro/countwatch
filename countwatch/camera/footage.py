"""The `footage` command: a page that plays a table film with the reader's own boxes on it.

The film is read once, with the same code as the `camera` command. Every box, name and
confidence on the page is what the reader gave for that moment, mistakes included. The
page only plays it back beside the count, the bets and the scores.
"""

from __future__ import annotations

import base64
import json
import math
import re
import subprocess
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from .. import dashboard
from ..count import HI_LO, rank_index
from ..detector import Detector
from ..events import read_jsonl
from ..tracker import Tracker
from . import filmsetup
from . import table as tables
from .bets import to_bet
from .capture import open_source
from .layout import CARD_H, CARD_W, CHIP_D
from .markers import project
from .pipeline import CameraRun
from .reader import TableReader
from .run import fixed_view, get_layout, rules_of

STILL = 3                                       # pixels a box may move before it is written again


class Watched(CameraRun):
    """A CameraRun that also keeps what the reader saw in each frame, before any of it is believed."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.now: dict = {}

    def _look(self, zone, frame, h, want_chips):
        found = super()._look(zone, frame, h, want_chips)
        if found is not None:
            self.now[id(zone)] = found
        return found                    # None means nothing there has changed, so the last reading still stands

    def _clear(self, *zones):
        for z in zones:
            self.now.pop(id(z), None)
        return super()._clear(*zones)

    def boxes(self, scale: float) -> list[list]:
        """[kind, name, confidence in %, left, top, width, height] for everything in view, in pixels of the page's film.

        Kinds: 0 a low card, 1 a neutral one, 2 a high one, 3 a chip. The page colours the box by it.
        """
        h, out = self.finder.homography, []
        if h is None:
            return out
        for c in (c for z in (*self.zones.values(), *self.trays.values()) for c in self.now.get(id(z), ())):
            if hasattr(c, "rank"):
                kind = 1 - HI_LO[rank_index(c.rank)]
                name, sure = "10" if c.rank == "T" else c.rank, c.score * float(c.probs.max())
                a, half = np.deg2rad(c.up), (CARD_W / 2, CARD_H / 2)
            else:
                value = self.values.get(c.colour)
                kind, name = 3, "?" if value is None else f"{value:g}"
                sure, a, half = c.score * (float(c.probs.max()) if c.probs is not None else 1), 0, (CHIP_D / 2, CHIP_D / 2)
            turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            p = project(h, np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half @ turn + (c.x, c.y)) * scale
            (x, y), (u, v) = p.min(0), p.max(0)
            out.append([kind, name, round(100 * min(sure, 1)), round(float(x)), round(float(y)), round(float(u - x)), round(float(v - y))])
        for z in (*self.piles.circles.values(), *self.piles.lines.values()) if self.piles else ():
            if z.states and z.states[-1].piles and z.states[-1].start == z.since:       # not while something moves there
                b = to_bet(z.states[-1].piles, z.states[-1].end)
                out.append([3, f"{b.guess:g}?" if b.amount is None else f"{b.amount:g}", round(100 * b.confidence), *(round(v * scale) for v in b.box)])
        return out

    def seats(self, scale: float) -> dict[str, list[int]]:
        """Where each seat's label goes: the near edge of its betting area."""
        h = self.finder.homography
        return {f"P{s}": [round(float(v)) for v in project(h, [(z.x + z.w / 2, z.y + z.h)])[0] * scale] for s, z in self.layout.bets.items()}


def same(a: list, b: list) -> bool:
    return len(a) == len(b) and all(p[:2] == q[:2] and abs(p[2] - q[2]) < 4 and max(abs(m - n) for m, n in zip(p[3:], q[3:])) < STILL
                                    for p, q in zip(a, b))


def read(source, layout, rules, finder=None, table=None, mid_shoe=False, scale=1.0, reader=None, stacked=None, **clip):
    """Reads the film. Returns its events, the boxes as [seconds, boxes] whenever they change, and the seats."""
    run = Watched(open_source(source, **clip), layout, rules, reader or TableReader(), mid_shoe, finder=finder, table=table, stacked=stacked)
    events, frames, seats = [], [], {}
    said = 0.0
    for step in run.steps():
        events += step.events
        if step.t >= said + 60:
            said = step.t
            print(f"read {said / 60:.0f} min of film, {sum(e['type'] == 'round_end' for e in events)} rounds", flush=True)
        boxes = run.boxes(scale)
        if not frames or not same(frames[-1][1], boxes):
            frames.append([round(step.t, 2), boxes])
        if not seats and run.finder.homography is not None:
            seats = run.seats(scale)
    return events, frames, seats


def read_parts(source, layout, rules, finders, table=None, mid_shoe=False, scale=1.0, parts=None, cut=True, **options):
    """Reads only the stretches of play in `parts`, pairs of seconds. Each starts a new shoe; what lies between them is left out.

    A camera without markers can't see a shuffle, and dealers spread the decks face up between shoes.
    All times returned are those of the cut film, in which the parts follow one another, or with `cut` off those of the whole film.
    """
    if len(finders) not in (1, len(parts or [0])):
        raise ValueError("give --corners once, or once for each part of --play")
    if any(b > c for (_, b), (c, _) in zip(parts or (), (parts or ())[1:])):
        raise ValueError("the parts given to --play must follow one another")
    events, frames, seats, at = [], [], {}, 0.0
    for k, (start, end) in enumerate(parts or [(0.0, float("inf"))]):
        at = at if cut else start
        found, boxes, where = read(source, layout, rules, finders[min(k, len(finders) - 1)], table, mid_shoe and not k, scale, start=start, end=end, **options)
        if parts and not (mid_shoe and not k):      # whoever gave the times of play has seen that there is no shuffle in them
            found = [{**e, "only": True} if e["type"] == "shuffle" else e for e in found]
        events, frames, seats = join(events, found, at), frames + [[round(t + at, 2), b] for t, b in boxes], seats or where
        at += end - start
    return events, frames, seats


def join(events: list[dict], more: list[dict], at: float) -> list[dict]:
    """Adds a new shoe's events to earlier ones: later by `at` seconds, with rounds numbered on and nobody seated twice."""
    if not events:
        return [{**e, "t": round(e["t"] + at, 3)} if "t" in e else e for e in more]
    out, seated = list(events), set()
    for e in events:
        if e["type"] == "player_joined":
            seated.add(e["player"])
        elif e["type"] == "player_left":
            seated.discard(e["player"])
    played = sum(e["type"] == "round_end" for e in events)
    for e in more:
        if e["type"] == "table_open" or e["type"] == "player_joined" and e["player"] in seated:
            continue
        if e["type"] == "player_left":
            seated.discard(e["player"])
        e = {**e, "t": round(e.get("t", 0.0) + at, 3)}
        if e["type"] == "deal_start":
            e["round"] += played
        out.append(e)
    return out


def with_typed_bets(events: list[dict], typed: list[dict]) -> list[dict]:
    """Keeps the cards the camera read and takes bets, insurance and seats from a typed record, round by round in time."""
    starts, rounds, spots = [], [], {}
    bets: list[dict] = []
    for e in typed:
        if e["type"] == "player_joined":
            spots[e["spot"]] = e["player"]
        elif e["type"] == "player_left":
            spots = {s: p for s, p in spots.items() if p != e["player"]}
        elif e["type"] == "bet":
            bets.append(e)
            spots[e["spot"]] = e["player"]
        elif e["type"] == "deal_start":
            starts.append(e["t"])
            rounds.append((bets, [], dict(spots)))
            bets = []
        elif e["type"] == "insurance" and rounds:
            rounds[-1][1].append(e)
    out, joined, used, spots, late, dealt = [], set(), -1, {}, [], Counter()
    for e in events:
        if e["type"] in ("bet", "insurance", "player_joined", "player_left"):
            continue
        e = {k: v for k, v in e.items() if k != "unread"}
        if "player" in e:
            e["player"] = spots.get(e.get("spot"), e["player"])
        if e["type"] == "deal_start":
            k = bisect_right(starts, e["t"] + 1.5) - 1
            late, dealt = [], Counter()
            if k > used:                    # a round the camera split in two must not be bet on twice
                used, spots = k, rounds[k][2]
                for b in rounds[k][0]:
                    if b["player"] not in joined:
                        joined.add(b["player"])
                        out.append({"type": "player_joined", "player": b["player"], "spot": b["spot"], "t": e["t"]})
                    out.append({**b, "t": e["t"]})
                late = rounds[k][1]
            out.append(e)
            continue
        if e["type"] == "card":
            dealt[e["to"]] += 1
        # Insurance is settled once everyone has two cards and the dealer's ace shows, and before anyone plays.
        if late and (e["type"] in ("action", "round_end") or max(dealt["dealer"] - 1, *(n - 2 for to, n in dealt.items() if to != "dealer"), 0) > 0):
            out += [{**i, "t": e.get("t", 0.0)} for i in late]
            late = []
        out.append(e)
    return out


def times(events: list[dict]) -> tuple[list, list]:
    """When each step of dashboard._deals was seen, and when each round was over."""
    tracker, deals, when, ends = Tracker(strict=False), dashboard._Deals(), {}, []
    for e in events:
        t = e.get("t", 0.0)
        tracker.feed(e)
        deals.add(e, tracker)
        ends += [t] * (len(tracker.history) - len(ends))
        for s in (*(deals.rounds[-1] if deals.rounds else ()), *deals.steps):
            when.setdefault(id(s), t)
    return [[when[id(s)] for s in r] for r in deals.rounds], ends


def page_data(kept: dict) -> dict:
    """What the page shows, worked out from a reading file: the events, the boxes, and what was said about the film."""
    events = with_typed_bets(kept["events"], kept["typed"]) if kept["typed"] else kept["events"]
    tracker = Tracker(strict=False)
    for e in events:
        tracker.feed(e)
    steps, ends = times(events)
    return {"mode": "replay", "source": kept["name"], "table": None, "truth": kept["truth"] or None, "demo": True, "deals": dashboard._deals(events),
            **dashboard.session_data(tracker, Detector.load()),
            "film": {"steps": steps, "ends": ends, "typed": bool(kept["typed"]), **{k: kept[k] for k in ("size", "about", "links", "seats", "frames")}}}


def film_size(source, height: int) -> tuple[list[int], float]:
    """The size of the page's copy, and how much smaller that is than the original."""
    cap = cv2.VideoCapture(str(source))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not h:
        raise ValueError(f"cannot read {source} as video")
    scale = min(1.0, height / h)
    return [round(w * scale), round(h * scale)], scale


def shrink_film(source, out, height: int, quality: int, parts=None) -> None:
    """A small silent copy for the page, cut to `parts`. The reader has seen the original."""
    cut, ends = "", []
    if parts:                       # what lies before the first part and after the last is not even decoded
        first, last = parts[0][0], parts[-1][1]
        ends, parts = ["-ss", str(first), "-to", str(last)], [(a - first, b - first) for a, b in parts]
    if parts:                       # each frame keeps its own time, less the gaps, as phones film at an uneven rate
        gaps = "+".join(f"gte(T,{a})*{a - b}" for (a, _), b in zip(parts, [0, *(b for _, b in parts)]))
        cut = "select='" + "+".join(f"gte(t,{a})*lt(t,{b})" for a, b in parts) + f"',setpts='PTS-({gaps})/TB',"
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", *ends, "-i", str(source), "-map", "0:v:0", "-map_metadata", "-1", "-map_chapters", "-1", "-an",
                        "-vf", f"{cut}hqdn3d=3:2:6:4,scale=-2:'min({height},ih)'", "-c:v", "libx264", "-preset", "slow", "-crf", str(quality), "-g", "96",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    except FileNotFoundError:
        raise ValueError("ffmpeg is not installed, and the page's copy of the film is made with it") from None
    except subprocess.CalledProcessError:
        raise ValueError(f"ffmpeg could not make a copy of {source}") from None


def write_page(out: Path, embed: bool = False) -> dict:
    """Writes the page from the reading and the film that lie beside it."""
    data, film = page_data(json.loads(reading_of(out).read_text(encoding="utf-8"))), out.with_suffix(".mp4")
    data["film"]["src"] = "" if embed else quote(film.name)
    html = dashboard.render(data)
    if embed:
        tag = '<script type="application/json" id="session">'       # ahead of the page's own script, which looks for it at once
        assert html.count(tag) == 1
        html = html.replace(tag, f'<script type="text/plain" id="film-file">{base64.b64encode(film.read_bytes()).decode()}</script>\n{tag}')
    out.write_text(html, encoding="utf-8")
    return data


def reading_of(page: Path) -> Path:
    return page.with_suffix(".reading.json")


def pairs(items) -> dict[str, str]:
    bad = [i for i in items if "=" not in i]
    if bad:
        raise ValueError(f"{bad[0]!r} should look like NAME=TEXT")
    return dict(i.split("=", 1) for i in items)


def safe(address: str) -> str:
    """A page beside this one or a web address, never something a browser would run."""
    if not re.fullmatch(r"https?://[^\s\x00-\x1f]+|[\w./%#?=&-]+", address) or address.startswith("//"):
        raise ValueError(f"--link: {address!r} should be a page beside this one or an https address")
    return address


def typed_record(path, parts=None) -> list[dict]:
    """The bets typed in for a film, with times on the film's own clock moved to that of the cut film."""
    events = list(read_jsonl(path))
    if any("t" not in e for e in events if e["type"] == "deal_start"):
        raise ValueError(f"{path} has no times, so its bets can't be matched to the film. Each deal_start needs a \"t\" in seconds")
    if not parts:
        return events

    def moved(t):
        at = 0.0
        for a, b in parts:
            if t <= b:
                return round(at + max(t - a, 0.0), 3)
            at += b - a
        return round(at, 3)
    return [{**e, "t": moved(e["t"])} if "t" in e else e for e in events]


def spell(text: str, what="--play", example="112-898, in seconds") -> tuple[float, float]:
    try:
        start, end = (float(v) for v in text.split("-"))
    except ValueError:
        start = end = 0.0
    if not 0 <= start < end < math.inf:
        raise ValueError(f"{what} {text!r} should look like {example}")
    return start, end


def run(a) -> None:
    out = Path(a.out)
    if out.suffix.lower() not in (".html", ".htm"):
        raise ValueError(f"--out {a.out!r} should end in .html")
    if not out.parent.is_dir():
        raise ValueError(f"the folder {out.parent} does not exist")
    film, reading = out.with_suffix(".mp4"), reading_of(out)
    if a.source:
        if film.resolve() == Path(a.source).resolve():
            raise ValueError(f"the page's copy of the film would overwrite {a.source}. Choose another --out")
        setup = filmsetup.ready(a.setup, a.source, a.corners, a.play, a.layout != "home_2p") if a.setup else None
        layout = setup.layout() if setup else get_layout(a.layout)
        low, high = map(int, spell(a.limits, "--limits", "25-500")) if a.limits else (None, None)
        rules = rules_of(a, min_bet=low, max_bet=high)
        said = dict(name=Path(a.source).name, about=a.about, truth=pairs(a.truth), links={k: safe(v) for k, v in pairs(a.link).items()})
        size, scale = film_size(a.source, a.height)
        parts = [tuple(s) for s in setup.shoes] if setup else [spell(p) for p in a.play] or None
        said["typed"] = typed_record(a.typed_bets, parts) if a.typed_bets else []
        finders = [setup.finder(s) for s, _ in parts] if setup else [fixed_view(c, layout) for c in a.corners] or [None]
        events, frames, seats = read_parts(a.source, layout, rules, finders, tables.load(a.table) if a.table else None, a.mid_shoe, scale, parts,
                                           stacked=a.stacked)
        if not any(f for _, f in frames):
            raise ValueError("nothing was read in this film. Try `camera FILM --check view.jpg` first")
        ready = out.with_suffix(".new.mp4")         # an earlier page stays whole if this fails
        try:
            shrink_film(a.source, ready, a.height, a.quality, parts)
            ready.replace(film)
        finally:
            ready.unlink(missing_ok=True)
        reading.write_text(json.dumps({**said, "size": size, "seats": seats, "events": events, "frames": frames}, separators=(",", ":")), encoding="utf-8")
    elif not (reading.exists() and film.exists()):
        raise ValueError(f"name the film to read. Without one, {film.name} and {reading.name} must lie beside {out}")
    data = write_page(out, a.embed)
    boxes = sum(len(f) for _, f in data["film"]["frames"])
    print(f"{len(data['rounds'])} rounds, {boxes} boxes. Film {film.stat().st_size / 1e6:.1f} MB, page {out.stat().st_size / 1e6:.1f} MB")
    for p in data["players"]:
        print(f"{p['player']}: score {p['score']:.0f}, " + (f"over the alert line at hand {p['alert_hand']}, {p['flag']}" if p["alert_hand"] else "no alert"))
    if data["left_out"]:
        print(f"NOTE: {data['left_out']}")
    print(f"Wrote {out}" + ("" if a.embed else f". It plays {film.name}, so keep the two in one folder"))
