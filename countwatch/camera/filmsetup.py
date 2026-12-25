"""The setup of one film or fixed camera: table map, view, shoes, and what a person still has to confirm.

`autosetup.find` makes one from a film. A person looks it over on the page that `autosetup` opens
(`review`), and `camera` and `footage` take it with --setup.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .layout import Layout, Zone
from .markers import FixedView, project

DEALER = 56.0                       # mm above and below the middle of the dealer's first card
LONG = 320.0                        # mm to either side of that card, room for six cards in a row
WIDE = 150.0                        # mm to the side that a hand gets at most
MARGIN = 20.0                       # mm around the zones
NO_TIME = 15.0                      # seconds in which nobody can shuffle a shoe


@dataclass
class Place:
    """One seat. All in mm from the middle of the dealer's first card, x to the right and y towards the players."""
    hand: list[float]
    bet: list[float]                # middle x, y and radius
    printed: bool = True            # the betting place was seen on the felt, not guessed
    share: float = 1.0              # of the rounds in which it had cards


@dataclass
class View:
    """Where the camera stood from `start` on. `to_px` goes from mm, as above, to px of the film."""
    start: float
    end: float
    to_px: list[list[float]]


@dataclass
class Question:
    about: str                      # "table", "seat 2", "bet 2", "shuffle", "shuffles", "shoe 3", "play", "no round"
    text: str
    t: float = 0.0                  # the moment in the film that shows it best
    until: float = 0.0
    guess: str = "yes"              # what was assumed
    answer: str = ""


@dataclass
class FilmSetup:
    film: str                       # the recording's id, see capture.recording_id
    size: list[int]
    row: list[float]                # mm, how far the dealer's cards reach to either side
    seats: list[Place]
    views: list[View]
    shoes: list[list[float]]        # start and end of play, seconds on the film's own clock
    questions: list[Question] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checked: bool = False           # a person has looked at it

    # -- what the reader needs
    def _origin(self) -> tuple[float, float]:
        zones = [self._dealer(), *self._spots().values(), *self._bets().values()]
        return min(z.x for z in zones) - MARGIN, min(z.y for z in zones) - MARGIN

    def _dealer(self) -> Zone:
        left, right = min(self.row[0], -LONG), max(self.row[1], LONG)
        return Zone(left, -DEALER, right - left, 2 * DEALER)

    def _spots(self) -> dict[int, Zone]:
        out, xs, dealer = {}, [s.hand[0] for s in self.seats], self._dealer()
        for i, s in enumerate(self.seats):
            x = xs[i]
            right = min((xs[i - 1] + x) / 2, x + WIDE) if i else x + max(110.0, min(WIDE, (x - xs[1]) / 2 if len(xs) > 1 else WIDE))
            left = max((xs[i + 1] + x) / 2, x - WIDE) if i + 1 < len(xs) else x - max(110.0, min(WIDE, (xs[i - 1] - x) / 2 if i else WIDE))
            # Hands at the ends of the table run up beside the dealer's cards.
            beside = i in (0, len(xs) - 1) and abs(x) > 150
            top = min(dealer.y + dealer.h, s.hand[1] - 50) if not beside else -20.0
            bottom = s.bet[1] - .2 * s.bet[2]
            out[i + 1] = Zone(left, top, right - left, max(bottom, s.hand[1] + 45) - top)
        return out

    def _bets(self) -> dict[int, Zone]:
        return {i + 1: Zone(s.bet[0] - s.bet[2], s.bet[1] - s.bet[2], 2 * s.bet[2], 2 * s.bet[2]) for i, s in enumerate(self.seats)}

    def layout(self, name: str = "film", chips: dict[str, float] | None = None) -> Layout:
        x, y = self._origin()

        def move(z):
            return Zone(round(z.x - x, 1), round(z.y - y, 1), round(z.w, 1), round(z.h, 1))
        spots, bets = ({s: move(z) for s, z in zones.items()} for zones in (self._spots(), self._bets()))
        dealer = move(self._dealer())
        everything = [dealer, *spots.values(), *bets.values()]
        return Layout(name, max(z.x + z.w for z in everything) + MARGIN, max(z.y + z.h for z in everything) + MARGIN, 10, {}, dealer, spots, bets, dict(chips or {}))

    def view_at(self, t: float) -> View:
        return next((v for v in reversed(self.views) if t >= v.start), self.views[0])

    def corners(self, t: float) -> np.ndarray:
        """Where the layout's corners are in the picture at that time, as --corners takes them."""
        layout, (x, y) = self.layout(), self._origin()
        w, h = layout.width, layout.height
        return project(np.array(self.view_at(t).to_px), [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])

    def finder(self, t: float) -> "FollowedView":
        return FollowedView(self.layout(), self.corners(t))

    def circles(self, t: float) -> dict[int, tuple[float, float, float, float]]:
        """The betting places as they look in the picture: middle, half width and half height in px."""
        h, out = np.array(self.view_at(t).to_px), {}
        for i, s in enumerate(self.seats):
            x, y, r = s.bet
            c, side, near = project(h, [(x, y), (x + r, y), (x, y + r)])
            out[i + 1] = (*map(float, c), float(np.hypot(*(side - c))), float(np.hypot(*(near - c))))
        return out

    # -- what a person has to do
    def open(self) -> list[Question]:
        return [q for q in self.questions if not q.answer]

    def refuse(self, where) -> None:
        if not self.checked:
            lines = "\n".join(f"  - {q.text}" for q in self.open()) or "  - Is all of it right?"
            raise ValueError(f"nobody has confirmed these guesses yet:\n{lines}\nLook at them with: python -m countwatch autosetup FILM --review {where}")

    # -- files
    def to_dict(self) -> dict:
        return {"countwatch_setup": 1, **asdict(self)}

    def save(self, path) -> None:
        path = Path(path)
        new = path.with_name(path.name + ".new")
        new.write_text(json.dumps(self.to_dict(), indent=1, allow_nan=False), encoding="utf-8")
        os.replace(new, path)


def _numbers(values, n: int | None = None) -> list[float]:
    if not isinstance(values, (list, tuple)) or n is not None and len(values) != n:
        raise ValueError
    out = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(out) != len(values) or not all(map(math.isfinite, out)):
        raise ValueError
    return out


def seats_from(items) -> list[Place]:
    """Checked, and in playing order: spot 1 is on the dealer's left, which is the right of the picture."""
    seats = []
    for p in items:
        hand, bet = _numbers(p["hand"], 2), _numbers(p["bet"], 3)
        if not 15 <= bet[2] <= 200:
            raise ValueError("a betting place should be 15 to 200 mm from its middle to its edge")
        if max(map(abs, hand + bet)) > 3000 or bet[1] <= hand[1]:
            raise ValueError("a betting place must lie beyond its cards, seen from the dealer")
        seats.append(Place(hand, bet, bool(p.get("printed", True)), float(p.get("share", 1.0))))
    if not 1 <= len(seats) <= 9:
        raise ValueError("a table needs 1 to 9 seats")
    seats.sort(key=lambda s: -s.hand[0])
    if any(a.hand[0] - b.hand[0] < 50 for a, b in zip(seats, seats[1:])):
        raise ValueError("two seats lie on top of each other")
    return seats


def shoes_from(items) -> list[list[float]]:
    shoes = sorted(_numbers(s, 2) for s in items)
    if not shoes or any(not 0 <= a < b for a, b in shoes) or any(b > c for (_, b), (c, _) in zip(shoes, shoes[1:])):
        raise ValueError("each shoe needs a start before its end, and shoes must not overlap")
    return shoes


def load(path) -> FilmSetup:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["countwatch_setup"] != 1:
            raise ValueError
        views = [View(*_numbers([v["start"], v["end"]]), [_numbers(r, 3) for r in v["to_px"]]) for v in d["views"]]
        if not views or any(len(v.to_px) != 3 for v in views):
            raise ValueError
        return FilmSetup(str(d["film"]), [int(v) for v in _numbers(d["size"], 2)], _numbers(d["row"], 2), seats_from(d["seats"]), views,
                         shoes_from(d["shoes"]), [Question(**q) for q in d["questions"]], [str(n) for n in d["notes"]], d["checked"] is True)
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ValueError(f"{path} is not a setup file. Make one with: python -m countwatch autosetup FILM") from None


# -- while it runs ------------------------------------------------------------

class FollowedView(FixedView):
    """A fixed camera that may be bumped. The table's print is watched, and the view moves along with it.

    The first pictures show where the table is while the given corners still hold.
    """
    LEARN, EVERY, AGREE = 25, 15, 3         # pictures to learn from, frames between looks, looks that must agree

    def __init__(self, layout: Layout, corners):
        super().__init__(layout, corners)
        self.first, self.frames, self.learnt = self.homography, 0, []
        self.edge = layout.width, layout.height
        self.steady, self.last, self.now = None, [], np.zeros(8)

    def update(self, frame):
        from .autosetup import MOVED, WIDTH, Steady, _small
        self.moved = 0.0
        self.frames += 1
        if self.frames % self.EVERY:
            return self.homography
        grey = cv2.cvtColor(_small(frame), cv2.COLOR_BGR2GRAY)
        if self.steady is None:
            self.learnt.append(grey)
            if len(self.learnt) == self.LEARN:
                self.steady, self.learnt = Steady(np.median(self.learnt, 0).astype(np.uint8)), []
            return self.homography
        m = self.steady.move(grey)
        if m is None:
            return self.homography
        self.last = [*self.last, self.steady.shift(m)][-self.AGREE:]
        new = np.median(self.last, 0)
        off = np.abs(np.array(self.last) - self.now).max(1)
        if len(self.last) == self.AGREE and off.min() > MOVED and np.abs(np.array(self.last) - new).max() < MOVED:
            back = max(1.0, frame.shape[1] / WIDTH)
            m, _ = cv2.estimateAffine2D(self.steady.anchors, self.steady.anchors + new.reshape(4, 2))
            m = np.vstack([m, [0, 0, 1]])
            m[:2, 2] *= back
            old, self.now = self.homography, new
            self.homography = m @ self.first
            middle = [(self.edge[0] / 2, self.edge[1] / 2)]
            self.moved = float(np.hypot(*(project(self.homography, middle) - project(old, middle))[0]))
        return self.homography


# -- the page on which a person looks it over ---------------------------------

PAGE = Path(__file__).with_name("autosetup.html")


def split(shoes: list[list[float]], start: float, end: float) -> list[list[float]]:
    """The shoe that holds the pause from `start` to `end` becomes two. Bets for the next round are down before `end`."""
    out = []
    for a, b in shoes:
        out += [[a, start + 3], [max(start + 3, end - 10), b]] if a < start and end < b else [[a, b]]
    return out


def join(shoes: list[list[float]], start: float, end: float) -> list[list[float]]:
    """The two shoes that end and begin within that pause become one."""
    out = []
    for a, b in shoes:
        if out and start - 1 <= out[-1][1] and a <= end + 1:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _covers(shoe, q: Question) -> bool:
    slack = 1.0 if q.until - q.t > 2.5 else -.1         # a shuffle that was cut out of the film takes no time, and lies in neither shoe beside it
    return shoe[0] <= q.t + slack and q.until - slack <= shoe[1]


def _said(q: Question) -> str:
    return q.answer or q.guess


def _play(q: Question) -> bool:
    return _said(q) == ("yes" if q.about == "play" else "no")


def _fill(shoes, start, end):
    """All of it is play in one shoe, together with the shoes that touch it."""
    near = [s for s in shoes if s[0] <= end and s[1] >= start]
    return sorted([*(s for s in shoes if s not in near), [min([start, *(s[0] for s in near)]), max([end, *(s[1] for s in near)])]])


def _clear(shoes, start, end):
    """None of it is play. What lies on either side is a shoe of its own."""
    return [p for a, b in shoes for p in ([a, min(b, start)], [max(a, end), b]) if p[0] < p[1]]


def _settle(setup: FilmSetup, changed: Question) -> list[list[float]]:
    """The shoes, after a new answer about a few rounds that may be no play, or about a pause that was taken for a shuffle.

    Such rounds have a pause on either side, and the answers about all three decide together. Shoes elsewhere stay as they are."""
    few = [q for q in setup.questions if q.about == "play" or q.about == "no round" and _play(q)]
    pauses = [q for q in setup.questions if q.about == "shuffle" and q.guess == "yes"]

    def beside(q, others):
        return [o for o in others if abs(o.until - q.t) < 1 or abs(o.t - q.until) < 1]

    def counts(q):                  # rounds in a shoe that goes on at both sides stay in it, whatever they were
        around = beside(q, pauses)
        return _play(q) or len(around) == 2 and all(_said(p) == "no" for p in around)
    pieces = [changed] if changed in few else beside(changed, few)
    gaps = [p for p in pauses if p is changed or any(p in beside(q, pauses) for q in pieces)]
    joined = [p for p in gaps if _said(p) == "no" and all(map(counts, beside(p, few)))]
    shoes = [list(s) for s in setup.shoes]
    for q in [q for q in pieces if not counts(q)] + [p for p in gaps if p not in joined]:
        shoes = _clear(shoes, q.t, q.until)
    for q in filter(counts, pieces):
        shoes = shoes if any(a <= q.t and q.until <= b for a, b in shoes) else _fill(shoes, q.t, q.until)
    for p in joined:
        left, right = [s[1] for s in shoes if s[0] < p.t], [s[0] for s in shoes if s[1] > p.until]
        shoes = _fill(shoes, min(p.t, max(left, default=p.t)), max(p.until, min(right, default=p.until)))
    return shoes_from(shoes)


def _put_back(setup: FilmSetup, q: Question) -> None:
    """Rounds that were left out become a stretch of their own. Whether the cards were shuffled beside it is not known, so that is asked."""
    if any(_covers(s, q) for s in setup.shoes):
        return
    before, after = max((b for a, b in setup.shoes if a < q.t), default=0.0), min((a for a, _ in setup.shoes if a >= q.t), default=math.inf)
    q.t, q.until = max(q.t, before), min(q.until, after)
    if q.t >= q.until:
        raise ValueError("a shoe ends or begins in the middle of that. Set its times so that all of it lies inside")
    setup.shoes = _fill(setup.shoes, q.t - (q.t - before if 0 < before and q.t - before < NO_TIME else 0), after if after - q.until < NO_TIME else q.until)
    for a, b in ((before, q.t), (q.until, after)):
        if a > 0 and b < math.inf and b - a >= NO_TIME:
            setup.questions.append(Question("shuffle", f"You said that there was play from {q.t:.0f} to {q.until:.0f} s. Were the cards shuffled between {a:.0f} and {b:.0f} s?", a, b))


def _leave_out(setup: FilmSetup, q: Question) -> None:
    """The reverse, with what was asked because of it."""
    for p in [p for p in setup.questions if p.about == "shuffle" and (p.until == q.t or p.t == q.until)]:
        setup.shoes = _clear(setup.shoes, p.t, p.until)
        setup.questions.remove(p)
    setup.shoes = shoes_from(_clear(setup.shoes, q.t, q.until))


def _contradiction(setup: FilmSetup) -> str | None:
    """Where the shoes do not fit what a person has said about them."""
    for q in setup.questions:
        if q.about == "shuffle" and q.answer == "yes" and any(_covers(s, q) for s in setup.shoes):
            return f"you said the cards were shuffled between {q.t:.0f} and {q.until:.0f} s, but one shoe runs on through it. Split that shoe, or answer No"
        played = q.about == "play" and q.answer == "yes" or q.about == "no round" and q.answer == "no"
        if played and not any(_covers(s, q) for s in setup.shoes):
            return f"set the shoes' times so that {q.t:.0f} to {q.until:.0f} s lies inside one, as you said it was a round"
        if q.about == "shuffles" and q.answer == "no":
            return "a shuffle is still missing. Go to the moment of the shuffle, press Split at the picture, and then answer Yes to whether every shuffle is marked"
    for a, b in zip(setup.shoes, setup.shoes[1:]):
        between = [q for q in setup.questions if q.about == "shuffle" and a[1] - 1 <= q.t and q.until <= b[0] + 1]
        if between and all(q.answer == "no" for q in between):
            return f"you said the cards were not shuffled between {a[1]:.0f} and {b[0]:.0f} s, but a new shoe starts there. Make it one shoe, or answer Yes"
    return None


def change(setup: FilmSetup, body: dict) -> None:
    """What the page asks for. Whatever changes has been seen by a person, but only `checked` settles the whole."""
    try:
        if "seats" in body:
            setup.seats = seats_from(body["seats"])
        elif "shoes" in body:
            setup.shoes = shoes_from(body["shoes"])
        elif "answer" in body:
            i, answer = body["answer"]
            if answer not in ("yes", "no") or isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(setup.questions):
                raise ValueError("answer a question with yes or no")
            q = setup.questions[i]
            before, was, q.answer = _said(q), q.answer, answer
            try:
                if answer == before:
                    pass
                elif q.about == "shuffle" and q.guess == "no":
                    setup.shoes = (split if answer == "yes" else join)(setup.shoes, q.t, q.until)
                elif q.about == "no round":
                    (_put_back if answer == "no" else _leave_out)(setup, q)
                elif q.about in ("shuffle", "play"):
                    setup.shoes = _settle(setup, q)
            except ValueError:
                q.answer = was
                raise
        elif body.get("checked") is True:
            left = [q for q in setup.questions if not q.answer]
            if left:
                raise ValueError(f"{len(left)} question{'s are' if len(left) > 1 else ' is'} still open")
            whole = next((q for q in setup.questions if q.about.startswith("shoe ") and q.answer == "no" and any(_covers(s, q) for s in setup.shoes)), None)
            if whole:
                raise ValueError("a shoe that holds a shuffle must be split first. Go to the moment of the shuffle and press Split at the picture")
            clash = _contradiction(setup)
            if clash:
                raise ValueError(clash)
            wrong = [q for q in setup.questions if q.answer == "no" and q.about in ("dealer", "scale")]
            if wrong:
                raise ValueError("with the dealer's side or the card size wrong, this setup can't be used. The table has to be marked by hand")
        else:
            raise ValueError("nothing to change")
    except (KeyError, TypeError) as err:
        raise ValueError("that change was not understood") from err
    setup.checked = body.get("checked") is True


def review(path, film, port: int = 8768):
    """A local page with the guesses drawn over the film. Returns the server."""
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    from .. import dashboard
    from .capture import recording_id
    setup, lock = load(path), threading.Lock()
    if recording_id(film) != setup.film:
        raise ValueError(f"{path} was made for another film than {film}")
    cap = cv2.VideoCapture(str(film))

    class Handler(dashboard._Handler):
        def _get(self):
            url = urlsplit(self.path)
            if url.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html")
            elif url.path == "/api/setup":
                with lock:
                    self._send(200, self._state())
            elif url.path == "/frame.jpg":
                try:
                    t = float(parse_qs(url.query)["t"][0])
                    if not 0 <= t < 1e6:
                        raise ValueError
                except (KeyError, ValueError):
                    raise dashboard._Refused(400, "which moment?") from None
                with lock:
                    cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * t)
                    ok, im = cap.read()
                if not ok:
                    raise dashboard._Refused(404, "the film has no picture there")
                self._send(200, cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), "image/jpeg")
            else:
                raise dashboard._Refused(404, "not found")

        def _state(self) -> dict:
            zones = {"dealer": asdict(setup._dealer()), "spots": {k: asdict(z) for k, z in setup._spots().items()}}
            return {**setup.to_dict(), "zones": zones}

        def _post(self):
            if urlsplit(self.path).path != "/api/setup":
                raise dashboard._Refused(404, "not found")
            body = self._body()
            with lock:
                try:
                    change(setup, body)
                except ValueError as err:
                    raise dashboard._Refused(400, str(err)) from None
                setup.save(path)
                self._send(200, self._state())
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads, server.setup = True, setup
    return server


def run(a) -> None:
    from . import autosetup
    out = Path(a.out or Path(a.film).with_suffix(".setup.json").name)
    if a.review:
        out = Path(a.review)
    else:
        try:
            found = autosetup.find(a.film, a.decks, lambda text: print(text, flush=True))
        except autosetup.NotFound as err:
            raise ValueError(f"{err}. Mark this table by hand: see docs/LIVE_VIDEO.md") from None
        found.save(out)
        print(f"{len(found.seats)} seats, {len(found.shoes)} shoe{'s' * (len(found.shoes) != 1)}: " + ", ".join(f"{s:.0f} to {e:.0f} s" for s, e in found.shoes))
        for n in found.notes:
            print(f"NOTE: {n}")
        print(f"Wrote {out}. {len(found.open())} question{'s' * (len(found.open()) != 1)} for you:")
        for q in found.open():
            print(f"  - {q.text}")
        if a.no_page:
            return
    with review(out, a.film, a.port) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/ to look it over and confirm. Ctrl-C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()


# -- reading a film with it ---------------------------------------------------

def ready(path, source, *others) -> FilmSetup:
    """The setup for `source`, if a person has confirmed it. `others` are options that would contradict it."""
    from .capture import recording_id
    if any(others):
        raise ValueError("--setup already holds the table map, the view and the times of play, so leave out --layout, --corners and --play")
    setup = load(path)
    if not Path(str(source)).is_file() or recording_id(source) != setup.film:
        raise ValueError(f"{path} was made for another film. Run: python -m countwatch autosetup {source}")
    setup.refuse(path)
    return setup


def frames(source, setup: FilmSetup, camera, open_source, **options):
    """The pictures of play only, with the film's own times. `camera()` gives the CameraRun that reads them.

    Each shoe begins with a shuffle and with the view the camera had then.
    """
    for k, (start, end) in enumerate(setup.shoes):
        if k:
            camera().finder = setup.finder(start)
            camera().piles = None
            camera().press("shuffle")
        for t, im in open_source(source, start=start, end=end, **options):
            yield t + start, im
