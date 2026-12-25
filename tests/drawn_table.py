"""Pictures of a drawn blackjack table seconds apart, with the truth beside them. For the automatic setup's tests."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from countwatch.camera.autosetup import Shots
from countwatch.camera.markers import project

PX = 1.4                            # canvas px per mm
WIDE, DEEP = 1500, 1000             # mm of table that is drawn. The dealer's first card lies at 750, 300


@dataclass
class Drawn:
    shots: Shots
    seats: list                     # (hand x, y), (bet x, y) in mm from the dealer's first card, in playing order
    shoes: list                     # first card and last card gone, seconds
    to_px: list = field(default_factory=list)       # per picture: 3x3 from mm (as above) to px


def camera(size, tilt=35.0, turn=0.0, far=1500.0, aim=(0, 130), focal=1.1):
    """From mm around the dealer's first card to px, for a camera that looks down at `tilt` degrees from straight above."""
    w, h = size
    a, b = np.radians(tilt), np.radians(turn)
    k = np.array([[focal * w, 0, w / 2], [0, focal * w, h / 2], [0, 0, 1]])
    spin = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    lean = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    r = spin @ lean if turn < 90 else lean @ spin
    p = np.column_stack([r[:, 0], r[:, 1], np.array([0, 0, far])]) @ np.array([[1, 0, -aim[0]], [0, 1, -aim[1]], [0, 0, 1]])
    m = k @ p
    return m / m[2, 2]


def _card(rng, back=False):
    w, h = int(63 * PX), int(88 * PX)
    im, mask = np.full((h, w, 3), (238, 242, 240), np.uint8), np.zeros((h, w), np.uint8)
    r = int(4 * PX)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for x in (r, w - r - 1):
        for y in (r, h - r - 1):
            cv2.circle(mask, (x, y), r, 255, -1)
    ink = (40, 30, 200) if rng.random() < .5 else (30, 30, 30)
    if back:
        cv2.rectangle(im, (6, 6), (w - 7, h - 7), (150, 60, 40), -1)
    elif rng.random() < .25:
        cv2.rectangle(im, (18, 18), (w - 19, h - 19), (90, 170, 220), -1)
    else:
        for _ in range(rng.integers(1, 11)):
            cv2.circle(im, (int(rng.uniform(24, w - 24)), int(rng.uniform(20, h - 20))), 7, ink, -1)
    for x, y in ((4, 18), (w - 16, h - 6)):
        cv2.putText(im, "A23456789TJQK"[rng.integers(13)], (x, y), 0, .5, ink, 2)
    return im, mask


def _lay(canvas, art, x, y, turn=0.0):
    im, mask = art
    h, w = mask.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -turn, 1)
    side = int(np.hypot(w, h)) + 2
    m[:, 2] += (side / 2 - w / 2, side / 2 - h / 2)
    im, mask = cv2.warpAffine(im, m, (side, side)), cv2.warpAffine(mask, m, (side, side))
    x0, y0 = int((x + 750) * PX - side / 2), int((y + 300) * PX - side / 2)
    if x0 < 0 or y0 < 0:
        return
    part = canvas[y0:y0 + side, x0:x0 + side]
    if part.shape[:2] == mask.shape:
        part[mask > 127] = im[mask > 127]


def _at(x, y):
    return int((x + 750) * PX), int((y + 300) * PX)


def table(seats=5, felt=(70, 110, 30), circle=46.0, mark="circle", shoes=(8, 8), pause=(), size=(960, 540), view=None, bump=None, spread=True,
          sleeve=(120, 90, 70), light=1.0, absent=None, seed=0, shuffle=130, arc=720.0, every=2.0, print_colour=(215, 225, 225), side=False,
          pile=False, cut=False, chips=False) -> Drawn:
    """`pause`: (round, seconds) with an empty table. `bump`: (seconds, dx, dy) px. `absent`: {seat: share of rounds played}.
    `side`: a small circle for a side bet on either side of each betting place, or "line" for one between it and the cards.
    `pile`: played cards go on a pile beside the dealer. `cut`: the shuffles were cut out of the film. `chips`: bets, and each player's own stacks."""
    rng = np.random.default_rng(seed)
    view = camera(size) if view is None else view
    canvas = np.empty((int(DEEP * PX), int(WIDE * PX), 3), np.uint8)
    canvas[:] = felt
    canvas = np.clip(canvas + rng.normal(0, 3, canvas.shape), 0, 255).astype(np.uint8)
    step = min(.36, 1.75 / seats)
    angles = [(i - (seats - 1) / 2) * step for i in range(seats)][::-1]
    middle = np.array([0., 340. - arc])
    places = [((middle + (arc - 118) * np.array([np.sin(a), np.cos(a)])), (middle + arc * np.array([np.sin(a), np.cos(a)])), np.degrees(-a)) for a in angles]
    for _, (x, y), turn in places:
        if mark == "circle":
            cv2.circle(canvas, _at(x, y), int(circle * PX), print_colour, 3, cv2.LINE_AA)
        elif mark == "disc":
            cv2.circle(canvas, _at(x, y), int(circle * PX), (40, 30, 160), -1, cv2.LINE_AA)
        elif mark == "box":
            corners = cv2.boxPoints(((x, y), (80, 125), turn))
            cv2.polylines(canvas, [np.array([_at(*c) for c in corners])], True, print_colour, 6, cv2.LINE_AA)
        if side == "line":
            back = (middle - (x, y)) / np.hypot(*(middle - (x, y)))
            cv2.circle(canvas, _at(*((x, y) + 92 * back)), int(24 * PX), print_colour, 3, cv2.LINE_AA)
        for dx in (-75, 75) if side is True else ():
            cv2.circle(canvas, _at(x + dx, y + 10), int(24 * PX), print_colour, 3, cv2.LINE_AA)
    for i, word in enumerate(("BLACKJACK PAYS 3 TO 2", "DEALER MUST STAND ON ALL 17")):
        cv2.putText(canvas, word, _at(-230 - 40 * i, 78 + 28 * i), 2, .9, print_colour, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, _at(-220, -190), _at(220, -90), (40, 40, 40), -1)
    for i in range(9):
        cv2.rectangle(canvas, _at(-205 + 46 * i, -185), _at(-170 + 46 * i, -95), tuple(int(v) for v in rng.integers(40, 230, 3)), -1)

    times, pictures, homographies, first, last, now = [], [], [], [], [], 0.0
    clean, back = [canvas], _card(np.random.default_rng(1), back=True)
    tower, played = [(i, k, rng.uniform(-14, 14, 2)) for i in range(seats) for k in range(3)] if chips else [], 0

    def beside(im):
        """What lies on the table for more than a round: the pile of played cards and the players' chips."""
        if pile:
            cv2.rectangle(im, _at(-475, -215), _at(-375, -95), (60, 60, 60), 4)
            if played:                              # seen at a slant, so it grows away from the camera
                cv2.rectangle(im, _at(-456, -150 - .25 * played), _at(-394, -110), (205, 215, 215), -1)
                _lay(im, back, -425, -150 - .25 * played)
        for i, k, shake in tower:
            x, y = places[i][1] + np.array([95 - 45 * (k % 2), 60 + 25 * k]) + shake
            for up in range(0, 24, 4):
                cv2.circle(im, _at(x, y - up), int(20 * PX), ((60, 60, 200), (60, 130, 50), (40, 40, 40))[k], -1, cv2.LINE_AA)
                cv2.circle(im, _at(x, y - up), int(20 * PX), (225, 225, 225), 1, cv2.LINE_AA)

    def shoot(items, seconds, hand=.35):
        nonlocal now
        now += seconds
        while times and times[-1] + every <= now or not times:
            t = times[-1] + every if times else 0.0
            im = clean[0].copy()
            beside(im)
            for i in bets:
                cv2.circle(im, _at(*places[i][1]), int(20 * PX), (60, 60, 200), -1, cv2.LINE_AA)
                cv2.circle(im, _at(*places[i][1]), int(13 * PX), (225, 225, 225), 2, cv2.LINE_AA)
            for it in items:
                _lay(im, *it)
            if rng.random() < hand:
                x, y = rng.uniform(-350, 350), rng.uniform(-60, 330)
                cv2.line(im, _at(x * .3, -299), _at(x, y - 60), sleeve, int(75 * PX))
                cv2.circle(im, _at(x, y), int(42 * PX), (125, 150, 205), -1)
            h = view @ np.array([[1 / PX, 0, -750], [0, 1 / PX, -300], [0, 0, 1]])
            if bump and t >= bump[0]:
                h = np.array([[1, 0, bump[1]], [0, 1, bump[2]], [0, 0, 1.]]) @ h
            im = cv2.warpPerspective(im, h, size, flags=cv2.INTER_AREA, borderValue=(35, 35, 40))
            im = np.clip(im * light + rng.normal(0, 2.5, im.shape), 0, 255).astype(np.uint8)
            times.append(t)
            homographies.append(h @ np.array([[PX, 0, 750 * PX], [0, PX, 300 * PX], [0, 0, 1]]))
            pictures.append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])

    number, bets = 0, []
    for k, rounds in enumerate(shoes):
        played = 0
        if k and not cut:           # the cards are laid out, gathered and shuffled
            if spread:
                ribbon = [(_card(rng), -330 + 14 * i, 150 + 60 * (i // 48), 4) for i in range(48)]
                for n in range(8, 49, 8):
                    shoot(ribbon[:n], 2, 1)
                shoot(ribbon, 30)
                shoot([], shuffle - 40, .8)
            else:
                shoot([], shuffle, .8)
        shoot([], 12 if not (k and cut) else 5)
        first.append(now)
        for _ in range(rounds):
            number += 1
            items = []
            sit = [i for i in range(seats) if rng.random() < (absent or {}).get(i, 1)] or [0]
            bets = sit if chips else []
            dealer = [(_card(rng), rng.normal(0, 3), rng.normal(0, 3), rng.normal(0, 2))]
            for n in range(2):
                for i in sit:
                    (x, y), _, a = places[i]
                    items = items + [(_card(rng), x + 20 * n + rng.normal(0, 4), y - 24 * n + rng.normal(0, 4), a + rng.normal(0, 4))]
                    shoot(items, .8)
                if not n:
                    items = items + dealer
            for i in sit:
                (x, y), _, a = places[i]
                for n in range(2, 2 + rng.integers(0, 3)):
                    items = items + [(_card(rng), x + 20 * n, y - 24 * n, a + rng.normal(0, 4))]
                    shoot(items, 2)
                shoot(items, 1.5)
            for n in range(1, 2 + rng.integers(0, 3)):
                items = items + [(_card(rng), 72. * n, 0, rng.normal(0, 2))]
                shoot(items, 2)
            shoot(items, 3)
            end, bets, played = now, [], played + len(items)
            shoot([], 6 + rng.uniform(0, 4))
            shoot([], dict(pause).get(number, 0), 0)
        last.append(end)
        shoot([], 5 if not cut else 1)
    shots = Shots(np.array(times), pictures, size, 2.0, times[-1] + every)
    return Drawn(shots, [(p[0], p[1]) for p in places], list(zip(first, last)), homographies)


def off(setup, drawn, t) -> float:
    """The largest error in px of the film, over the betting places and the corners of the dealer's box."""
    h = drawn.to_px[int(np.searchsorted(drawn.shots.times, t))]
    true = 2 * project(h, [b for _, b in drawn.seats])
    seen = np.array([c[:2] for c in setup.circles(t).values()])
    return float(np.hypot(*(true - seen).T).max()) if len(true) == len(seen) else np.inf
