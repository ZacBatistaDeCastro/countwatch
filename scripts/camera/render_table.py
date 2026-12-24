"""Draw an overhead table video from a simulated session, with the truth beside it.

    python scripts/camera/render_table.py out.mp4 --players counter_1_8,flat --rounds 60 --deck art.npz

Writes out.mp4 and out.truth.jsonl (the true events, with times). Cards slide out of
the dealer's hand, are fanned, hidden by hands and swept away. It is a drawing: a
reader that copes with it has not been shown to cope with a real table.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import synth as S  # noqa: E402
from countwatch.camera.layout import MARKER_DICT, PRESETS, SHUFFLE_MARKER  # noqa: E402
from countwatch.events import write_jsonl  # noqa: E402
from countwatch.players import make_player, random_ordinary  # noqa: E402
from countwatch.rules import PRESETS as RULES  # noqa: E402
from countwatch.sim import Seat, Table  # noqa: E402

CONDITIONS = {
    "easy": {},
    "normal": dict(shake=.6, blur=.5, noise=4, light=.8, glare=60, arms=.1, crf=26),
    "dim": dict(shake=.6, blur=.6, noise=9, light=.35, arms=.1, crf=28),
    "glare": dict(shake=.6, blur=.5, noise=4, light=.9, glare=200, arms=.1, crf=26),
    "blur": dict(shake=.6, blur=1.4, noise=4, light=.8, arms=.1, crf=28),
    "shake": dict(shake=3.0, bump=.004, blur=.5, noise=4, light=.8, arms=.1, crf=26),
    "hands": dict(shake=.6, blur=.5, noise=4, light=.8, arms=.6, crf=26),
    "fast": dict(shake=.6, blur=.5, noise=4, light=.8, arms=.1, speed=1.8, crf=26),
    "sloppy": dict(shake=.6, blur=.5, noise=4, light=.8, arms=.1, sloppy=1, crf=26),
    "handled": dict(shake=.6, blur=.5, noise=4, light=.8, arms=.1, handled=1, crf=26),
    "casino": dict(shake=.3, blur=1.4, noise=4, light=.8, arms=.1, handled=1, crf=30),       # with --height 480: small and blurry
}


class Film:
    def __init__(self, path, layout, deck, seed, size, fps, cond):
        self.rng = rng = np.random.default_rng(seed)
        self.c = dict(shake=0, bump=0, blur=.3, noise=2, light=1, glare=0, arms=0, speed=1, sloppy=0, handled=0, crf=22) | CONDITIONS[cond]
        self.layout, self.deck, self.fps, self.size = layout, deck, fps, size
        w, h = size
        tilt = rng.uniform(-1, 1, (4, 2)) * h * .025
        s = min(w / layout.width, h / layout.height) * .94
        ox, oy = (w - layout.width * s) / 2, (h - layout.height * s) / 2
        src = np.float32([[0, 0], [layout.width, 0], [layout.width, layout.height], [0, layout.height]])
        self.px = max(s * 1.15, 1.5)                      # canvas px per mm
        self.view = cv2.getPerspectiveTransform(src * np.float32(self.px), np.float32(src * s + (ox, oy) + tilt))
        self.px_card = s * S.CARD_W
        self.canvas = S.felt(int(layout.width * self.px), int(layout.height * self.px), rng, S.FELT_BGR[seed % 6])
        for z in layout.bets.values():
            x, y = z.centre
            cv2.ellipse(self.canvas, (int(x * self.px), int(y * self.px)), (int(z.w * .46 * self.px), int(z.h * .46 * self.px)), 0, 0, 360,
                        (200, 215, 215), max(1, int(1.5 * self.px)), cv2.LINE_AA)
        cv2.putText(self.canvas, "BLACKJACK PAYS 3 TO 2", (int(layout.width * .27 * self.px), int(206 * self.px)), 2, .55 * self.px,
                    (190, 205, 205), 2, cv2.LINE_AA)
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT))
        self.aruco = lambda i: cv2.cvtColor(cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, i, 240), 40, 40, 40, 40,
                                                              cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
        for i, (x, y) in layout.markers.items():
            self.paste(self.canvas, self.aruco(i), x, y, layout.marker_size * 320 / 240)
        self.empty = self.canvas.copy()
        self.items: dict = {}                             # key -> (art, mask, x, y, deg), in drawing order
        self.back = S.card_back(seed)
        self.tone, self.guest = S.tone(rng), S.tone(rng)
        self.n = 0
        self.bump = np.zeros(2)
        self.arm = None
        self.noise = np.clip(np.abs(rng.normal(0, self.c["noise"], (2, h + 64, w + 64, 3))), 0, 80).astype(np.uint8)
        g = np.exp(-((np.arange(w)[None] - rng.uniform(.25, .75) * w) ** 2 + (np.arange(h)[:, None] - rng.uniform(.3, .7) * h) ** 2) / (.11 * w) ** 2)
        self.glare = cv2.merge([(g * self.c["glare"]).astype(np.uint8)] * 3)
        self.ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                                    "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-threads", "1", "-crf", str(self.c["crf"]),
                                    "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    @property
    def t(self):
        return round(self.n / self.fps, 3)

    def paste(self, canvas, im, x, y, mm):
        n = int(mm * self.px)
        x0, y0 = int(x * self.px - n / 2), int(y * self.px - n / 2)
        canvas[y0:y0 + n, x0:x0 + n] = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)

    def redraw(self):
        self.canvas = self.empty.copy()
        for art, mask, x, y, a in self.items.values():
            S.stamp(self.canvas, art, mask, x, y, a, self.px)

    def put(self, key, art, mask, x, y, a):
        self.items[key] = (art, mask, x, y, a)
        S.stamp(self.canvas, art, mask, x, y, a, self.px)

    def shoot(self, moving=(), hands=()):
        rng, c = self.rng, self.c
        im = self.canvas
        if self.arm is None and rng.random() < c["arms"] / (6 * self.fps):
            z = list(self.layout.spots.values())[rng.integers(len(self.layout.spots))]
            self.arm = [z.x + rng.uniform(0, z.w), z.y + rng.uniform(.3, 1) * z.h, rng.uniform(-35, 35), int(rng.uniform(.4, 2.5) * self.fps)]
        if self.arm:
            hands = [*hands, (*self.arm[:3], self.guest)]
            self.arm[0] += rng.normal(0, 3)
            self.arm[3] -= 1
            if self.arm[3] <= 0:
                self.arm = None
        if moving or hands:
            im = im.copy()
            for art, mask, x, y, a in moving:
                S.stamp(im, art, mask, x, y, a, self.px, grow=1.04)
            for x, y, a, t in hands:
                S.hand(im, x, y, a, self.px, t)
        if rng.random() < c["bump"]:
            self.bump += rng.normal(0, 10, 2)
        off = rng.normal(0, c["shake"], 2) + self.bump
        turn = np.deg2rad(rng.normal(0, c["shake"] * .02))
        M = np.array([[np.cos(turn), -np.sin(turn), off[0]], [np.sin(turn), np.cos(turn), off[1]], [0, 0, 1]])
        im = cv2.warpPerspective(im, M @ self.view, self.size, flags=cv2.INTER_LINEAR, borderValue=(45, 50, 60))
        if c["glare"]:
            im = cv2.add(im, self.glare)
        im = cv2.convertScaleAbs(im, alpha=c["light"] * (1 + .02 * np.sin(self.n / 9)))
        if c["blur"] > .35:
            im = cv2.GaussianBlur(im, (0, 0), c["blur"] * self.size[1] / 1080)
        a, b, d, e = rng.integers(0, 64, 4)
        w, h = self.size
        im = cv2.subtract(cv2.add(im, self.noise[0, a:a + h, b:b + w]), self.noise[1, d:d + h, e:e + w])
        self.ff.stdin.write(im.tobytes())
        self.n += 1

    def wait(self, seconds):
        for _ in range(max(1, round(seconds * self.fps / self.c["speed"]))):
            self.shoot()

    def bring(self, art, mask, x, y, a, key, seconds=.4):
        """A card comes from the dealer's right hand to its place, then the hand leaves."""
        src = np.array([self.layout.width - 130, 120.])
        k = max(2, round(seconds * self.fps / self.c["speed"]))
        for i in range(k):
            f = (i + 1) / (k + 1)
            p = src + (np.array([x, y]) - src) * f
            self.shoot([(art, mask, *p, a * f + 30 * (1 - f))], [(p[0] + 12, p[1] - 45, 180, self.tone)])
        self.put(key, art, mask, x, y, a)
        for i in range(max(1, round(.25 * self.fps / self.c["speed"]))):
            f = (i + .5) / 3
            self.shoot((), [(x + 12 + 140 * f, y - 45 - 120 * f, 180, self.tone)])

    def slide(self, key, x, y, a, seconds, away=0.0):
        """The dealer moves a card that lies on the table. It may stay under the hand for a while."""
        art, mask, x0, y0, a0 = self.items.pop(key)
        self.redraw()
        k = max(2, round(seconds * self.fps))
        for i in range(k):
            g = (i + 1) / (k + 1)
            self.shoot([(art, mask, x0 + (x - x0) * g, y0 + (y - y0) * g, a0 + (a - a0) * g)],
                       [(x0 + (x - x0) * g, y0 - 25 + (y - y0) * g, 180, self.tone)])
        for _ in range(round(away * self.fps)):
            self.shoot((), [(x, y - 20, 180, self.tone)])
        self.put(key, art, mask, x, y, a)

    def close(self):
        self.ff.stdin.close()
        self.ff.wait()


def to_chips(amount, chips):
    out = []
    for name, value in sorted(chips.items(), key=lambda c: -c[1]):
        n, amount = divmod(int(amount), value)
        out += [name] * n
    return out


def film(path, players="counter_1_8,ordinary", rounds=60, seed=1, layout="home_2p", deck=None, cond="normal", size=(1920, 1080),
         fps=12, rules="home_2d"):
    rng = random.Random(seed)
    lay = PRESETS[layout]() if isinstance(layout, str) else layout
    rule = RULES[rules].with_(late_surrender=False, max_hands=2)
    seats = [Seat(f"P{i + 1}", random_ordinary(rng, rule) if k == "ordinary" else make_player(k, rng, rule))
             for i, k in enumerate(players.split(","))]
    table = Table(rule, seats, rng)
    table.free = []                     # one spot each: the layout has no room for more
    events = table.run(rounds)
    f = Film(path, lay, deck, seed, size, fps, cond)
    sprites = {c: [S.chip_sprite(c, f.rng)] * 3 for c in lay.chips}
    sy = 1 if f.rng.random() < .5 else -1
    truth, dealt, dealer, initial, bets = [], {}, [], 0, {}
    doubled = set()
    side = []                           # insurance chips, taken back when play goes on

    def play_on():
        for q in side:
            f.items.pop(q, None)
        if side:
            side.clear()
            f.redraw()

    def spot_xy(spot, hand, k):
        z = lay.spots[spot]
        n = f.rng.normal(0, 3 if f.c["sloppy"] else 1.5, 2)
        step = (13, 13) if f.c["sloppy"] else (20, 18)
        y0 = z.y + 58 if sy > 0 else z.y + z.h - 60
        return z.x + 45 + hand * 150 + min(k, 6) * step[0] + n[0], y0 + sy * min(k, 6) * step[1] + n[1]

    def say(e):
        truth.append({**e, "t": f.t})

    def hole_down():
        f.bring(f.back, S.card_mask(), lay.dealer.x + 45 + 72, lay.dealer.centre[1], f.rng.normal(0, 3), "hole")

    seen_hole = False
    for e in events:
        k = e["type"]
        if k == "shuffle":
            f.items["shuffle"] = None
            old = f.canvas
            f.canvas = f.canvas.copy()
            f.paste(f.canvas, f.aruco(SHUFFLE_MARKER), lay.width / 2, 350, 100)
            f.wait(2.5 * f.c["speed"])
            f.canvas = old
            f.items.pop("shuffle")
            f.wait(1)
            say(e)
        elif k == "bet":
            z = lay.bets[e["spot"]]
            names = to_chips(e["amount"], lay.chips)
            per = int((z.w - 6) // 42)
            for i, c in enumerate(names[:per * 4]):
                bets.setdefault(e["spot"], []).append(c)
                art, mask = sprites[c][0]
                f.put(("chip", e["spot"], i), art, mask, z.x + 24 + i % per * 42 + f.rng.normal(0, .8), z.y + 24 + i // per * 42 + f.rng.normal(0, .8),
                      f.rng.uniform(0, 360))
            for i in range(4):
                f.shoot((), [(z.centre[0], z.centre[1] + i * 40, 0, f.guest)])
            say(e)
        elif k == "deal_start":
            f.wait(1.0)
            say(e)
            initial, seen_hole = 2 * len(bets) + 1, False
        elif k == "card":
            initial -= 1
            if initial < 0 and not seen_hole:
                hole_down()
                seen_hole = True
            r, to = e["rank"], e["to"]
            if to == "dealer" and dealer:
                play_on()
            name = r + S.SUITS[f.rng.integers(4)]
            if to == "dealer":
                n = len(dealer)
                dealer.append(r)
                x, y, a = lay.dealer.x + 45 + n * 72, lay.dealer.centre[1] + f.rng.normal(0, 2), f.rng.normal(0, 3)
                if n >= 7:
                    x, y = lay.dealer.x + 45 + 6 * 72 + (n - 6) * 14, y + 10
                if n == 1 and f.c["handled"]:       # turned with the first card in hand, which then lands somewhere near
                    first = f.items.pop(("d", 0))
                    f.redraw()
                    for i in range(round(f.rng.uniform(.3, 3) * f.fps)):
                        f.shoot((), [(first[2] + 40 + f.rng.normal(0, 3), first[3] - 15, 180, f.tone)])
                    f.items.pop("hole", None)
                    f.items["hole"] = (f.deck[name], S.card_mask(), x, y, a)
                    f.redraw()
                    f.wait(f.rng.uniform(0, .6))
                    f.put(("d", 0), *first[:2], first[2] + f.rng.uniform(-30, 5), first[3] + f.rng.normal(0, 5), f.rng.normal(0, 4))
                    f.wait(.5)
                elif n == 1:
                    for i in range(4):
                        f.shoot((), [(x, y - 20, 180, f.tone)])
                    f.items.pop("hole", None)
                    f.items["hole"] = (f.deck[name], S.card_mask(), x, y, a)
                    f.redraw()
                    f.wait(.5)
                else:
                    f.bring(f.deck[name], S.card_mask(), x, y, a, ("d", n))
            else:
                h = e.get("hand", 0)
                m = dealt.setdefault((to, h), [])
                x, y = spot_xy(to, h, len(m))
                a = f.rng.normal(0, 7 if f.c["sloppy"] else 3)
                if (to, h) in doubled:
                    a += 90
                    x += 14
                m.append(name)
                f.bring(f.deck[name], S.card_mask(), x, y, a, ("p", to, h, len(m) - 1))
            say(e)
            f.wait(.15)
            lying = [q for q in f.items if q[0] in "pd"]
            if f.c["handled"] and lying and f.rng.random() < .15:       # straightened, or pushed aside
                q = lying[f.rng.integers(len(lying))] if to == "dealer" else lying[-1]
                _, _, x, y, a = f.items[q]
                f.slide(q, x + f.rng.uniform(-14, 14), y + f.rng.uniform(-10, 10), a + f.rng.normal(0, 4), .3, f.rng.choice([0, .5, 1.5]))
        elif k == "insurance":
            z, to = lay.bets[e["spot"]], e["spot"]
            per, n0 = int((z.w - 6) // 42), len(bets[to])
            half = sum(lay.chips[c] for c in bets[to]) / 2
            for i, c in enumerate(to_chips(max(half, 1), lay.chips)[:per * 4 - n0]):
                side.append(("chip", to, n0 + i))
                f.put(side[-1], *sprites[c][0], z.x + 24 + (n0 + i) % per * 42, z.y + 24 + (n0 + i) // per * 42, f.rng.uniform(0, 360))
            for i in range(4):
                f.shoot((), [(z.centre[0], z.centre[1] + i * 40, 0, f.guest)])
            say(e)
            f.wait(1.5)
        elif k == "action":
            play_on()
            if not seen_hole:
                hole_down()
                seen_hole = True
            to, h, act = e["spot"], e.get("hand", 0), e["action"]
            say(e)
            if act in ("double", "split"):
                z = lay.bets[to]
                n0 = sum(1 for q in f.items if q[0] == "chip" and q[1] == to)
                per = int((z.w - 6) // 42)
                for i, c in enumerate(bets[to]):
                    j = n0 + i
                    if j < per * 4:
                        f.put(("chip", to, j), *sprites[c][0], z.x + 24 + j % per * 42, z.y + 24 + j // per * 42, f.rng.uniform(0, 360))
                for i in range(4):
                    f.shoot((), [(z.centre[0], z.centre[1] + i * 40, 0, f.guest)])
            if act == "double":
                doubled.add((to, h))
            if act == "split":
                name = dealt[(to, h)].pop()
                new = max(q[1] for q in dealt if q[0] == to) + 1
                dealt[(to, new)] = [name]
                art, mask, x, y, a = f.items.pop(("p", to, h, len(dealt[(to, h)])))
                f.redraw()
                nx, ny = spot_xy(to, new, 0)
                for i in range(4):
                    g = (i + 1) / 5
                    f.shoot([(art, mask, x + (nx - x) * g, y + (ny - y) * g, a)], [(x + (nx - x) * g, y - 40 + (ny - y) * g, 180, f.tone)])
                f.put(("p", to, new, 0), art, mask, nx, ny, a)
            f.wait(.35)
        elif k == "round_end":
            f.wait(1.0)
            groups = [("p", s) for s in sorted(bets, reverse=True)] + [("d",), ("hole",)]
            for g in groups:
                keys = [q for q in f.items if (q if isinstance(q, tuple) else (q,))[:len(g)] == g]
                x, y = f.items[keys[-1]][2:4] if keys else (300, 200)
                for i in range(2):
                    f.shoot((), [(x, y - 10, 180, f.tone)])
                if f.c["handled"]:                      # raked together before they go
                    held = [f.items.pop(q) for q in keys]
                    f.redraw()
                    for i in range(round(f.rng.uniform(.4, 1) * f.fps)):
                        part = (i + 1) / f.fps
                        f.shoot([(art, mask, u + (x - u) * min(part * 2, 1), v + (y - v) * min(part * 2, 1), b + 50 * part) for art, mask, u, v, b in held],
                                [(x + 20, y - 30, 180, f.tone)])
                    f.items.update(zip(keys, held))
                for q in keys + [q for q in f.items if g[0] == "p" and q[0] == "chip" and q[1] == g[1]]:
                    f.items.pop(q)
                f.redraw()
                f.shoot((), [(x + 60, y - 40, 180, f.tone)])
            say(e)
            dealt, dealer, bets, doubled = {}, [], {}, set()
            f.wait(1.3)
        else:
            say(e)
    f.close()
    write_jsonl(truth, Path(path).with_suffix(".truth.jsonl"))
    kinds = {s.player_id: s.player.kind for s in seats}
    return dict(frames=f.n, seconds=f.n / fps, px_per_card=round(f.px_card, 1), kinds=kinds)


def load_deck(path_or_seed):
    if str(path_or_seed).isdigit():
        return S.drawn_deck(int(path_or_seed))
    z = np.load(path_or_seed)
    return {k: z[k] for k in z.files}


def four_corner_aces(deck):
    """Some casino decks print the letter in all four corners of the aces."""
    deck = dict(deck)
    w, h, edge = int(12 * S.ART), int(25 * S.ART), 2 * S.ART      # the border stays as it is
    for s in S.SUITS:
        im = deck["A" + s] = deck["A" + s].copy()
        for _ in range(2):                  # once for each end of the card
            corner = im[edge:h, edge:w, :3].copy()
            ink = np.flatnonzero((corner.min(2) < 160).any(0))
            corner = corner[:, max(ink[0] - 3, 0):ink[-1] + 4]
            x = edge + max(ink[0] - 3, 0)
            im[edge:h, im.shape[1] - x - corner.shape[1]:im.shape[1] - x, :3] = corner
            im = im[::-1, ::-1]
    return deck


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--players", default="counter_1_8,ordinary")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layout", default="home_2p", choices=list(PRESETS))
    ap.add_argument("--deck", default="7", help=".npz card art, or a number for a drawn deck")
    ap.add_argument("--condition", default="normal", choices=list(CONDITIONS))
    ap.add_argument("--four-corner-aces", action="store_true")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=12)
    a = ap.parse_args()
    deck = four_corner_aces(load_deck(a.deck)) if a.four_corner_aces else load_deck(a.deck)
    print(film(a.out, a.players, a.rounds, a.seed, a.layout, deck, a.condition, (a.height * 8 // 9 * 2, a.height), a.fps))


if __name__ == "__main__":
    main()
