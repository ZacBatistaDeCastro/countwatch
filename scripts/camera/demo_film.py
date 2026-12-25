"""Draw the table film shown in the demo: render_table.py with better looks.

    python scripts/camera/demo_film.py film.mp4 --deck art.npz

The game and the way it is filmed are the same as in render_table.py. Only the picture
is dressed up: shaded hands, chips with the right numbers, printing on the felt.
The published film uses Adrian Kennard's playing cards (CC0, https://www.me.uk/cards/).
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import render_table as R
import synth as S
from countwatch.rules import PRESETS as RULES

# The session on the demo page. It was picked because the alert comes early, and the page says so.
PLAYERS, SEED, ROUNDS, LAYOUT = "flat,loss_chaser,counter_1_8", 359, 32, "home_3p"
RULES["demo"] = RULES["home_2d"].with_(min_bet=25, max_bet=500)
R.CONDITIONS["demo"] = dict(blur=.45, noise=3, light=.97, glare=40, arms=.12, handled=1, crf=17)
CHIPS = {"white": (1, (222, 228, 232), (150, 90, 40)), "red": (5, (48, 42, 178), (225, 230, 235)),
         "green": (25, (40, 120, 40), (60, 190, 220)), "black": (100, (42, 38, 38), (90, 190, 225)),
         "blue": (10, (160, 84, 32), (225, 230, 235)), "purple": (500, (128, 50, 98), (225, 230, 235))}
# The green is one the reader can tell from blue on this felt. With white edges it could not.
Q = 3                       # px per mm of the hand drawing


def lit(height, colour, strength=1.0):
    """A flat colour shaded as if `height` (px) were lit from the top left."""
    gy, gx = np.gradient(cv2.GaussianBlur(height, (0, 0), 1.6))
    n = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)
    light = (.35 * gx + .5 * gy + .79) * n
    return np.clip(np.float32(colour) * (.45 + .72 * strength * np.clip(light, 0, 1.15))[..., None], 0, 255)


@lru_cache(8)
def hand_art(skin, sleeve):
    """A hand reaching up out of a sleeve: colour, mask, and where its reference point is."""
    w, h, cx, cy = 230 * Q, 640 * Q, 115 * Q, 62 * Q
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def limb(a, b, ra, rb, lift=0.0):
        a, b = np.float32(a) * Q + (cx, cy), np.float32(b) * Q + (cx, cy)
        d = b - a
        t = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / (d @ d), 0, 1)
        r = (ra + (rb - ra) * t) * Q
        off = (xx - a[0] - t * d[0]) ** 2 + (yy - a[1] - t * d[1]) ** 2
        z = np.sqrt(np.maximum(r * r - off, 0))
        return np.where(z > 0, z + lift * Q, 0)

    fingers = [((-29, 26), (-37, -6), (-36, -24), 9.2), ((-11, 18), (-14, -24), (-12, -46), 9.8),
               ((9, 18), (9, -26), (10, -50), 9.8), ((27, 24), (30, -14), (30, -36), 9.4)]
    flesh = np.zeros((h, w), np.float32)
    for base, knuckle, tip, r in fingers:
        flesh = np.maximum(flesh, np.maximum(limb(base, knuckle, r + 1.2, r), limb(knuckle, tip, r, r - 1.6)))
    palm = np.maximum(limb((-20, 38), (-14, 74), 21, 24), limb((18, 36), (12, 74), 22, 24))
    flesh = np.maximum(flesh, np.minimum(palm, 17 * Q))
    flesh = np.maximum(flesh, np.maximum(limb((34, 84), (52, 44), 14, 11), limb((52, 44), (55, 22), 10.5, 8.5)))
    flesh = np.maximum(flesh, limb((0, 72), (0, 170), 25, 24))
    cloth = limb((0, 152), (0, 900), 37, 46)
    cuff = limb((0, 146), (0, 158), 39, 39, 1)
    rng = np.random.default_rng(3)
    skin_tone = cv2.GaussianBlur(rng.normal(0, 1, (h // 8, w // 8, 1)).astype(np.float32), (0, 0), 3)
    out = lit(flesh, skin) * (1 + .16 * cv2.resize(skin_tone, (w, h))[..., None])
    out[..., 2] *= 1 + .05 * (flesh < 9 * Q)            # redder at the edges
    for _, _, tip, r in fingers:                        # nails
        at = (int(tip[0] * Q + cx), int((tip[1] - 1.5) * Q + cy))
        nail = np.zeros((h, w), np.uint8)
        cv2.ellipse(nail, at, (int(r * .48 * Q), int(r * .62 * Q)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        a = nail[..., None] / 255 * .55
        out = out * (1 - a) + (np.float32(skin) * .6 + (92, 88, 100)) * a
    folds = 1.4 * Q * np.sin(yy / (17 * Q) + 1.4 * np.sin(xx / (30 * Q)) + xx / (60 * Q)) * (cloth > 0)
    sleeved = np.maximum(cloth + folds, cuff) * ((cloth > 0) | (cuff > 0))
    over = np.maximum(cloth, cuff) > 0
    out = np.where(over[..., None], lit(sleeved, np.maximum(sleeve, 34)), out)
    mask = ((flesh > 0) | over).astype(np.uint8) * 255
    return np.clip(out, 0, 255).astype(np.uint8), cv2.GaussianBlur(mask, (0, 0), 1), (cx, cy)


def hand(canvas, x, y, deg, px_mm, tone, ids=None, scale=1.0):
    art, mask, (cx, cy) = hand_art(*tone)
    t, s = np.deg2rad(deg), px_mm / Q * scale
    a, b = np.cos(t) * s, np.sin(t) * s
    M = np.array([[a, -b, x * px_mm - a * cx + b * cy], [b, a, y * px_mm - b * cx - a * cy]])
    corners = M @ np.array([[0, art.shape[1], art.shape[1], 0], [0, 0, art.shape[0], art.shape[0]], [1, 1, 1, 1]])
    pad = int(20 * px_mm)
    x0, y0 = np.maximum(corners.min(1).astype(int) - pad, 0)
    x1, y1 = np.minimum(corners.max(1).astype(int) + pad, canvas.shape[1::-1])
    if x1 <= x0 or y1 <= y0:
        return
    M = M - [[0, 0, x0], [0, 0, y0]]
    size = int(x1 - x0), int(y1 - y0)
    im = cv2.warpAffine(art, M, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(mask, M, size, flags=cv2.INTER_AREA)
    roi = canvas[y0:y1, x0:x1]
    fall = np.float32([[1, 0, 7 * px_mm], [0, 1, 9 * px_mm]])
    dark = cv2.blur(cv2.blur(cv2.warpAffine(m, fall, size), (int(11 * px_mm) | 1,) * 2), (int(7 * px_mm) | 1,) * 2)
    keep = 255 - (dark.astype(np.uint16) * 115 // 255)
    roi[:] = (roi * keep[..., None] // 255).astype(np.uint8)
    al = m[..., None].astype(np.uint16)
    roi[:] = ((roi * (255 - al) + im * al) // 255).astype(np.uint8)


def font(size, bold=True):
    names = [f for f in S.fonts() if ("Serif" in f or "Caladea" in f) and ("Bold" in f) == bold] or list(S.fonts())
    return ImageFont.truetype(names[0], size)


def chip_sprite(colour, rng):
    """A clay chip whose number is its value on this table."""
    value, base, edge = CHIPS[colour]
    k = 3
    n = int(S.CHIP_D * S.ART) * k
    c = n // 2
    im = np.zeros((n, n, 3), np.uint8)
    cv2.circle(im, (c, c), c - 1, base, -1, cv2.LINE_AA)
    for i in range(8):
        cv2.ellipse(im, (c, c), (int(c * .87),) * 2, i * 45, -8, 8, edge, int(c * .25), cv2.LINE_AA)
    cv2.circle(im, (c, c), int(c * .73), base, -1, cv2.LINE_AA)
    for i in range(32):
        a = np.deg2rad(i * 11.25)
        cv2.circle(im, (int(c + c * .66 * np.cos(a)), int(c + c * .66 * np.sin(a))), int(c * .022), edge, -1, cv2.LINE_AA)
    cv2.circle(im, (c, c), int(c * .57), (222, 230, 234), -1, cv2.LINE_AA)
    cv2.circle(im, (c, c), int(c * .52), tuple(int(v * .9) for v in base), int(c * .02), cv2.LINE_AA)
    p = Image.fromarray(im)
    ImageDraw.Draw(p).text((c, c), str(value), (38, 34, 34), font=font(int(c * (.62 if value < 100 else .5))), anchor="mm")
    im = np.asarray(p).copy()
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.hypot(xx - c, yy - c) / c
    rim = np.clip(1 - np.abs(r - .95) / .05, 0, 1) - .6 * np.clip(1 - np.abs(r - .58) / .03, 0, 1)
    shade = 1 + .22 * rim * -((xx - c) + (yy - c)) / c
    im = np.clip(im * shade[..., None], 0, 255).astype(np.uint8)
    m = np.zeros((n, n), np.uint8)
    cv2.circle(m, (c, c), c - 1, 255, -1, cv2.LINE_AA)
    size = (n // k,) * 2
    return cv2.resize(im, size, interpolation=cv2.INTER_AREA), cv2.resize(m, size, interpolation=cv2.INTER_AREA)


def card_back(seed):
    im = np.full((S.AH, S.AW, 3), 248, np.uint8)
    b, red = int(4 * S.ART), (46, 38, 158)
    cv2.rectangle(im, (b, b), (S.AW - b, S.AH - b), red, -1)
    for x in range(b, S.AW - b, 18):
        for y in range(b, S.AH - b, 18):
            cv2.fillPoly(im, [np.int32([[x + 9, y + 3], [x + 15, y + 9], [x + 9, y + 15], [x + 3, y + 9]])], (205, 205, 235), cv2.LINE_AA)
    im[:b], im[-b:], im[:, :b], im[:, -b:] = 248, 248, 248, 248
    cv2.rectangle(im, (b + 5, b + 5), (S.AW - b - 5, S.AH - b - 5), (225, 225, 240), 3, cv2.LINE_AA)
    return im


class DemoFilm(R.Film):
    def __init__(self, path, layout, deck, seed, size, fps, cond):
        super().__init__(path, layout, deck, seed, size, fps, cond)
        p, rng = self.px, np.random.default_rng(seed)
        w, h = int(layout.width * p), int(layout.height * p)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        weave = rng.normal(0, 1, (h, w)).astype(np.float32)
        wide = cv2.resize(rng.normal(0, 1, (6, 9)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        fall = 1.08 - .3 * (((xx / w - .5) * 1.5) ** 2 + ((yy / h - .42) * 1.5) ** 2)
        cloth = np.float32((74, 92, 22)) * (fall * (1 + .035 * wide + .045 * weave))[..., None]
        self.canvas = np.clip(cloth, 0, 255).astype(np.uint8)
        self.print_felt(layout)
        for i, (x, y) in layout.markers.items():
            self.paste(self.canvas, self.aruco(i), x, y, layout.marker_size * 320 / 240)
        self.empty = self.canvas.copy()
        self.back = card_back(seed)

    def print_felt(self, layout):
        p, ink = self.px, (176, 206, 196)
        # A box for the chips of each spot, and an outline where its cards go.
        for s, z in layout.bets.items():
            x, y, w, h, r = (int(v * p) for v in (z.x, z.y, z.w, z.h, 16))
            for a, b in (((x + r, y), (x + w - r, y)), ((x + r, y + h), (x + w - r, y + h)), ((x, y + r), (x, y + h - r)), ((x + w, y + r), (x + w, y + h - r))):
                cv2.line(self.canvas, a, b, ink, max(2, int(1.6 * p)), cv2.LINE_AA)
            for cx, cy, a in ((x + r, y + r, 180), (x + w - r, y + r, 270), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90)):
                cv2.ellipse(self.canvas, (cx, cy), (r, r), a, 0, 90, ink, max(2, int(1.6 * p)), cv2.LINE_AA)
        self.curve("BLACKJACK PAYS 3 TO 2", layout.width / 2, 192, 1500, 15, (96, 196, 226))
        im = Image.fromarray(self.canvas)
        d = ImageDraw.Draw(im)
        for s, z in layout.bets.items():
            d.text(((z.x + z.w / 2) * p, (z.y + z.h - 24) * p), f"SEAT {s}", ink, font=font(int(13 * p)), anchor="mm")
        self.canvas = np.asarray(im).copy()
        self.box(layout.width - 250, 34, 120, 150, (70, 70, 74), "")
        self.box(130, 34, 96, 128, (40, 40, 44), "")

    def curve(self, text, cx, y, radius, size, colour):
        """Printing along a shallow arc that opens towards the dealer."""
        p, f = self.px, font(int(size * self.px * 2))
        widths = [f.getlength(c) / 2 / p + 2.2 for c in text]
        at = -sum(widths) / 2
        for c, w in zip(text, widths):
            a = (at + w / 2) / radius
            at += w
            n = int(size * p * 4)
            g = Image.new("L", (n, n))
            ImageDraw.Draw(g).text((n / 2, n / 2), c, 235, font=f, anchor="mm")
            g = cv2.warpAffine(np.asarray(g), cv2.getRotationMatrix2D((n / 2, n / 2), np.rad2deg(a), .5), (n, n), flags=cv2.INTER_AREA)
            x, v = int((cx + radius * np.sin(a)) * p - n / 2), int((y - radius * (1 - np.cos(a))) * p - n / 2)
            roi = self.canvas[v:v + n, x:x + n]
            al = g[..., None] / 255
            roi[:] = (roi * (1 - al) + np.float32(colour) * al).astype(np.uint8)

    def box(self, x, y, w, h, colour, _):
        """The card shoe and the discard tray."""
        p = self.px
        a, b = (int(x * p), int(y * p)), (int((x + w) * p), int((y + h) * p))
        dark = np.zeros(self.canvas.shape[:2], np.uint8)
        cv2.rectangle(dark, (a[0] + int(6 * p), a[1] + int(8 * p)), (b[0] + int(6 * p), b[1] + int(8 * p)), 150, -1)
        self.canvas = (self.canvas * (1 - cv2.blur(dark, (int(12 * p) | 1,) * 2)[..., None] / 255)).astype(np.uint8)
        cv2.rectangle(self.canvas, a, b, colour, -1)
        m = int(9 * p)
        cv2.rectangle(self.canvas, (a[0] + m, a[1] + m), (b[0] - m, b[1] - m), (188, 192, 205), -1)
        for i in range(a[1] + m, b[1] - m, max(2, int(1.4 * p))):
            cv2.line(self.canvas, (a[0] + m, i), (b[0] - m, i), (150, 154, 172), 1)
        cv2.rectangle(self.canvas, a, b, tuple(int(v * 1.7) for v in colour), max(1, int(p)), cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--deck", default="7", help=".npz card art, or a number for a drawn deck")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--players", default=PLAYERS)
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args()
    S.hand, S.chip_sprite, R.Film = hand, chip_sprite, DemoFilm
    print(R.film(a.out, a.players, a.rounds, a.seed, LAYOUT, R.load_deck(a.deck), "demo", (1920, 1080), a.fps, "demo"))


if __name__ == "__main__":
    main()
