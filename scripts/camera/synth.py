"""Drawn cards, chips, felt and hands, for training the reader and for test videos.

Decks: `drawn_deck(seed)` invents one from the fonts on this machine. Any .npz with
52 images named like "Kd" also works. Which decks train the reader and which only
test it is decided in train_reader.py and render_table.py, never here.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from countwatch.camera.layout import CARD_H, CARD_W, CHIP_D
from countwatch.count import RANKS

ART = 6                                    # card art, px per mm
AW, AH = int(CARD_W * ART), int(CARD_H * ART)
SUITS = "shdc"
CHIP_COLOURS = ("white", "red", "green", "black", "blue", "purple")
CHIP_BGR = {"white": (210, 220, 225), "red": (45, 40, 185), "green": (70, 125, 30), "black": (40, 36, 36),
            "blue": (165, 85, 30), "purple": (130, 50, 100)}
FELT_BGR = [(62, 105, 28), (50, 88, 20), (130, 78, 30), (150, 96, 36), (40, 26, 120), (60, 60, 60), (70, 100, 140),
            (45, 70, 100), (30, 30, 32)]
PIPS = {"A": [(.5, .5)], "2": [(.5, .18), (.5, .82)], "3": [(.5, .18), (.5, .5), (.5, .82)]}
_L, _R = .29, .71
PIPS["4"] = [(_L, .18), (_R, .18), (_L, .82), (_R, .82)]
PIPS["5"] = PIPS["4"] + [(.5, .5)]
PIPS["6"] = PIPS["4"] + [(_L, .5), (_R, .5)]
PIPS["7"] = PIPS["6"] + [(.5, .34)]
PIPS["8"] = PIPS["7"] + [(.5, .66)]
PIPS["9"] = PIPS["4"] + [(_L, .39), (_R, .39), (_L, .61), (_R, .61), (.5, .5)]
PIPS["T"] = PIPS["9"][:-1] + [(.5, .28), (.5, .72)]


EXTRA_FONTS: list[str] = []         # more .ttf files to invent decks from


@lru_cache(None)
def fonts() -> tuple[str, ...]:
    out = subprocess.run(["fc-list", ":", "file", "family"], capture_output=True, text=True).stdout
    keep = ("DejaVu", "Liberation", "Inter", "FreeS", "FreeMono", "Caladea", "Carlito", "Loma", "JetBrains", "Charter")
    bad = ("Italic", "Oblique", "Thin", "ExtraLight", "BoldIt")
    found = {l.split(":")[0] for l in out.splitlines() if any(k in l for k in keep)}
    return tuple(sorted(f for f in found if f.endswith(("ttf", "otf")) and not any(b in f for b in bad)))


def suit_mask(suit: str, size: int) -> np.ndarray:
    n = 128
    m = np.zeros((n, n), np.uint8)
    if suit == "d":
        cv2.fillPoly(m, [np.array([[64, 4], [112, 64], [64, 124], [16, 64]])], 255, cv2.LINE_AA)
    elif suit == "c":
        for c in ((64, 34), (34, 76), (94, 76)):
            cv2.circle(m, c, 27, 255, -1, cv2.LINE_AA)
        cv2.fillPoly(m, [np.array([[64, 50], [78, 122], [50, 122]])], 255, cv2.LINE_AA)
    else:
        cv2.circle(m, (38, 40), 27, 255, -1, cv2.LINE_AA)
        cv2.circle(m, (90, 40), 27, 255, -1, cv2.LINE_AA)
        cv2.fillPoly(m, [np.array([[14, 54], [114, 54], [64, 122]])], 255, cv2.LINE_AA)
        if suit == "s":
            m = m[::-1].copy()
            cv2.fillPoly(m, [np.array([[64, 60], [80, 126], [48, 126]])], 255, cv2.LINE_AA)
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)


def _paint(img, mask, cx, cy, colour):
    h, w = mask.shape
    x, y = int(cx - w / 2), int(cy - h / 2)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, AW), min(y + h, AH)
    if x1 <= x0 or y1 <= y0:
        return
    a = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) / 255
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + np.float32(colour) * a).astype(np.uint8)


def _court(rng, colour):
    """Not a real court card: a busy, two-way symmetric picture of similar density."""
    h, w = int(AH * .37), int(AW * .66)
    p = np.full((h, w, 3), 250, np.uint8)
    inks = [(30, 30, 30), (40, 40, 200), (170, 60, 30), (60, 200, 230), colour, (250, 250, 250)]
    for _ in range(rng.integers(25, 60)):
        c = inks[rng.integers(len(inks))]
        x, y, s = rng.integers(0, w), rng.integers(0, h), int(rng.integers(6, 50))
        k = rng.integers(3)
        if k == 0:
            cv2.ellipse(p, (int(x), int(y)), (s, max(3, s // 2)), int(rng.integers(180)), 0, 360, c,
                        -1 if rng.random() < .5 else 3, cv2.LINE_AA)
        elif k == 1:
            cv2.fillPoly(p, [(np.array([x, y]) + rng.integers(-s, s + 1, (4, 2))).astype(np.int32)], c, cv2.LINE_AA)
        else:
            cv2.line(p, (int(x), int(y)), (int(x + rng.integers(-60, 60)), int(y + rng.integers(-60, 60))), c,
                     int(rng.integers(2, 7)), cv2.LINE_AA)
    p = np.vstack([p, p[::-1, ::-1]])
    if rng.random() < .8:
        cv2.rectangle(p, (0, 0), (p.shape[1] - 1, p.shape[0] - 1), inks[rng.integers(3)], 3)
    return p


def _glyph(text, font, height_px, squeeze):
    f = ImageFont.truetype(font, 200)
    x0, y0, x1, y1 = f.getbbox(text)
    im = Image.new("L", (x1 - x0 + 4, y1 - y0 + 4))
    ImageDraw.Draw(im).text((2 - x0, 2 - y0), text, 255, font=f)
    g = np.asarray(im)
    w = int(g.shape[1] * height_px / g.shape[0] * squeeze * (.72 if len(text) > 1 else 1))
    return cv2.resize(g, (max(w, 4), int(height_px)), interpolation=cv2.INTER_AREA)


class Deck(dict):
    four = False                    # the rank is printed in all four corners, as on many casino cards


def drawn_deck(seed: int, four: bool | None = None) -> Deck:
    rng = np.random.default_rng(seed)
    pool = fonts() if not EXTRA_FONTS or rng.random() < .35 else EXTRA_FONTS
    font = pool[rng.integers(len(pool))]
    gh = rng.uniform(7.5, 12) * ART if rng.random() < .75 else rng.uniform(12, 19) * ART     # jumbo index
    squeeze = rng.uniform(.65, 1.05)
    ix, iy = rng.uniform(4.6, 6.8) * ART, rng.uniform(2.5, 4) * ART + gh / 2
    if gh > 12 * ART:
        ix += 3 * ART
    ss = int(rng.uniform(.55, .85) * min(gh, 11 * ART))
    red, black = (int(rng.integers(10, 50)), int(rng.integers(10, 40)), int(rng.integers(170, 225))), (25, 22, 22)
    if rng.random() < .1:
        red = tuple(v // 2 for v in red)
    white = np.array([rng.integers(238, 254)] * 3) - rng.integers(0, 8, 3)
    ten = "10" if rng.random() < .93 else "T"
    out = Deck()
    out.four = gh < 12 * ART and seed % 3 == 0 if four is None else four
    panel = np.array([235, 250, 253]) if out.four and seed % 2 else None      # tinted middle
    for r in RANKS:
        for s in SUITS:
            col = red if s in "hd" else black
            im = np.empty((AH, AW, 3), np.uint8)
            im[:] = white
            if panel is not None:
                im[int(AH * .12):int(AH * .88), int(AW * .2):int(AW * .8)] = panel - (20, 0, 0)
            if r in "JQK":
                p = _court(rng, col)
                y, x = (AH - p.shape[0]) // 2, (AW - p.shape[1]) // 2
                im[y:y + p.shape[0], x:x + p.shape[1]] = p
                m = suit_mask(s, int(11 * ART))
                _paint(im, m, AW * .29, AH * .2, col)
                _paint(im, m[::-1], AW * .71, AH * .8, col)
            else:
                n = int((13 if r != "A" else rng.uniform(16, 40)) * ART)
                m = suit_mask(s, n)
                for x, y in PIPS[r]:
                    x = .5 + (x - .5) * (.75 if out.four else 1)
                    _paint(im, m if y <= .5 else m[::-1], AW * x, AH * (.5 + (y - .5) * 1.02), col)
            g = _glyph(ten if r == "T" else r, font, gh, squeeze)
            sm = suit_mask(s, ss)
            for a, b in ((g, iy), (sm, iy + gh / 2 + ss * .5 + 1.2 * ART)):
                _paint(im, a, ix, b, col)
                _paint(im, a[::-1, ::-1], AW - ix, AH - b, col)
                if out.four:
                    _paint(im, a, AW - ix, b, col)
                    _paint(im, a[::-1, ::-1], ix, AH - b, col)
            out[r + s] = im
    return out


def index_points(deck) -> dict[str, tuple[float, float, float]]:
    """Centre (mm from the card's top left) and height of the rank glyph, measured from the art."""
    out = {}
    for k, im in deck.items():
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[12:int(22 * ART), 10:int(12 * ART)] < 180
        rows = np.where(g[:, :int(9 * ART)].any(1))[0]
        e = rows[0]
        for q in rows[1:]:
            if q - e > 3:
                break
            e = q
        e = min(e, rows[0] + int(20 * ART))
        xs = np.where(g[rows[0]:e + 1].sum(0) > 0)[0]
        xs = xs[xs < 11 * ART]
        out[k] = ((xs[0] + min(xs[-1], xs[0] + 10 * ART)) / 2 / ART + 10 / ART, (rows[0] + e) / 2 / ART + 2,
                  (e - rows[0]) / ART)
    return out


@lru_cache(None)
def card_mask() -> np.ndarray:
    m = np.zeros((AH, AW), np.uint8)
    r = int(3.2 * ART)
    cv2.rectangle(m, (r, 0), (AW - r - 1, AH), 255, -1)
    cv2.rectangle(m, (0, r), (AW, AH - r - 1), 255, -1)
    for x in (r, AW - r - 1):
        for y in (r, AH - r - 1):
            cv2.circle(m, (x, y), r, 255, -1)
    return m


def card_back(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    im = np.full((AH, AW, 3), 245, np.uint8)
    c = [(40, 30, 170), (150, 60, 30), (40, 40, 40)][rng.integers(3)]
    b = int(4 * ART)
    im[b:-b, b:-b] = c
    for i in range(-AH, AW, int(rng.integers(20, 45))):
        cv2.line(im, (i, b), (i + AH, AH - b), (225, 225, 225), 3)
        cv2.line(im, (i + AH, b), (i, AH - b), (225, 225, 225), 3)
    im[:b], im[-b:], im[:, :b], im[:, -b:] = 245, 245, 245, 245
    return im


def chip_sprite(colour: str, rng) -> tuple[np.ndarray, np.ndarray]:
    n = int(CHIP_D * ART)
    c = n // 2
    base = np.array(CHIP_BGR[colour]) * rng.uniform(.8, 1.2) + rng.normal(0, 8, 3)
    alt = [(225, 225, 225), (60, 190, 220), (170, 60, 40), (60, 60, 60)][rng.integers(4 if colour == "white" else 3)]
    if colour == "white":
        alt = [(170, 60, 40), (50, 50, 180), (60, 60, 60), (70, 120, 40)][rng.integers(4)]
    im = np.zeros((n, n, 3), np.uint8)
    cv2.circle(im, (c, c), c - 1, tuple(map(float, np.clip(base, 0, 255))), -1, cv2.LINE_AA)
    k = int(rng.integers(4, 9))
    for i in range(k):
        cv2.ellipse(im, (c, c), (int(c * .9), int(c * .9)), i * 360 / k, 0, 360 / k * rng.uniform(.3, .5), alt, int(c * .2))
    cv2.circle(im, (c, c), int(c * .62), tuple(map(float, np.clip(base * rng.uniform(.75, 1.2), 0, 255))), -1, cv2.LINE_AA)
    if rng.random() < .6:
        lab = (240, 240, 240) if rng.random() < .6 else tuple(map(float, np.clip(base * 1.5 + 20, 0, 255)))
        cv2.circle(im, (c, c), int(c * .48), lab, -1, cv2.LINE_AA)
        cv2.putText(im, str(rng.choice([1, 5, 25, 100])), (int(c * .65), int(c * 1.18)), 0, 1.6, (40, 40, 40), 4, cv2.LINE_AA)
    m = np.zeros((n, n), np.uint8)
    cv2.circle(m, (c, c), c - 1, 255, -1, cv2.LINE_AA)
    return im, m


def stamp(canvas, art, mask, x, y, deg, px_mm, mirror=False, shadow=.35, ids=None, ident=0, grow=1.0):
    """Draw art centred at (x, y) mm, turned `deg` clockwise. Returns the pixel box touched."""
    h, w = mask.shape
    s = px_mm / ART * grow
    if s < .6:                                   # shrink first, or fine print turns to noise
        f = max(s * 1.5, .25)
        art = cv2.resize(art, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (art.shape[1], art.shape[0]), interpolation=cv2.INTER_AREA)
        s /= f
        h, w = mask.shape
    t = np.deg2rad(deg)
    a, b = np.cos(t) * s, np.sin(t) * s
    r = int(np.hypot(w, h) * s / 2 + 6)
    cx, cy = x * px_mm, y * px_mm
    x0, y0 = int(cx) - r, int(cy) - r
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + 2 * r, canvas.shape[1]), min(y0 + 2 * r, canvas.shape[0])
    if X1 <= X0 or Y1 <= Y0:
        return None
    M = np.array([[a, -b, cx - X0 - a * (w - 1) / 2 + b * (h - 1) / 2],
                  [b, a, cy - Y0 - b * (w - 1) / 2 - a * (h - 1) / 2]])
    size = (X1 - X0, Y1 - Y0)
    warped = cv2.warpAffine(art, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(mask, M, size, flags=cv2.INTER_LINEAR)
    roi = canvas[Y0:Y1, X0:X1]
    if shadow:
        sm = cv2.warpAffine(m, np.float32([[1, 0, 1.2 * px_mm * grow ** 6], [0, 1, 1.5 * px_mm * grow ** 6]]), size)
        sm = cv2.blur(sm, (max(3, int(2 * px_mm) | 1),) * 2)
        roi[:] = (roi * (1 - shadow * (sm[..., None] / 255.))).astype(np.uint8)
    al = m[..., None].astype(np.uint16)
    roi[:] = ((roi * (255 - al) + warped * al) // 255).astype(np.uint8)
    if ids is not None:
        ids[Y0:Y1, X0:X1][m > 128] = ident
    return X0, Y0, X1, Y1


def felt(w, h, rng, colour=None):
    base = np.array(FELT_BGR[rng.integers(len(FELT_BGR))] if colour is None else colour, np.float32)
    small = cv2.resize(rng.normal(0, 1, (max(h // 60, 2), max(w // 60, 2), 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0, 1, (h, w)).astype(np.float32)
    return np.clip(base * (1 + .06 * small[..., None] + .05 * fine[..., None]), 0, 255).astype(np.uint8)


def hand(canvas, x, y, deg, px_mm, tone, ids=None, scale=1.0):
    """A sleeve and hand reaching to (x, y) mm from direction `deg` (0 = from below)."""
    t = np.deg2rad(deg)
    d = np.array([np.sin(t) * -1, np.cos(t)])
    n = np.array([d[1], -d[0]])
    p = np.array([x, y])
    skin, sleeve = tone
    for img, cs, cl in ((canvas, skin, sleeve), (ids, 250, 250)):
        if img is None:
            continue
        def pt(v):
            return tuple(int(q) for q in v * px_mm)
        k = lambda mm: max(1, int(mm * px_mm * scale))
        lt = cv2.LINE_AA if img.ndim == 3 else 8
        cv2.line(img, pt(p + d * 130 * scale), pt(p + d * 900), cl, k(85), lt)
        cv2.line(img, pt(p + d * 45 * scale), pt(p + d * 135 * scale), cs, k(62), lt)
        cv2.ellipse(img, pt(p + d * 40 * scale), (k(42), k(50)), deg, 0, 360, cs, -1, lt)
        for o in (-30, -11, 9, 28):
            cv2.line(img, pt(p + (d * 30 + n * o) * scale), pt(p + (-d * (28 - abs(o) * .5) + n * o * .9) * scale), cs, k(17), lt)
        cv2.line(img, pt(p + (d * 45 + n * 40) * scale), pt(p + (d * 5 + n * 58) * scale), cs, k(18), lt)


SKIN = [(150, 180, 225), (120, 150, 205), (80, 110, 165), (50, 75, 115), (35, 50, 75)]


def tone(rng):
    s = np.array(SKIN[rng.integers(len(SKIN))]) * rng.uniform(.85, 1.1)
    c = [(235, 235, 240), (30, 30, 30), (90, 50, 40), (60, 40, 130), (110, 110, 110)][rng.integers(5)]
    return tuple(map(float, np.clip(s, 0, 255))), tuple(map(float, c))
