"""Reads one pile by drawing chips under its top one until the drawing matches the picture. No training.

A search goes down the pile chip by chip. Each chip may have slid, lies at any turn
and in its own light, and hides what lies behind it. A pixel that no chip covers must
look like the bare felt, so a picture of the empty circle is needed.

    draw = PileDrawing(view, faces)
    draw.read(frame, felt, corner, at, value)   # [Drawn, ...], every pile worth a thought, best first
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from numba import njit

LIGHTS = np.array([.35, .5, .68, .85, 1.02, 1.25])
LOG = np.log(LIGHTS).astype(np.float32)
L, C, BINS = len(LIGHTS), 4, 20         # lights; colours of a chip: three on the rim and one further in; angles within one repeat of the rim
THICK = 3.4                             # mm that a chip adds to a pile
CHIP = 39.4                             # mm, width
WIDER = 1.02
DEEP, BEAM = 12, 5                      # most chips; piles kept at every depth
STEP, REACH = .1, .42                   # places tried for a chip, in chip radii from where the one above would put it
WIDE_STEP, WIDE, AWAY = .15, .85, 2.1             # and further off, for one that slid far
FEW = 1500                              # pixels that are enough to compare places; the best few are then compared on all
AROUND = np.float32([(1, 0), (-1, 0), (0, 1), (0, -1)])
CLASSES = np.float32([.05, .15, .42, 9])                    # the best place is kept for each class of slide: a wide slide may hide a better pair
# Prices, in the units of the colour differences (CIE Lab) summed over pixels.
CAP, FELT_CAP, PALE = 65.0, 48.0, .7    # largest difference of a pixel from a chip and from felt; weight of lightness
LOCAL, FACE_LOCAL, FELT_LIGHT = 25.0, 60.0, 10.0            # a pixel lit unlike its chip's side, its face, or the usual felt
SLIDE, SLIDE2, SLID = 3000.0, 10000.0, 4000.0               # per chip radius slid, and per square of it; and the most that it can cost
CHANGE, DEARER_ABOVE = 150.0, 105.0     # another value than the chip above; and a cheaper one under a dearer one
DIM, FACE_DIM, ONE = 150.0, 4000.0, 60.0                    # side lit unlike the one above; face lit unlike the photo; any chip
SIDE_LIGHT = .6
STEEP = 5.0                             # least change of colour at the edge of a chip
STRANGE = 24.0                          # from here on a pixel isn't felt
PAPER = 55.0, .08, 22.0                 # a card's paper: least lightness, least area beside a pile (as part of a chip's face), most colour


@dataclass
class Drawn:
    cost: float
    chips: list[float]                  # values, bottom to top
    middles: list[tuple[float, float]]  # frame px of each chip's face, bottom to top


FAR_SIDE = np.deg2rad(np.arange(-95, 96, 5))                 # where a pile's top borders on the cloth: the side away from its own flank
PROFILE, ENOUGH = np.arange(.78, 1.5, .01), 28              # radii at which the edge is looked for; directions in which it must be found


def outline(frame, view, at) -> tuple[float, np.ndarray] | None:
    """The radius of the top chip whose middle is near the pixel `at`, as a multiple of what the view says, and its true middle.
    Found from the edge of its far side, where no lower chip shows. None when that isn't clear."""
    m = view.table(at)
    o, a, b, z = view.pixel([m, m + (CHIP / 2, 0, 0), m + (0, CHIP / 2, 0), m + (0, 0, 1)])
    to_px = np.c_[a - o, b - o]
    away = np.linalg.solve(to_px, z - o)
    angle = np.arctan2(away[1], away[0]) + FAR_SIDE
    round_ = np.c_[np.cos(angle), np.sin(angle), np.zeros(len(angle))] * CHIP / 2
    p = np.float32(view.pixel((m + PROFILE[:, None, None] * round_).reshape(-1, 3)).reshape(len(PROFILE), -1, 2))
    lab = to_lab(cv2.remap(frame, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)) * np.float32((PALE, 1, 1))
    unlike = np.linalg.norm(lab - np.median(lab[PROFILE > 1.25].reshape(-1, 3), 0), axis=-1)       # than the cloth around the chip
    inside = np.median(unlike[PROFILE < .95], 0)
    # The edge is where the cloth begins and goes on for a while.
    cloth = np.lib.stride_tricks.sliding_window_view(unlike < np.maximum(inside / 2, STEEP), 8, 0).all(-1)
    r = np.where(cloth.any(0) & (inside > 2 * STEEP), PROFILE[cloth.argmax(0)], np.nan)
    use = (r > .85) & (r < 1.3)
    # A middle that is a little off makes the radius wax and wane around the edge.
    waves = np.c_[np.ones(len(FAR_SIDE)), np.cos(FAR_SIDE), np.sin(FAR_SIDE)]
    for _ in range(3):
        if use.sum() < ENOUGH:
            return None
        x = np.linalg.lstsq(waves[use], r[use], rcond=None)[0]
        off = np.abs(np.nan_to_num(r, nan=9) - waves @ x)
        use &= off < max(.03, 1.5 * np.median(off[use]))
    if use.sum() < ENOUGH:
        return None
    c, s = np.cos(angle[len(angle) // 2]), np.sin(angle[len(angle) // 2])
    return float(x[0]) - SOFT / np.sqrt(np.abs(np.linalg.det(to_px))), view.pixel([m + np.array([x[1] * c - x[2] * s, x[1] * s + x[2] * c, 0]) * CHIP / 2])[0]


def to_lab(bgr):
    return cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


SOFT = .7                               # px that a chip's soft edge reaches out into the cloth, as `outline` finds it
BLUR = .96                              # how much of that radius a chip's own colours fill
AT_EDGE = .9, .92, .94


def rim(patch, radius: float | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """The colours of a chip seen from above (BGR), how much each angle has of the first three, and how often the rim repeats.

    radius: of the chip in the photo, where that and the middle are known. Then the colours are taken right at the edge, as the side has them."""
    return _rim(patch.tobytes(), patch.shape, patch.dtype.str, radius)


@lru_cache(64)                          # every new shoe and every correction of the map starts with the same photos
def _rim(data: bytes, shape, dtype, radius: float | None) -> tuple[np.ndarray, np.ndarray, int]:
    patch, n = np.frombuffer(data, dtype).reshape(shape), 360
    a = np.deg2rad(np.arange(n) + .5)
    lab, c = to_lab(patch), (patch.shape[0] - 1) / 2

    def ring(im, x, y, r):
        return cv2.remap(im, np.float32(x + r * np.cos(a))[None], np.float32(y + r * np.sin(a))[None], cv2.INTER_LINEAR)[0].astype(float)

    def repeats(edge, times):
        """How much more the colour changes within a repeat than between repeats."""
        q = edge.reshape(times, n // times, 3)
        return q.mean(0).var(0).sum() - 1.5 * q.var(0).mean(0).sum()

    # The photo may be cut a little off the middle.
    off, radii = ([0], [radius]) if radius else (np.arange(-3, 3.1, .5), (28.5, 29.5, 30.5, 31.5))
    edges = [(np.mean([ring(lab, c + x, c + y, k * r) for k in (AT_EDGE if radius else (.84, .89, .93))], 0), c + x, c + y, r) for x in off for y in off for r in radii]
    found = [max((repeats(edge, times), times, x, y, r) for edge, x, y, r in edges) for times in (3, 4, 5, 6, 8, 10, 12)]
    best = max(f[0] for f in found)
    # A rim that repeats 12 times does so 6, 4 and 3 times as well.
    _, times, x, y, r = max((f for f in found if f[0] > .6 * best), key=lambda f: f[1]) if best > 0 else (0, 1, c, c, radius or 30.5)
    turn = np.median(np.mean([ring(patch, x, y, k * r) for k in (AT_EDGE if radius else (.86, .89, .92))], 0).reshape(times, n // times, 3), 0)
    # Angles where one colour runs into the next blur both, so the three colours are found without them.
    row = to_lab(turn[None])[0]
    steep = np.linalg.norm(np.roll(row, -2, 0) - np.roll(row, 2, 0), axis=1)
    pure = row[steep <= np.quantile(steep, .6)]
    cv2.setRNGSeed(1)
    _, _, middle = cv2.kmeans(np.float32(pure), 3, None, (3, 40, .1), 5, cv2.KMEANS_PP_CENTERS)
    label = np.linalg.norm(row[:, None] - middle[None], axis=-1).argmin(1)
    colours = np.array([np.median(turn[(label == k) & (steep <= np.quantile(steep, .6))], 0) if (label == k).any() else turn.mean(0) for k in range(3)]
                       + [np.median(np.r_[ring(patch, x, y, .6 * r), ring(patch, x, y, .64 * r)], 0)])
    share = np.zeros((BINS, 3))
    np.add.at(share, (np.arange(len(turn)) * BINS // len(turn), label), 1)
    return colours, share / np.maximum(share.sum(1, keepdims=True), 1), times


class PileDrawing:
    def __init__(self, view, faces: dict[float, np.ndarray], radii: dict[float, float] | None = None, flanks: dict | None = None):
        """faces: for each value a BGR picture of the chip from above, as bets.cut_face gives it.
        radii: the chip's radius in those pictures that show it whole, with its middle in the middle.
        flanks: how the sides of those chips look, as `flank` gives it."""
        self.view, self.names, self.height = view, sorted(faces), view.height()
        v = len(self.names)
        self.colours, self.sides = np.zeros((2, v, C, L, 3), np.float32)
        self.share, self.times = np.zeros((v, BINS, 3), np.float32), np.zeros(v, np.int64)
        for k, name in enumerate(self.names):
            self.colours[k], self.sides[k], self.share[k], self.times[k] = self.learn(faces[name], (radii or {}).get(name), (flanks or {}).get(name))
        a = np.arange(-20, 21) * STEP
        x, y = (q.ravel() for q in np.meshgrid(a, a))
        near = np.hypot(x, y) <= REACH
        self.places = np.float32(np.c_[np.r_[x[near], .045, -.045, 0, 0], np.r_[y[near], 0, 0, .045, -.045]])
        a = np.arange(-6, 7) * WIDE_STEP
        x, y = (q.ravel() for q in np.meshgrid(a, a))
        far = (np.hypot(x, y) > REACH) & (np.hypot(x, y) <= WIDE)
        self.places = np.r_[self.places, np.float32(np.c_[x[far], y[far]])]
        a = np.array([-.045, 0, .045])
        self.straight = np.float32([(x, y) for x in a for y in a])

    @staticmethod
    def learn(face, radius: float | None = None, flank=None):
        """The colours of a chip's face and of its side in every light, and how its rim goes round."""
        colours, share, times = rim(face, radius)
        side = colours.copy()
        if flank is not None:                   # the side is a deeper colour than the edge of the face, which shines
            angles, seen = flank
            turn = angles / (2 * np.pi) * times
            spot = share[((turn - np.floor(turn)) * BINS).astype(int) % BINS]
            for k in range(3):
                if (spot[:, k] > .8).sum() >= 5:
                    side[k] = np.median(seen[spot[:, k] > .8], 0) / SIDE_LIGHT
        return *(np.array([to_lab((c * light)[None])[0] for light in LIGHTS]).transpose(1, 0, 2) for c in (colours, side)), share, times

    def read(self, frame, felt, corner, at, value: float, others=(), size: float = 1.0, own=None) -> list[Drawn]:
        """felt: the empty place, whose top left pixel lies at `corner` of the frame. at: frame px of the top chip's middle.
        others: middles of top chips of piles nearer to the camera, whose pixels are left out.
        size: how wide the top chip looks, as a multiple of one that lies on the table.
        own: (picture, radius, flank) of this very top chip, whole. It shows its value in the light of this place."""
        view, at = self.view, np.asarray(at, float)
        m = view.table(at)
        o, a, b, z = view.pixel([m, m + (CHIP / 2, 0, 0), m + (0, CHIP / 2, 0), m + (0, 0, THICK)])
        radii = np.linalg.inv(np.c_[a - o, b - o])          # from px to chip radii on the table
        down = np.float32(radii @ (o - z))                  # one chip lower
        half = np.abs(np.c_[a - o, b - o]).sum(1)
        corner = np.asarray(corner)
        lo = np.maximum(np.floor(at - corner - AWAY * half), 0).astype(int)
        hi = np.minimum(at - corner + AWAY * half + (0, 6 * abs(z[1] - o[1])), felt.shape[1::-1]).astype(int)
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        px = np.c_[x.ravel(), y.ravel()] + corner
        # Without the reader's own measure of the map, a pile is drawn without perspective, as `thick` was found that way.
        flat = np.linalg.solve(view.P[:, [0, 1, 3]], np.c_[px, np.ones(len(px))].T)
        q = np.float32((flat[:2] / flat[2]).T - m[:2]) / np.float32(CHIP / 2) if view.corrected else np.float32((px - at) @ radii.T)    # chip radii on the plane of the top chip's face
        use = (np.hypot(*q.T) > .55) & (np.abs(q[:, 0]) < AWAY)
        cut = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
        seen = to_lab(frame[corner[1] + lo[1]:corner[1] + hi[1], corner[0] + lo[0]:corner[0] + hi[0]])
        bare = self.unlike_felt(seen, felt[cut])
        use &= ~self.behind(bare, q.reshape(*bare.shape, 2), down).ravel()
        bare = self.on_paper(seen, bare, q.reshape(*bare.shape, 2), down)
        bare = bare.ravel()[use]
        q, seen = q[use], seen.reshape(-1, 3)[use]
        top, colours, share, times = self.names.index(value), self.colours, self.share, self.times
        sides = self.sides
        if own is not None:
            colours, sides, share, times = colours.copy(), sides.copy(), share.copy(), times.copy()
            colours[top], sides[top], share[top], times[top] = self.learn(*own)
        side, face = _unlike(seen, sides, LOCAL), _unlike(seen, colours, FACE_LOCAL)
        free = np.ones(len(q), np.bool_)
        for p in others:
            _hide(q, free, down * 4, *np.float32(radii @ (np.asarray(p) - at)), 1.05)

        lower = 1 - THICK / self.height if view.corrected else 1.0

        def below(free, middle, light, size, places=None):
            only_side = light is None
            price = np.r_[DIM * np.abs(LOG - (np.log(SIDE_LIGHT) if only_side else LOG[light])), FACE_DIM * np.abs(LOG)].astype(np.float32)
            places = np.zeros((1, 2), np.float32) if only_side else places
            size = np.float32(size)
            chips = _best_chips(q / size, free, side, face, bare, down / size, share, times, price, np.float32(middle) / size, places, only_side)
            chips[..., 1:3] *= size
            return chips

        def hide(free, middle, size, wider=WIDER if own is None else WIDER / BLUR):
            free = free.copy()
            _hide(q, free, down, *np.float32(middle), (wider * size) ** 2)
            return free

        cost, _, _, light = min((tuple(c) for c in below(free, (0, 0), None, size)[:, top]), key=lambda c: c[0])
        first = (cost, [top], [np.zeros(2)], int(light), hide(free, (0, 0), size))
        done = [first]
        # Free to slide, a chip is drawn over the next one's edge too readily. So a pile that stands straight is tried by itself.
        for places in (self.places, self.straight):
            beam, least = [first], cost
            for n in range(1, DEEP):
                smaller = size * lower ** n
                more = []
                for c0, values, middles, light, free in beam:
                    for chips in below(free, middles[-1] + down, light, smaller, places):
                        for v, (c, px, py, l) in enumerate(chips):
                            if c < 1e8:
                                dear = CHANGE * (v != values[-1]) + DEARER_ABOVE * (v < values[-1])
                                more.append((c0 + c + ONE + dear, [*values, v], [*middles, np.array([px, py])], int(l), free))
                more = sorted(more, key=lambda m: m[0])[:BEAM]
                if not more or more[0][0] > least + 600:
                    done += more
                    break
                beam = [(c, v, m, l, hide(f, m[-1], smaller)) for c, v, m, l, f in more if c < least + 1500]
                least = min(least, beam[0][0])
                done += beam
        back = np.linalg.inv(radii)
        return [Drawn(float(c), [self.names[k] for k in v[::-1]], [tuple(at + back @ p) for p in m[::-1]]) for c, v, m, *_ in sorted(done, key=lambda d: d[0])]

    @staticmethod
    def behind(bare, q, down):
        """The pixels behind the pile that show a card or another pile: what reaches further than a chip of this one could."""
        far = np.hypot(q[..., 0], q[..., 1])
        there = (bare > STRANGE) & (far > 1.04) & (q @ down < 0)
        # A pale line printed on the felt hardly shows where a card covers it, and must not cut the card in two.
        size = max(int(.3 / abs(q[0, 1, 0] - q[0, 0, 0])), 1)
        n, label = cv2.connectedComponents(cv2.morphologyEx(there.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)), connectivity=4)
        long = np.zeros(n, bool)
        long[label[there & (far > AWAY - .1)]] = True
        return there & long[label]

    @staticmethod
    def on_paper(seen, bare, q, down):
        """How far each pixel is from bare felt or, where the pile lies on a card or touches one, from the card's paper."""
        far, along = np.hypot(q[..., 0], q[..., 1]), q @ down / np.hypot(*down)
        # What can't be this pile: beside it or behind it.
        there = (bare > STRANGE) & (far > 1.15) & (far < AWAY) & ((along < 0) | (np.abs(q @ np.float32((-down[1], down[0]))) / np.hypot(*down) > 1.15))
        pale = there & (seen[..., 0] > PAPER[0])
        if pale.sum() < PAPER[1] * (far < 1).sum():
            return bare
        paper = np.median(seen[pale], 0)
        off = np.linalg.norm((seen - paper) * np.float32((PALE, 1, 1)), axis=-1)
        if np.hypot(*paper[1:]) > PAPER[2] or (off[pale] < 10).mean() < .6:
            return bare
        return np.minimum(bare, off)

    @staticmethod
    def unlike_felt(seen, felt):
        """How far each pixel is from bare felt, in any shade and moved by a pixel at most."""
        out = np.full(seen.shape[:2], FELT_CAP, np.float32)
        for light in (.45, .6, .8, 1, 1.15):
            lab = to_lab(felt * np.float32(light))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    d = (seen - np.roll(lab, (dy, dx), (0, 1))) * np.float32((PALE, 1, 1))
                    out = np.minimum(out, np.sqrt((d * d).sum(-1)) + FELT_LIGHT * abs(np.log(light)))
        return out


@njit(cache=True, fastmath=True, nogil=True)
def _unlike(seen, colours, local):
    """How far each pixel is from each colour in each light. A pixel may be lit unlike its chip, at a price."""
    n, V = len(seen), len(colours)
    out = np.empty((n, V, C, L), np.float32)
    e = np.empty(L, np.float32)
    for i in range(n):
        for v in range(V):
            for c in range(C):
                for l in range(L):
                    p = colours[v, c, l]
                    e[l] = np.sqrt(((seen[i, 0] - p[0]) * PALE) ** 2 + (seen[i, 1] - p[1]) ** 2 + (seen[i, 2] - p[2]) ** 2)
                for l in range(L):
                    best = CAP
                    for j in range(L):
                        best = min(best, e[j] + local * abs(LOG[l] - LOG[j]))
                    out[i, v, c, l] = best
    return out


@njit(cache=True, fastmath=True, nogil=True)
def _hide(q, free, down, cx, cy, r2):
    """Takes away the pixels that a chip covers, side and face."""
    dd = down[0] ** 2 + down[1] ** 2
    for i in range(len(q)):
        if free[i]:
            x, y = q[i, 0] - cx, q[i, 1] - cy
            s = min(max((x * down[0] + y * down[1]) / dd, 0), 1)
            free[i] = (x - s * down[0]) ** 2 + (y - s * down[1]) ** 2 > r2


@njit(cache=True, fastmath=True, nogil=True)
def _chip(q, side, face, bare, down, share, times, price, cx, cy, only_side, S, T, inner, out, few_rim):
    """Cost of a chip of every value with its face's middle at (cx, cy), less that of the felt it hides: out[value] = cost, light."""
    V = len(share)
    S[:], T[:], inner[:] = 0, 0, 0
    dd = down[0] ** 2 + down[1] ** 2
    felt, rim_pixels = np.float32(0), 0
    for i in range(len(q)):
        x, y = q[i, 0] - cx, q[i, 1] - cy
        r2 = x * x + y * y
        if r2 <= 1:
            if only_side:
                continue
            felt += bare[i]
            if r2 < .52:
                for v in range(V):
                    for l in range(L):
                        inner[v, l] += face[i, v, 3, l]
                continue
            rim_pixels += 1
            into, unlike = T, face
        else:
            b = x * down[0] + y * down[1]
            under = b * b - dd * (r2 - 1)
            if b <= 0 or under < 0:
                continue
            s = (b - np.sqrt(under)) / dd
            if s > 1:
                continue
            x -= s * down[0]
            y -= s * down[1]
            felt += bare[i]
            into, unlike = S, side
        turn = np.arctan2(y, x) / (2 * np.pi) + 1
        for v in range(V):
            a = turn * times[v]
            k = min(int((a - np.floor(a)) * BINS), BINS - 1)
            for c in range(3):
                for l in range(L):
                    into[v, k, c, l] += unlike[i, v, c, l]
    much = min(rim_pixels / few_rim, 1)
    s, t = np.empty(L, np.float32), np.empty(L, np.float32)
    for v in range(V):
        out[v, 0] = 1e9
        for turned in range(BINS):
            s[:], t[:] = 0, 0
            for k in range(BINS):
                for c in range(3):
                    w = share[v, (k + turned) % BINS, c]
                    if w > .01:
                        for l in range(L):
                            s[l] += w * S[v, k, c, l]
                            t[l] += w * T[v, k, c, l]
            best, light, best_face = np.float32(1e9), 0, np.float32(1e9)
            for l in range(L):
                if s[l] + price[l] < best:
                    best, light = s[l] + price[l], l
                best_face = min(best_face, t[l] + inner[v, l] + price[L + l] * much)
            if best + best_face - felt < out[v, 0]:
                out[v, 0], out[v, 1] = best + best_face - felt, light


@njit(cache=True, fastmath=True, nogil=True)
def _best_chips(q, free, side, face, bare, down, share, times, price, middle, places, only_side):
    """The best chip under the ones already drawn: [class of slide, value] = cost, x, y, light."""
    V = len(share)
    best = np.full((len(CLASSES), V, 4), 1e9, np.float32)
    S, T = np.empty((V, BINS, 3, L), np.float32), np.empty((V, BINS, 3, L), np.float32)
    inner, out = np.empty((V, L), np.float32), np.empty((V, 2), np.float32)
    # only the pixels that some place of this chip can show
    reach = (np.sqrt((places ** 2).sum(1).max()) + 1.1) ** 2
    dd = down[0] ** 2 + down[1] ** 2
    keep = np.zeros(len(q), np.bool_)
    for i in range(len(q)):
        if free[i]:
            x, y = q[i, 0] - middle[0], q[i, 1] - middle[1]
            s = min(max((x * down[0] + y * down[1]) / dd, 0), 1)
            keep[i] = (x - s * down[0]) ** 2 + (y - s * down[1]) ** 2 <= reach
    q, side, face, bare = q[keep], side[keep], face[keep], bare[keep]
    # to compare many places, some of the pixels do
    thin = max(len(q) // FEW, 1) if len(places) >= 10 else 1
    few = q[::thin], side[::thin], face[::thin], bare[::thin]

    def attempt(x, y, thin):
        r = np.sqrt(x * x + y * y)
        if thin > 1:
            _chip(*few, down, share, times, price / thin, middle[0] + x, middle[1] + y, only_side, S, T, inner, out, 40 / thin)
            out[:, 0] *= thin
        else:
            _chip(q, side, face, bare, down, share, times, price, middle[0] + x, middle[1] + y, only_side, S, T, inner, out, 40.0)
        k = 0
        while r > CLASSES[k]:
            k += 1
        for v in range(V):
            cost = out[v, 0] + min(SLIDE * r + SLIDE2 * r * r, SLID)
            if cost < best[k, v, 0]:
                best[k, v, 0], best[k, v, 1], best[k, v, 2], best[k, v, 3] = cost, middle[0] + x, middle[1] + y, out[v, 1]

    for p in places:
        attempt(p[0], p[1], thin)
    if len(places) < 10:
        return best
    if thin > 1:
        found = best.copy()
        best[:, :, 0] = 1e9
        limit = found[:, :, 0].min() + 3000
        for k in range(len(CLASSES)):
            for v in range(V):
                if found[k, v, 0] <= limit:
                    attempt(found[k, v, 1] - middle[0], found[k, v, 2] - middle[1], 1)
    limit = best[:, :, 0].min() + 1500
    for k in range(len(CLASSES)):
        for v in range(V):
            if best[k, v, 0] > limit:
                continue
            step = STEP / 2 if k == 0 else STEP
            for _ in range(2):
                step /= 2
                for _ in range(2):
                    cost, x, y = best[k, v, 0], best[k, v, 1] - middle[0], best[k, v, 2] - middle[1]
                    for turn in range(4):
                        attempt(x + step * AROUND[turn, 0], y + step * AROUND[turn, 1], 1)
                    if best[k, v, 0] >= cost:
                        break
    return best
