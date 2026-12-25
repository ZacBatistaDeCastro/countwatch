"""Draws stacks of made-up chips as a camera above the table sees them, unrolled the way bets.py unrolls them.

Everything is invented (chip designs, felts, light), so nothing here depends on anybody's footage.
"""
import cv2
import numpy as np

COLS, FACE, STEP, DEEP = 64, 10, 6, 14          # strip: columns, rows on the top face, rows per chip, chips deep
ROWS = FACE + STEP * DEEP
SPREAD = np.deg2rad(82)


def hsv(r, h=None, s=None, v=None):
    c = np.uint8([[[int((r.uniform(0, 180) if h is None else h) % 180), int(r.uniform(90, 255) if s is None else s), int(r.uniform(40, 240) if v is None else v)]]])
    return cv2.cvtColor(c, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def colour(r):
    k = r.random()
    if k < .2: return hsv(r, s=r.uniform(0, 60), v=r.uniform(20, 70))
    if k < .35: return hsv(r, s=r.uniform(0, 40), v=r.uniform(170, 250))
    return hsv(r)


def design(r):
    """One value of chip: a base colour, edge spots and a face."""
    base = colour(r)
    m = int(r.choice([0, 3, 4, 6, 6, 8, 8]))
    spot = colour(r)
    while np.abs(spot - base).sum() < 120: spot = colour(r)
    return dict(base=base, spot=spot, stripe=colour(r) if r.random() < .5 else None, m=m, w=r.uniform(.12, .3), label=colour(r) if r.random() < .3 else hsv(r, s=r.uniform(0, 40), v=r.uniform(200, 250)),
                inner=r.uniform(.5, .75), ring=colour(r), rim=r.uniform(.5, .95), reach=r.uniform(.6, .9), text=r.integers(1 << 30))


def edge(d, turn):
    """Colour along a chip's circumference, for angles in radians."""
    u = (turn / (2 * np.pi) * max(d['m'], 1)) % 1
    out = np.broadcast_to(d['base'], (*u.shape, 3)).copy()
    if d['m']:
        w = d['w'] * d['m'] / 6 + .1
        out[u < w] = d['spot']
        if d['stripe'] is not None: out[np.abs(u - w / 2) < w / 6] = d['stripe']
    return out


def felt(r, h, w):
    im = np.empty((h, w, 3), np.uint8); im[:] = hsv(r, s=r.uniform(0, 255), v=r.uniform(20, 130))
    for _ in range(r.integers(0, 7)):
        c = colour(r).tolist(); p = [tuple(int(x) for x in (r.uniform(0, w), r.uniform(0, h))) for _ in range(3)]
        k = r.integers(4)
        if k == 0: cv2.line(im, p[0], p[1], c, int(r.integers(1, 9)), cv2.LINE_AA)
        elif k == 1: cv2.ellipse(im, p[0], (int(r.uniform(20, w)), int(r.uniform(20, w))), 0, 0, 360, c, int(r.choice([-1, 2, 5])), cv2.LINE_AA)
        elif k == 2: cv2.putText(im, chr(r.integers(48, 91)), p[0], cv2.FONT_HERSHEY_TRIPLEX, r.uniform(1, 5), c, int(r.integers(2, 9)), cv2.LINE_AA)
        else: cv2.fillPoly(im, [np.int32(p)], c, cv2.LINE_AA)
    return im.astype(np.float32)


def draw_stack(r, im, cx, cy, W, e, d, chips, sloppy):
    """Paints `chips` (bottom to top) with the bottom chip's foot at (cx, cy). Returns the centre of the top face."""
    R, b = W / 2, W / 2 * np.sin(e)
    ys, xs = np.mgrid[:im.shape[0], :im.shape[1]].astype(np.float32)
    light = r.uniform(-.25, .25); lean = r.normal(0, sloppy * .3, 2)
    # soft shadow on the felt
    s = np.exp(-(np.maximum(np.hypot((xs - cx - r.uniform(-3, 3)) / R, (ys - cy) / b) - 1, 0) * r.uniform(5, 15)) ** 1)
    im *= (1 - r.uniform(.2, .8) * s)[..., None]
    wall_dark, seam = r.uniform(.5, 1.05), r.uniform(.25, .9)
    x, y = cx, cy
    slid, slides = np.zeros(2), r.random() < .5         # hands put piles down in parts, and a part often lands askew
    for i, c in enumerate(chips):
        if slides and i and r.random() < .4:
            a = r.uniform(0, 2 * np.pi)
            slid = slid + np.array([np.cos(a), np.sin(a)]) * W * r.uniform(.02, .2) * (1 if i < 4 else .3)
        x = cx + slid[0] + lean[0] * i + r.normal(0, sloppy)
        y = cy - d * (i + 1) + (slid[1] + lean[1] * i + r.normal(0, sloppy)) * np.sin(e)
        turn = r.uniform(0, 7)
        X0, X1, Y0, Y1 = max(int(x - R) - 1, 0), int(x + R) + 2, max(int(y - b) - 1, 0), int(y + b + d) + 2
        part = im[Y0:Y1, X0:X1]
        px, py = xs[Y0:Y1, X0:X1], ys[Y0:Y1, X0:X1]
        u = (px - x) / R; ok = np.abs(u) < 1
        v = (py - y - b * np.sqrt(np.maximum(1 - u * u, 0))) / d
        side = ok & (v >= 0) & (v <= 1)
        a = np.arcsin(np.clip(u[side], -1, 1))
        prof = 1 - (1 - seam) * np.clip(np.abs(v[side] - .5) * 2, 0, 1) ** 4
        part[side] = edge(c, a + turn) * (wall_dark * prof * (1 + light * np.sin(a)) * (.75 + .25 * np.cos(a)))[:, None]
        w = (py - y) / b
        q = np.hypot(u, w); f = q <= 1; ang = np.arctan2(u[f], w[f])
        col = edge(c, ang + turn); qq = q[f]
        col[qq < c['reach']] = c['base']; col[qq < c['inner'] + .08] = c['ring']; col[qq < c['inner']] = c['label']
        col[qq > .95] *= c['rim']
        part[f] = col
    k = R * c['inner'] * .8; ink = np.zeros(im.shape[:2], np.uint8)
    for _ in range(r.integers(1, 5)):
        cv2.putText(ink, chr(r.integers(48, 91)), (int(x + r.uniform(-k, k * .6)), int(y + r.uniform(-k * .4, k * .6))), cv2.FONT_HERSHEY_TRIPLEX, W / 110, 255, 1, cv2.LINE_AA)
    im *= (1 - ink / 300)[..., None]
    return x, y


def unroll(im, c, A, B, Z, cols=COLS):
    """A strip down the near side of a stack. A and B are the chip's radius along the image of two table directions, Z one chip's height."""
    # the angle at which the wall faces the camera: where the outline runs along Z
    phi0 = np.arctan2(*(np.linalg.solve(np.c_[A, B], -np.asarray(Z))[::-1]))
    phi = phi0 + np.linspace(SPREAD, -SPREAD, cols)
    ring = np.outer(np.cos(phi), A) + np.outer(np.sin(phi), B)
    rows = [np.asarray(c) + ring * q for q in np.linspace(.7, 1, FACE, endpoint=False)]
    rows += [np.asarray(c) + ring - np.asarray(Z) * (k + .5) / STEP for k in range(STEP * DEEP)]
    p = np.float32(rows)
    return cv2.remap(im, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sample(seed):
    r = np.random.default_rng(seed)
    W = r.uniform(50, 130); e = np.deg2rad(r.uniform(32, 68)); d = W * r.uniform(.08, .1) * np.cos(e)
    n = int(r.choice([r.integers(1, 4), r.integers(4, 7), r.integers(7, 13)], p=[.55, .25, .2]))
    S = 2; Wb, db = W * S, d * S
    w, h = int(Wb * 1.9), int(Wb * np.sin(e) * 1.9 + db * 15)
    im = felt(r, h, w)
    values = [design(r) for _ in range(4)]
    def pile(k):
        out = []
        while len(out) < k: out += [values[r.integers(4)]] * int(r.integers(1, k + 1))
        return out[:k]
    cx, cy = w / 2 + r.uniform(-4, 4), Wb * np.sin(e) * .7 + db * 13
    slop = Wb * r.choice([.006, .015, .03, .06], p=[.3, .4, .25, .05])
    others = []
    for _ in range(r.integers(0, 3)):
        a = r.uniform(-.2, np.pi + .2); far = Wb * r.uniform(1.02, 1.6)
        others.append((cx + np.cos(a) * far, cy + np.sin(a) * far * np.sin(e), pile(int(r.integers(1, 9)))))
    todo = sorted(others + [(cx, cy, pile(n))], key=lambda o: o[1])
    for x, y, chips in todo:
        at = draw_stack(r, im, x, y, Wb, e, db, chips, slop)
        if (x, y) == (cx, cy): c = np.array(at)
    im = cv2.GaussianBlur(im, (0, 0), S * r.uniform(.3, .9))
    im = cv2.resize(im, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA)
    im = im * r.uniform(.75, 1.25) * r.uniform(.88, 1.12, 3) + r.uniform(0, 20)
    im += r.normal(0, r.uniform(0, 3), im.shape)
    if r.random() < .3: im = cv2.addWeighted(im.astype(np.float32), 1.6, cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1), -.6, 0)
    im = np.clip(im, 0, 255).astype(np.uint8)
    im = cv2.imdecode(cv2.imencode('.jpg', im, [1, int(r.integers(70, 97))])[1], 1)
    c = (c + .5) / S - .5 + r.normal(0, W * .008, 2)
    guess = W * r.normal(1, .01)
    A, B = np.array([guess / 2, 0]), np.array([0, guess / 2 * np.sin(e + r.normal(0, .02))])
    return unroll(im, c, A, B, np.array([0, -guess * .088 * np.cos(e)])), n, im


def pair(i):
    return sample(i)[:2]


if __name__ == '__main__':
    import sys
    from multiprocessing import Pool
    if sys.argv[1] == 'show':
        t = [sample(i) for i in range(12)]
        for i, (s, n, im) in enumerate(t):
            a = np.zeros((330, 460, 3), np.uint8); q = min(320 / im.shape[0], 1.9); b = cv2.resize(im, None, fx=q, fy=q); b = b[:330, :250]; a[:b.shape[0], :b.shape[1]] = b
            a[:ROWS * 3, 255:255 + 192] = cv2.resize(s, (192, ROWS * 3), interpolation=0); cv2.putText(a, str(n), (260, 320), 0, 1, (0, 255, 255), 2); t[i] = a
        cv2.imwrite('c/syn.jpg', np.vstack([np.hstack(t[i:i + 4]) for i in (0, 4, 8)]))
    else:
        import time; t = time.time()
        N, first, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
        with Pool(4) as p: got = p.map(pair, range(first, first + N), 100)
        np.savez(out, x=np.stack([g[0] for g in got]), n=np.array([g[1] for g in got])); print(time.time() - t)
