"""Draws stacks of invented chips seen by a slanted camera, with a label per pixel: which chip from the top.
Nothing here comes from any footage: designs, colours, felts and light are all random."""
import cv2, numpy as np, sys, time
from numba import njit
cv2.setNumThreads(1)
H, W, RW, STEP, FRONT = 208, 96, 30., 6., 140.        # crop: rows, columns, face half width, rows per chip, row of the face's near edge
RATIO = .1015                                          # chip thickness / width
TEX = 96

def hsv(r, h=None, s=None, v=None):
    c = np.uint8([[[int((r.uniform(0, 180) if h is None else h) % 180), int(np.clip(r.uniform(90, 255) if s is None else s,0,255)), int(np.clip(r.uniform(50, 245) if v is None else v,0,255))]]])
    return cv2.cvtColor(c, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)

def colour(r):
    k = r.random()
    if k < .22: return hsv(r, s=r.uniform(0, 110), v=r.uniform(15, 75))      # black, dark
    if k < .38: return hsv(r, s=r.uniform(0, 45), v=r.uniform(170, 252))     # white, pale
    if k < .46: return hsv(r, s=r.uniform(0, 60), v=r.uniform(80, 180))      # grey
    return hsv(r)

def other(r, c, far=110):
    for _ in range(30):
        q = colour(r)
        if np.abs(q - c).sum() > far: break
    return q

_y, _x = np.mgrid[:TEX, :TEX].astype(np.float32); _y = (_y + .5) / TEX * 2 - 1; _x = (_x + .5) / TEX * 2 - 1
_q, _a = np.hypot(_x, _y), np.arctan2(_x, _y)

def design(r, like=None):
    """One value of chip: (face texture, rim texture along the angle)."""
    base = colour(r)
    share = like is not None and r.random() < .6
    if share:
        while np.abs(base - like['base']).sum() < 90: base = colour(r)
    if share: d = dict(like); d['base'] = base                                 # same mould and spots, other base colour
    else:
        spot = other(r, base)
        d = dict(base=base, spot=spot, m=int(r.choice([0, 3, 4, 5, 6, 8, 8, 10], p=[.05, .1, .15, .1, .25, .15, .1, .1])), w=r.uniform(.2, .62), mid=r.uniform(.25, .5) if r.random() < .55 else 0,
                 stripe=other(r, spot), wing=r.random() < .2, wingc=colour(r), flare=r.uniform(-.6, .8), reach=r.uniform(.62, .86), inner=r.uniform(.5, .74),
                 label=hsv(r, s=r.uniform(0, 35), v=r.uniform(215, 255)) if r.random() < .8 else colour(r),
                 rings=[(r.uniform(.01, .05), colour(r)) for _ in range(r.integers(1, 5))], glyph=r.random() < .5, gc=other(r, base), notch=r.random() < .25,
                 rimw=r.uniform(.85, 1.1), rimplain=r.random() < .06, ring_text=r.random() < .6, big=r.uniform(.5, 1.1), ink=hsv(r, s=r.uniform(0, 160), v=r.uniform(10, 110)))
        if like is not None and r.random() < .4:                               # only the accent colours are shared
            d['spot'], d['stripe'] = like['spot'], like['stripe']
            if r.random() < .5: d['label'], d['rings'] = like['label'], like['rings']
    base = d['base']; m = d['m']
    def segs(ang, q, w0):
        out = np.broadcast_to(base, (*ang.shape, 3)).copy()
        if m:
            p = (ang / (2 * np.pi) * m) % 1; p = np.minimum(p, 1 - p) * 2       # 0 at a spot's middle, 1 between spots
            w = w0 * (1 + d['flare'] * (1 - q) * 2)
            if d['wing']: out[p < w * 1.35] = d['wingc']
            out[p < w] = d['spot']
            if d['mid']: out[p < w * d['mid']] = d['stripe']
        return out
    f = segs(_a, np.clip(_q, 0, 1), d['w'])
    lim = d['reach'] + (.04 * np.cos(_a * m * 3) if d['notch'] else 0)
    f[_q < lim] = base
    if d['glyph'] and m:
        for k in range(m):
            t = (k + .5) * 2 * np.pi / m; x, y = np.sin(t) * .85, np.cos(t) * .85
            M = cv2.getRotationMatrix2D((TEX / 2 + x * TEX / 2, TEX / 2 + y * TEX / 2), np.rad2deg(t), 1)
            if k < 4 or True:
                P = np.float32([(-.07, .03), (-.05, -.05), (0, .01), (.05, -.05), (.07, .03)])
                c, s = np.cos(-t), np.sin(-t); P = P @ np.float32([[c, s], [-s, c]]) + (x, y)
                cv2.polylines(f, [np.int32((P + 1) / 2 * TEX * 16)], False, d['gc'].tolist(), 1, cv2.LINE_AA, 4)
    e = d['inner'] + .02
    e = e + sum(w for w, _ in d['rings'])
    for w, c in d['rings']: f[_q < e] = c; e -= w
    f[_q < d['inner']] = d['label']
    # print on the label
    ink = np.zeros((TEX, TEX), np.uint8); t = r.choice(['$', '']) + str(r.choice([1, 2, 5, 10, 20, 25, 50, 100, 250, 500, 1000])); z = d['big'] * .8 * d['inner'] * TEX / 60 / max(len(t), 2) * 2.2
    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_TRIPLEX, z, 1); cv2.putText(ink, t, (int(TEX / 2 - tw / 2), int(TEX / 2 + th / 2)), cv2.FONT_HERSHEY_TRIPLEX, z, 255, int(r.integers(1, 3)), cv2.LINE_AA)
    if d['ring_text']:
        for k in np.linspace(0, 2 * np.pi, 22, endpoint=False):
            if r.random() < .75: cv2.circle(ink, (int(TEX / 2 * (1 + np.sin(k) * d['inner'] * .82)), int(TEX / 2 * (1 + np.cos(k) * d['inner'] * .82))), 1, 170, -1, cv2.LINE_AA)
    k = ink[..., None] / 255. * .85; f = f * (1 - k) + d['ink'] * k
    a = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    rim = segs(a, np.ones(256), d['w'] * d['rimw'])
    if d['rimplain']: rim[:] = base
    d['face'], d['rim'] = f.astype(np.float32), rim.astype(np.float32)
    return d

@njit(cache=True, fastmath=True)
def trace(im, lab, C, own, first, count, faces, rims, idx, turn, R, T, se, ce, L, sh, ao, seam, wall, lamb, gloss, shades, bev, bv, tb, grad):
    """im: felt, painted over. C: (chips,2) table positions of the chip middles. Piles are given nearest first: first[], count[] (bottom to top)."""
    h, w = lab.shape; np_ = len(first); nl = np.hypot(L[0], L[1]) + 1e-6
    for j in range(h):
        for i in range(w):
            hit = -1; kind = 0; X = float(i); Y = 0.; Z = 0.
            for p in range(np_):
                a, n = first[p], count[p]
                if abs(X - C[a, 0]) > 2.2 * R: continue
                for k in range(n - 1, -1, -1):
                    c = a + k; dx = X - C[c, 0]
                    if dx * dx >= R * R: continue
                    zt = (k + 1) * T; y = (j + zt * ce) / se; dy = y - C[c, 1]
                    if dx * dx + dy * dy <= R * R: hit, kind, Y, Z = c, 1, y, zt; break
                    yf = C[c, 1] + np.sqrt(R * R - dx * dx); z = (yf * se - j) / ce
                    if z >= (k + (min(bv, .3) if k == 0 else 0.)) * T and z <= zt: hit, kind, Y, Z = c, 2, yf, z; break
                if hit >= 0: break
            if hit < 0: Y = j / se; Z = 0.
            # light: cast shadows and nearness of what lies above
            s = 0.; near = 0.
            for p in range(np_):
                a, n = first[p], count[p]
                ddx, ddy = X - C[a, 0], Y - C[a, 1]
                if ddx * ddx + ddy * ddy > (2.6 * R + n * T) ** 2: continue
                for k in range(n):
                    c = a + k; zz = (k + .5) * T
                    if zz <= Z + .01 and not (kind == 0): continue
                    if c == hit: continue
                    f = zz - Z; qx, qy = X + L[0] * f - C[c, 0], Y + L[1] * f - C[c, 1]
                    dist = np.sqrt(qx * qx + qy * qy); v = (R - dist) / (T * .35 + f * .25) + .5
                    v = min(max(v, 0.), 1.)
                    if v > s: s = v
                    if k * T - Z < T * 1.2:
                        dist = np.sqrt((X - C[c, 0]) ** 2 + (Y - C[c, 1]) ** 2)
                        g = np.exp(-max(dist - R, 0.) / (T * .5)) * (1. if k * T - Z < .3 * T else .55)
                        if g > near: near = g
            m = (1 - sh * s) * (1 - ao * near)
            if hit < 0:
                for q in range(3): im[j, i, q] *= m
                continue
            d = idx[hit]; dx, dy = X - C[hit, 0], Y - C[hit, 1]; ang = np.arctan2(dx, dy); own_ = 0
            if kind == 1:
                co, si = np.cos(turn[hit]), np.sin(turn[hit]); u, v = (dx * co - dy * si) / R, (dx * si + dy * co) / R
                a, b = int((u + 1) * .5 * 96), int((v + 1) * .5 * 96); a = min(max(a, 0), 95); b = min(max(b, 0), 95)
                rr = np.sqrt(dx * dx + dy * dy) / R
                if rr > .955: m *= bev[0] + bev[1] * (np.sin(ang) * L[0] + np.cos(ang) * L[1]) / nl
                for q in range(3): im[j, i, q] = faces[d, b, a, q] * m * shades[hit] + gloss * (1 - near)
            else:
                # texture angle: same turn as the face, so spots run over the edge
                t = int(((ang - turn[hit]) / 6.2831853 % 1.) * 256) % 256
                z = (Z / T) % 1.; v = abs(z - .5) * 2
                m *= wall * (1 - (1 - seam) * v ** 5) * (1 + lamb * (np.sin(ang) * L[0] + np.cos(ang) * L[1]) / nl) * (.8 + .2 * np.cos(ang))
                if z > 1 - bv * .7: m *= tb
                elif z < bv: m *= .35 + .65 * z / bv
                m *= 1 + grad * (z - .7)
                for q in range(3): im[j, i, q] = rims[d, t, q] * m * shades[hit] + gloss * .5
            if own[hit] > 0: lab[j, i] = own[hit]

def felt(r, h, w, x0, y0, s):
    """Printed cloth: letters, thick pale lines, coloured rings and discs, cards."""
    im = np.empty((h, w, 3), np.uint8); im[:] = hsv(r, s=r.uniform(0, 255), v=r.uniform(15, 140))
    size = s
    def P(k=1.1): return int(x0 + r.uniform(-k, k) * size), int(y0 + r.uniform(-k, k) * size)
    if r.random() < .55:
        c = colour(r).tolist(); q = int(r.uniform(.8, 1.9) * size); cv2.ellipse(im, P(.6), (q, int(q * r.uniform(.6, .95))), 0, 0, 360, c, -1, cv2.LINE_AA)
        if r.random() < .6: cv2.ellipse(im, P(.6), (q, int(q * r.uniform(.6, .95))), 0, 0, 360, (colour(r) if r.random() < .4 else hsv(r, s=20, v=235)).tolist(), int(size * r.uniform(.02, .12)), cv2.LINE_AA)
    for _ in range(r.integers(0, 8)):
        c = (hsv(r, s=r.uniform(0, 40), v=r.uniform(180, 250)) if r.random() < .5 else colour(r)).tolist(); k = r.integers(6)
        if k == 0: cv2.line(im, P(), P(), c, int(size * r.uniform(.02, .16)), cv2.LINE_AA)
        elif k == 1: cv2.ellipse(im, P(1.5), (int(r.uniform(.3, 2) * size), int(r.uniform(.3, 2) * size)), 0, 0, 360, c, int(size * r.uniform(.02, .12)), cv2.LINE_AA)
        elif k in (2, 3):
            z = r.uniform(.4, 2.4) * size / 30; t = ''.join(chr(r.integers(65, 91)) if r.random() < .85 else '.' for _ in range(r.integers(1, 4)))
            cv2.putText(im, t, P(.9), int(r.choice([0, 3, 4])), z, c, max(int(z * r.uniform(1, 6)), 1), cv2.LINE_AA)
        elif k == 4: cv2.fillPoly(im, [np.int32([P(), P(), P()])], c, cv2.LINE_AA)
        else: cv2.fillPoly(im, [np.int32(cv2.boxPoints((P(1.8), (size * 1.6, size * 2.2), float(r.uniform(0, 90)))))], hsv(r, s=8, v=r.uniform(220, 252)).tolist(), cv2.LINE_AA)
    return im.astype(np.float32)

def frame_to_crop(A, B, Z):
    """A, B: chip radius along two table directions, Z: one chip's height, all in frame px. Returns N (crop offset -> frame offset) and the face's half height in rows."""
    A, B, Z = (np.asarray(v, float) for v in (A, B, Z))
    Q = np.linalg.inv(np.outer(A, A) + np.outer(B, B)); g = Q @ Z; t = np.array([-g[1], g[0]]); t /= np.sqrt(t @ Q @ t); t *= 1 if t[0] > 0 else -1
    return np.c_[t / RW, -Z / STEP], STEP / np.sqrt(Z @ Q @ Z)

def cut(frame, c, N, bh, interp=cv2.INTER_LINEAR, step=1, border=cv2.BORDER_REPLICATE):
    """The normalised crop, face middle c at column 47.5, row FRONT - bh."""
    o = np.asarray(c) + N @ np.array([(step - 1) / 2 - (W - 1) / 2, (step - 1) / 2 - (FRONT - bh)])
    M = np.float32([[N[0, 0] * step, N[0, 1] * step, o[0]], [N[1, 0] * step, N[1, 1] * step, o[1]]])
    return cv2.warpAffine(frame, M, (W // step, H // step), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=border)

def values(r, n, k):
    out = []
    while len(out) < n: out += [int(r.integers(k))] * int(r.integers(1, n + 1))
    return out[:n]

def pile(r, n, R):
    """Middles of n chips, bottom to top, relative: small disorder plus whole parts shoved aside."""
    slop = 2 * R * r.choice([.004, .01, .02, .035], p=[.3, .35, .25, .1]); p = np.zeros((n, 2)); at = np.zeros(2); lean = r.normal(0, slop * .4, 2)
    shove = r.choice([0, .25, .6], p=[.3, .45, .25])
    for i in range(1, n):
        j = r.normal(0, slop, 2) + lean
        if r.random() < shove: a = r.uniform(0, 2 * np.pi); j = j + np.array([np.cos(a), np.sin(a)]) * 2 * R * r.uniform(.03, .25)
        q = np.hypot(*j); j *= min(1, .6 * R / max(q, 1e-6)); at = at + j
        q = np.hypot(*at); at *= min(1, .9 * R / max(q, 1e-6)); p[i] = at
    return p

def sample(seed, strip=False, nn=None):
    r = np.random.default_rng(seed); S = 2
    wide = r.uniform(52, 125); e = np.deg2rad(r.uniform(38, 67)); n = nn or int(r.choice(12, p=[.12, .19, .17, .15, .11, .08, .05, .04, .03, .03, .02, .01]) + 1)
    if wide > 105: S = 1.5
    Rf = wide / 2; R = Rf * S; T = 2 * R * RATIO * r.uniform(.74, 1.14); se, ce = np.sin(e), np.cos(e)
    base = pile(r, n, R); base -= base[-1]                                     # relative to the top chip
    # canvas: what the crop needs
    N, bh = frame_to_crop((Rf, 0), (0, Rf * se), (0, -2 * Rf * RATIO * ce))
    up = (FRONT - bh) * abs(N[1, 1]) + 6; down = (H - FRONT + bh) * abs(N[1, 1]) + 6; side = W / 2 * N[0, 0] + 6
    h, w = int((up + down) * S), int(2 * side * S); top = np.array([side * S + r.uniform(-1, 1), up * S + r.uniform(-1, 1)])
    cx = top[0]; cy = (top[1] + n * T * ce) / se                                 # table position of the top chip
    d0 = design(r); D = [d0] + [design(r, d0 if r.random() < .75 else None) for _ in range(2)]
    piles = [(base + (cx, cy), values(r, n, 3), 1)]
    foot = piles[0][0][0]
    for _ in range(r.choice([0, 1, 2], p=[.5, .32, .18])):
        for _ in range(8):
            a = r.uniform(0, 2 * np.pi); q = foot + np.array([np.cos(a), np.sin(a)]) * R * r.uniform(2.02, 3.); k = int(r.choice([1, 2, 3, 5, 8], p=[.45, .25, .1, .1, .1]))
            if q[1] > foot[1] and k > 1: k = 1 if r.random() < .8 else 2
            if all(np.hypot(*(q - P[0][0])) > 2.02 * R for P in piles): piles.append((q + pile(r, k, R), values(r, k, 3), 0)); break
    piles.sort(key=lambda P: -P[0][0, 1])
    C = np.concatenate([P[0] for P in piles]); idx = np.concatenate([P[1] for P in piles]).astype(np.int64)
    count = np.array([len(P[0]) for P in piles]); first = np.r_[0, np.cumsum(count)[:-1]]
    own = np.concatenate([np.arange(len(P[0]), 0, -1) * P[2] for P in piles]).astype(np.uint8)
    im = felt(r, h, w, top[0], top[1], R); lab = np.zeros((h, w), np.uint8)
    if r.random() < .5: im += cv2.resize(r.normal(0, r.uniform(1, 9), (h // 2, w // 2, 1)).astype(np.float32), (w, h))[..., None]
    a = r.uniform(0, 2 * np.pi); q = r.choice([r.uniform(0, .5), r.uniform(.3, 1.3)]); L = np.array([np.cos(a), np.sin(a)]) * q
    turn = r.uniform(0, 2 * np.pi, len(C)); shades = np.float64(r.normal(1, .04, len(C)))
    trace(im, lab, C, own, first, count, np.stack([d['face'] for d in D]), np.stack([d['rim'] for d in D]), idx, turn, float(R), float(T), se, ce, L,
          r.uniform(.15, .75), r.uniform(.1, .65), r.uniform(.25, .95), r.uniform(.45, 1.05), r.uniform(0, .4), r.uniform(0, 18), shades, np.array([r.uniform(.7, 1.2), r.uniform(0, .3)]), r.uniform(.02, .45), r.uniform(.8, 1.5), r.uniform(0, 1.1))
    fw, fh = int(w / S), int(h / S)
    im = cv2.GaussianBlur(im, (0, 0), S * r.uniform(.3, .95)); im = cv2.resize(im, (fw, fh), interpolation=cv2.INTER_AREA)
    if r.random() < .25: k = r.uniform(.5, .85); im = cv2.resize(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (fw, fh), interpolation=cv2.INTER_CUBIC)
    im = im * r.uniform(.7, 1.35) * r.uniform(.88, 1.12, 3).astype(np.float32) + r.uniform(0, 22)
    im = np.clip(im, 0, 255); g = r.uniform(.8, 1.25); im = (im / 255) ** g * 255
    im = im + r.normal(0, r.uniform(.1, 3), im.shape).astype(np.float32)
    if r.random() < .5: im = im + r.uniform(.3, 1.1) * (im - cv2.GaussianBlur(im, (0, 0), 1.))
    im = np.clip(im, 0, 255).astype(np.uint8)
    for _ in range(r.integers(1, 3)): im = cv2.imdecode(cv2.imencode('.jpg', im, [1, int(r.integers(45, 97))])[1], 1)
    rx, ry = w / fw, h / fh; c = np.array([(top[0] + .5) / rx - .5, (top[1] + .5) / ry - .5])
    # what the reader knows is a little off: middle, size, slant
    err = r.normal(0, wide * .012, 2) * (1, se); wide2 = wide * r.normal(1, .01); e2 = e + r.normal(0, .02); th = 2 * R / S * RATIO * np.cos(e2) * r.normal(1, .015)
    A, B, Z = np.array([wide2 / 2, 0]), np.array([r.normal(0, .02) * wide2 / 2, wide2 / 2 * np.sin(e2)]), np.array([r.normal(0, .05) * th, -th])
    N, bh = frame_to_crop(A, B, Z); c = c + err
    x = cut(im, c, N, bh)
    N2 = N * np.array([[rx], [ry]]); c2 = np.array([(c[0] + .5) * rx - .5, (c[1] + .5) * ry - .5])
    y = cut(lab, c2, N2, bh, cv2.INTER_NEAREST, 2, cv2.BORDER_CONSTANT)
    out = x, y, n, np.float32(bh)
    if strip:
        from old_synth import unroll
        out += (unroll(im, c, A, B, Z),)
    return out

def val(i): return sample(i, True)
if __name__ == '__main__':
    if sys.argv[1] == 'show':
        t = time.time(); G = [sample(i + 900) for i in range(24)]; print((time.time() - t) / 24)
        cm = np.uint8([[0, 0, 0]] + [cv2.cvtColor(np.uint8([[[k * 47 % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0] for k in range(12)])
        T = []
        for x, y, n, b in G:
            a = np.hstack([x, cv2.resize(cm[y], (W, H), interpolation=0)]); cv2.putText(a, str(n), (2, 14), 0, .5, (0, 255, 255), 1); T.append(a)
        cv2.imwrite('syn.png', cv2.resize(np.vstack([np.hstack(T[i:i + 8]) for i in (0, 8, 16)]), None, fx=1.3, fy=1.3))
    else:
        from multiprocessing import Pool
        N_, f0, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; v = len(sys.argv) > 4; t = time.time()
        X = np.lib.format.open_memmap(out + '_x.npy', 'w+', np.uint8, (N_, H, W, 3)); Y = np.lib.format.open_memmap(out + '_y.npy', 'w+', np.uint8, (N_, H // 2, W // 2)); n = np.zeros(N_, np.uint8); b = np.zeros(N_, np.float32); s = []
        with Pool(2) as p:
            for i, g in enumerate(p.imap(val if v else sample, range(f0, f0 + N_), 50)):
                X[i], Y[i], n[i], b[i] = g[:4]
                if v: s.append(g[4])
        np.savez(out + '.npz', n=n, b=b, **({'s': np.stack(s)} if v else {})); print(N_, time.time() - t)
