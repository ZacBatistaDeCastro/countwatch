"""Train the small table reader on drawn pictures and save it as ONNX.

    python scripts/camera/train_reader.py --minutes 30 --decks art1.npz [art2.npz ...]

The network looks at a top-down picture of a table zone at 1.6 px per mm and marks
the centre of every corner index (rank, and which way is up) and of every chip
(colour). Needs torch; running the result does not.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import synth as S  # noqa: E402
from countwatch.camera.reader import STRIDE, PX_MM  # noqa: E402
from countwatch.count import RANKS  # noqa: E402

SIZE = 224
KEYS = [r + s for r in RANKS for s in S.SUITS]
# channels: index heat, 13 ranks, up x/y, offset x/y | chip heat, 6 colours, offset x/y | left or right corner
CHANNELS = 18 + 9 + 1


class Net(nn.Module):
    def __init__(self, w=24):
        super().__init__()
        def c(i, o, s=1, d=1, g=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, d, d, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.a = nn.Sequential(c(3, w, 2), c(w, w))
        self.b = nn.Sequential(c(w, 2 * w, 2), c(2 * w, 2 * w), c(2 * w, 2 * w))
        self.d = nn.Sequential(c(2 * w, 4 * w, 2), c(4 * w, 4 * w), c(4 * w, 4 * w, 1, 2), nn.Conv2d(4 * w, 2 * w, 1))
        self.e = nn.Sequential(c(4 * w, 3 * w), c(3 * w, 3 * w), nn.Conv2d(3 * w, CHANNELS, 1))
        with torch.no_grad():
            self.e[-1].bias[[0, 18]] = -4.0

    def forward(self, x):
        x = (x - 128) / 64
        b = self.b(self.a(x))
        d = F.interpolate(self.d(b), scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.e(torch.cat([b, d], 1))


def degrade(im, rng):
    """What a phone does to it: limited detail, blur, noise, light, colour, glare, compression."""
    h, w = im.shape[:2]
    f = rng.uniform(.5, 1.0) if rng.random() < .7 else 1.0
    if f < .98:
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if rng.random() < .5:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(.3, 1.1))
    if rng.random() < .15:
        n = int(rng.integers(3, 8))
        k = np.zeros((n, n), np.float32)
        t = rng.uniform(0, np.pi)
        cv2.line(k, (int(n / 2 - np.cos(t) * n / 2), int(n / 2 - np.sin(t) * n / 2)),
                 (int(n / 2 + np.cos(t) * n / 2), int(n / 2 + np.sin(t) * n / 2)), 1, 1)
        im = cv2.filter2D(im, -1, k / max(k.sum(), 1))
    if rng.random() < .35:                       # many cameras sharpen
        soft = cv2.GaussianBlur(im, (0, 0), rng.uniform(.8, 2))
        k = rng.uniform(.3, 1.6)
        im = cv2.addWeighted(im, 1 + k, soft, -k, 0)
    x = im.astype(np.float32)
    gx, gy = np.meshgrid(np.linspace(-1, 1, x.shape[1]), np.linspace(-1, 1, x.shape[0]))
    t = rng.uniform(0, 6.3)
    x *= (1 + rng.uniform(0, .35) * (gx * np.cos(t) + gy * np.sin(t)))[..., None].astype(np.float32)
    if rng.random() < .25:
        cx, cy, r = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(.15, .8)
        x += (rng.uniform(40, 230) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / r ** 2))[..., None].astype(np.float32)
    x *= np.exp(rng.normal(0, .07, 3)).astype(np.float32) * (rng.uniform(.3, 1.15) if rng.random() < .6 else 1)
    if rng.random() < .3:
        x = 255 * (np.clip(x, 0, 255) / 255) ** rng.uniform(.6, 1.6)
    x += rng.normal(0, rng.uniform(1, 11), x.shape).astype(np.float32)
    im = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < .6:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [1, int(rng.integers(25, 90))])[1], 1)
    return im if im.shape[0] == h else cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)


class Drawer:
    def __init__(self, decks, rng):
        self.rng, self.decks = rng, decks
        self.points = [S.index_points(d) for d in decks]
        self.felts = [S.felt(700, 700, rng) for _ in range(24)]
        for f in self.felts:                              # printed lines and lettering
            for _ in range(rng.integers(0, 24)):
                c = [(230, 230, 230), (60, 200, 230), (20, 20, 20)][rng.integers(3)]
                p, q = rng.integers(0, 700, 2), rng.integers(0, 700, 2)
                k = rng.integers(3)
                if k == 0:
                    cv2.line(f, tuple(map(int, p)), tuple(map(int, q)), c, int(rng.integers(1, 5)), cv2.LINE_AA)
                elif k == 1:
                    cv2.circle(f, tuple(map(int, p)), int(rng.integers(30, 90)), c, int(rng.integers(1, 5)), cv2.LINE_AA)
                else:
                    cv2.putText(f, "".join(rng.choice(list("AKQJ23456789100BCDEINOPSTUaeinostu  "), rng.integers(1, 12))),
                                tuple(map(int, p)), 2, rng.uniform(.4, 1.6), c, int(rng.integers(1, 4)), cv2.LINE_AA)
        self.chips = [(i, S.chip_sprite(c, rng)) for i, c in enumerate(S.CHIP_COLOURS) for _ in range(12)]
        self.backs = [S.card_back(i) for i in range(8)]

    def sample(self):
        rng = self.rng
        x, y = rng.integers(0, 700 - SIZE, 2)
        im = self.felts[rng.integers(len(self.felts))][y:y + SIZE, x:x + SIZE].copy()
        ids = np.zeros((SIZE, SIZE), np.uint8)
        mm = SIZE / PX_MM
        d = int(rng.integers(len(self.decks)))
        deck, pts = self.decks[d], self.points[d]
        marks, chips, ident = [], [], 0
        for _ in range(rng.choice([0, 1, 1, 2])):
            cx, cy, base = rng.uniform(10, mm - 10), rng.uniform(10, mm - 10), rng.uniform(0, 360) if rng.random() < .6 else rng.normal(0, 12)
            step = np.array([rng.uniform(12, 30), rng.uniform(-6, 26)]) * (1, 1 if rng.random() < .8 else -1)
            for j in range(rng.integers(1, 6)):
                ident += 1
                a = base + rng.normal(0, 5)
                t = np.deg2rad(base)
                o = step * j + rng.normal(0, 2.5, 2)
                px, py = cx + o[0] * np.cos(t) - o[1] * np.sin(t), cy + o[0] * np.sin(t) + o[1] * np.cos(t)
                if rng.random() < .06:
                    S.stamp(im, self.backs[rng.integers(8)], S.card_mask(), px, py, a, PX_MM, ids=ids, ident=ident)
                    continue
                k = KEYS[rng.integers(52)]
                S.stamp(im, deck[k], S.card_mask(), px, py, a, PX_MM, ids=ids, ident=ident)
                ux, uy, gh = pts[k]
                for flip in (0, 180):
                    for side in (1, -1) if getattr(deck, "four", False) else (1,):
                        marks.append((ident, RANKS.index(k[0]), px, py, a + flip, ux if side > 0 else S.CARD_W - ux, uy, gh, side))
        n = rng.choice([0, 0, 0, 3, 8])
        ox, oy = rng.uniform(0, mm - 40), rng.uniform(0, mm - 40)
        for j in range(n):
            ident += 1
            c, (art, mask) = self.chips[rng.integers(len(self.chips))]
            px, py = ox + (j % 4) * rng.uniform(39, 46), oy + (j // 4) * rng.uniform(39, 46)
            S.stamp(im, art, mask, px, py, rng.uniform(0, 360), PX_MM, ids=ids, ident=ident)
            chips.append((ident, c, px, py))
        if rng.random() < .35:
            S.hand(im, rng.uniform(0, mm), rng.uniform(0, mm), rng.uniform(0, 360), PX_MM, S.tone(rng), ids)
        g = SIZE // STRIDE
        heat = np.zeros((2, g, g), np.float32)
        keep = np.ones((2, g, g), np.uint8)
        cell = np.full((g, g), -1, np.int8)
        reg = np.zeros((5, g, g), np.float32)      # up x/y, side, offset x/y
        ccell, creg = cell.copy(), np.zeros((2, g, g), np.float32)

        def put(which, x, y, cells, value, offs, seen):
            u, v = x * PX_MM / STRIDE - .5, y * PX_MM / STRIDE - .5
            i, j = int(round(u)), int(round(v))
            if not (0 <= i < g and 0 <= j < g):
                return None
            if seen < .85:
                keep[which, max(j - 2, 0):j + 3, max(i - 2, 0):i + 3] = 0 if seen > .3 else keep[which, max(j - 2, 0):j + 3, max(i - 2, 0):i + 3]
                return None
            yy, xx = np.mgrid[max(j - 3, 0):min(j + 4, g), max(i - 3, 0):min(i + 4, g)]
            k = np.exp(-((xx - i) ** 2 + (yy - j) ** 2) / 1.6)
            h = heat[which, yy, xx]
            heat[which, yy, xx] = np.maximum(h, k)
            for jj in range(max(j - 1, 0), min(j + 2, g)):
                for ii in range(max(i - 1, 0), min(i + 2, g)):
                    cells[jj, ii] = value
                    offs[-2:, jj, ii] = u - ii, v - jj
            return i, j

        for who, r, px, py, a, ux, uy, gh, side in marks:
            t = np.deg2rad(a)
            c, s = np.cos(t), np.sin(t)
            dx, dy = ux - S.CARD_W / 2, uy - S.CARD_H / 2
            x, y = px + dx * c - dy * s, py + dx * s + dy * c
            q = np.array([[qx * c - qy * s + x, qx * s + qy * c + y] for qx in (-2.5, 0, 2.5) for qy in (-gh * .45, 0, gh * .45, gh * .8)])
            q = (q * PX_MM).astype(int)
            ok = ((q >= 0) & (q < SIZE)).all(1)
            seen = (ids[q[ok, 1], q[ok, 0]] == who).sum() / len(q)
            at = put(0, x, y, cell, r, reg, seen)
            if at:
                reg[:3, max(at[1] - 1, 0):at[1] + 2, max(at[0] - 1, 0):at[0] + 2] = np.float32([s, -c, side])[:, None, None]
        for who, c, px, py in chips:
            yy, xx = np.mgrid[-12:13:6, -12:13:6]
            q = (np.stack([px + xx.ravel(), py + yy.ravel()], 1) * PX_MM).astype(int)
            ok = ((q >= 0) & (q < SIZE)).all(1)
            put(1, px, py, ccell, c, creg, (ids[q[ok, 1], q[ok, 0]] == who).sum() / len(q))
        return degrade(im, rng), heat, keep, cell, reg, ccell, creg


_decks = None


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, seed, batch):
        self.seed, self.batch = seed, batch

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        cv2.setNumThreads(1)
        d = Drawer(_decks, np.random.default_rng([self.seed, w.id if w else 0]))
        while True:
            yield [torch.from_numpy(np.stack(v)) for v in zip(*(d.sample() for _ in range(self.batch)))]


def focal(p, t, keep):
    p = p.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = t > .99
    loss = torch.where(pos, -(1 - p) ** 2 * p.log(), -(1 - t) ** 4 * p ** 2 * (1 - p).log()) * keep
    return loss.sum() / pos.sum().clamp(min=1)


def loss_of(out, heat, keep, cell, reg, ccell, creg):
    total = focal(out[:, 0], heat[:, 0], keep[:, 0]) + focal(out[:, 18], heat[:, 1], keep[:, 1])
    out = out.permute(0, 2, 3, 1)
    m = cell >= 0
    if m.any():
        o, r = out[m], reg.permute(0, 2, 3, 1)[m]
        total = total + F.cross_entropy(o[:, 1:14], cell[m].long(), label_smoothing=.01) + F.l1_loss(o[:, 14:16], r[:, :2]) \
            + .5 * F.l1_loss(o[:, 16:18], r[:, 3:]) \
            + F.binary_cross_entropy_with_logits(o[:, 27], (r[:, 2] > 0).float())
    m = ccell >= 0
    if m.any():
        o = out[m]
        total = total + F.cross_entropy(o[:, 19:25], ccell[m].long()) + .5 * F.l1_loss(o[:, 25:27], creg.permute(0, 2, 3, 1)[m])
    return total


def main():
    global _decks
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--decks", nargs="*", default=[], help=".npz card art used for training, beside the drawn decks")
    ap.add_argument("--drawn", type=int, default=36)
    ap.add_argument("--fonts", help="folder of extra .ttf files to invent decks from")
    ap.add_argument("--resume")
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default=str(ROOT / "countwatch/camera/reader.onnx"))
    a = ap.parse_args()
    if a.fonts:
        S.EXTRA_FONTS[:] = sorted(map(str, Path(a.fonts).glob("*.ttf")))
    _decks = [S.drawn_deck(1000 + i) for i in range(a.drawn)]
    for p in a.decks:
        z = np.load(p)
        _decks += [{k: z[k] for k in z.files}] * max(1, a.drawn // 8)
    torch.manual_seed(0)
    net = Net(a.width)
    if a.resume:
        old, now = torch.load(a.resume), net.state_dict()
        for k, v in old.items():                          # an older model may have fewer outputs
            now[k][tuple(slice(0, n) for n in v.shape)] = v
        net.load_state_dict(now)
    print(sum(p.numel() for p in net.parameters()), "parameters")
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    data = iter(torch.utils.data.DataLoader(Stream(int(time.time()), 24), batch_size=None, num_workers=2, prefetch_factor=4))
    torch.set_num_threads(3)
    net = net.to(memory_format=torch.channels_last)
    start, step, run = time.time(), 0, []
    while (done := (time.time() - start) / 60 / a.minutes) < 1:
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 200) * (.5 * (1 + np.cos(np.pi * done)) + .01)
        x, *t = next(data)
        with torch.autocast("cpu", torch.bfloat16):          # twice as fast on recent processors
            y = net(x.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last))
        loss = loss_of(y.float(), *t)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        run.append(loss.item())
        step += 1
        if step % 200 == 0:
            print(f"{step} {(time.time() - start) / 60:.1f} min loss {np.mean(run[-200:]):.3f}", flush=True)
            torch.save(net.state_dict(), a.out + ".pt")
    torch.save(net.state_dict(), a.out + ".pt")
    net.eval()
    torch.onnx.export(net, torch.zeros(1, 3, SIZE, SIZE), a.out, input_names=["bgr"], output_names=["grid"], dynamo=False,
                      dynamic_axes={"bgr": {0: "n", 2: "h", 3: "w"}, "grid": {0: "n", 2: "h", 3: "w"}}, opset_version=17)


if __name__ == "__main__":
    main()
