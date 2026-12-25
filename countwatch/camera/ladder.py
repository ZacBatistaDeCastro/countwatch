"""Reads one stack as a whole: is it chips at all, was its reflection counted too, and how many are there if the picture is soft?

The stack is cut out of the photo as an upright column. The model says for every
row how likely it is the middle of a chip, or the line between two, and how thick
the chips are there. Chips in a stack are all equally thick, so the count is the
evenly spaced ladder that fits all rows best. On sharp stacks the other model's vote is
the better count to a chip or two, so it stands (see stacks.py).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).with_name("ladder.onnx")
WIDE, CHIP, TALLER = 128, 80.0, 2.0     # column width, chip width in it, and how much its height is stretched
# The column is read four times: chip width a little off, stack a little off centre, and mirrored.
VIEWS = ((1.0, 0.0, False), (1.0, 0.0, True), (1.1, .03, False), (.92, -.03, True))
SEAM, INSIDE, CHIP_BONUS, UNEVEN = .5, .1, .5, 12.0     # weights of the fit
SHARP = .65                             # below this mean score of the other model's vote the picture is soft, and the ladder counts better
FEWER = .75                             # on a sharp stack the ladder's count is used only when it is at most this share of the vote,
SURER = 3.0                             # and scores this much better: a reflection in a shiny table was read as more chips
MORE = 2                                # how many chips above the vote the ladder may go on a soft one
MOST = 30


class Ladder:
    def __init__(self, model=MODEL, threads: int = 2):
        import onnxruntime as ort
        if not Path(model).is_file():
            raise FileNotFoundError(f"the model file {model} is missing. Model files are kept out of the repository: "
                                    "see docs/PHOTO_SETUP.md for where to put them")
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])

    def read(self, photo, x: float, foot: float, top: float, w: float, voted: int, trust: float) -> tuple[np.ndarray | None, float]:
        """The lines between the chips in photo rows, foot first, or None if the voted count stands; and how much the column looks like chips (above 0 it does)."""
        maps, places = [], []
        for grow, aside, flip in VIEWS:
            im, place = _column(photo, x + aside * w, foot, top, w * grow, flip)
            maps.append(self.net.run(None, {"column": im.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0].astype(np.float64))
            places.append(place)
        k, up = places[0]
        rows = np.arange(maps[0].shape[1])
        mean = np.zeros_like(maps[0])
        for m, (k2, up2) in zip(maps, places):
            at = (((rows + .5) * 2 - up) / k * k2 + up2) / 2 - .5
            m = m.copy()
            m[4] += np.log(k / k2)
            mean += np.stack([np.interp(at, np.arange(m.shape[1]), v) for v in m]) / len(maps)
        one, lines = fits(maps[0])
        both = (one + fits(mean)[0]) / 2
        chips = float(both[1:].max())
        n = np.arange(len(both))
        both[(n < max(1, voted / 2 - 1)) | (n > voted + MORE)] = -np.inf
        count = int(both.argmax())
        mirrored = count <= FEWER * voted and both[count] - both[min(voted, MOST)] > SURER
        if count == voted or trust > SHARP and not mirrored:
            return None, chips
        return (lines(count) * 2 - up) / k, chips


def _column(photo, x, foot, top, w, flip):
    """An upright cut of one stack, and what turns photo rows into its rows."""
    kx = CHIP / w
    ky = TALLER * kx
    high = int(np.ceil(max((foot - top + 1.1 * w) * ky, 160) / 32) * 32)
    m = np.float32([[kx, 0, WIDE / 2 - kx * x], [0, ky, high - .32 * w * ky - ky * foot]])
    place = ky, float(m[1, 2])
    if kx < .7:
        s = kx / .9
        photo = cv2.resize(photo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        m[0, 0], m[1, 1] = kx / s, ky / s
    im = cv2.warpAffine(photo, m, (WIDE, high), flags=cv2.INTER_LINEAR if kx < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    return (im[:, ::-1] if flip else im), place


def _pitch(lines, rows):
    """How thick the chips are at every row, once a first ladder is known: all alike, or slowly changing in a tall stack."""
    thick = -np.diff(lines)
    line = np.polyfit((lines[1:] + lines[:-1]) / 2, thick, 1) if len(thick) > 7 else (0, np.median(thick))
    return np.clip(np.polyval(line, rows), .8 * np.median(thick), 1.25 * np.median(thick))


def fits(out, sub: int = 2):
    """Score of the best ladder for every count, and a function that gives the ladder of a count."""
    rows = np.arange(out.shape[1] * sub) / sub
    mid, seam, inside = (np.interp(rows, np.arange(out.shape[1]) + .5, np.clip(out[i], -6, 6)) for i in range(3))
    pitch = np.clip(np.exp(np.interp(rows, np.arange(out.shape[1]) + .5, out[4])) * 6, 2.4, 11)
    total = np.r_[0, np.cumsum(inside)] / sub
    ends = np.r_[seam, seam[-1]] * SEAM
    n = len(rows)
    b, size = np.meshgrid(np.arange(n + 1), np.arange(int(2.2 * sub), 12 * sub + 1), indexing="ij")
    low = np.minimum(b + size, n)
    centre = np.minimum(b + size // 2, n - 1)
    fixed = mid[centre] + CHIP_BONUS + INSIDE * (total[low] - total[b]) + ends[b]
    fixed[b + size > n] = -1e9

    def climb(pitch, most):
        """Best ladder of 0 to `most` chips whose top line is at each row, built up from the foot."""
        chip = fixed - UNEVEN * np.log(size / sub / pitch[centre]) ** 2
        best, back, scores = ends.copy(), [], [0.0]
        tops = [0]
        for _ in range(most):
            s = best[low] + chip
            j = s.argmax(1)
            best = s[np.arange(n + 1), j]
            back.append(low[np.arange(n + 1), j])
            scores.append(float(best.max()))
            tops.append(int(best.argmax()))

        def lines(count):
            at = tops[count]
            path = [at]
            for i in range(count - 1, -1, -1):
                at = int(back[i][at])
                path.append(at)
            return np.array(path[::-1]) / sub
        return np.array(scores), lines

    scores, lines = climb(pitch, MOST)
    for _ in range(3):
        best = int(scores.argmax())
        if best < 3:
            break
        scores, lines = climb(_pitch(lines(best), rows), MOST)
    return scores, lines
