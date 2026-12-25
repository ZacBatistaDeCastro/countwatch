"""A network that sees a whole pile, slid chips included, and says how many chips there are and which pixels belong to each.

It was trained on drawn chips only (scripts/camera/count_chips/crops). The strip
network in bets.py errs the other way more often than not, so the two together
beat either.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

H, W, HALF, STEP, FRONT = 208, 96, 30.0, 6.0, 140.0         # the crop: rows, columns; px of a chip's radius, of a chip's height; row of the top chip's near edge
CHIP = 39.4
MODEL = Path(__file__).with_name("piles.onnx")
LIGHT = np.array([.2, .3, .4, .5, .62, .75, .88, 1, 1.15, 1.3, 1.5])


def cut_pile(frame, view, at) -> tuple[np.ndarray, float]:
    """The pile whose top face has its middle at pixel `at`, turned and stretched so that every camera shows it alike.
    Also half the height of the top face in the crop."""
    m = view.table(at)
    o, a, b, z = view.pixel([m, m + (CHIP / 2, 0, 0), m + (0, CHIP / 2, 0), m + (0, 0, view.thick)])
    a, b, z = a - o, b - o, z - o
    Q = np.linalg.inv(np.outer(a, a) + np.outer(b, b))      # the outline of the face is the ellipse p Q p = 1
    g = Q @ z
    across = np.array([-g[1], g[0]])
    across /= np.sqrt(across @ Q @ across) * (1 if across[0] > 0 else -1)
    half = STEP / np.sqrt(z @ Q @ z)
    N = np.c_[across / HALF, -z / STEP]
    corner = np.asarray(at) + N @ np.array([-(W - 1) / 2, half - FRONT])
    return cv2.warpAffine(frame, np.float32(np.c_[N, corner]), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), half


class PileNet:
    def __init__(self, model=MODEL, threads: int = 2):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])

    def __call__(self, crop, half) -> tuple[np.ndarray, np.ndarray]:
        """The probability of 1 to 12 chips, and for every pixel at half size that of background, top chip, second chip ..."""
        s, l = self.net.run(None, {"crop": crop.transpose(2, 0, 1)[None].astype(np.float32), "half": np.float32([half])})
        p, e = np.exp(s[0] - s[0].max()), np.exp(l[0] - l[0].max(0))
        return p / p.sum(), e / e.sum(0)


def values(crop, levels, n: int, faces, top: int, change: float = 6.0, rare={}) -> list[float]:
    """Values of the chips of a pile of n, bottom to top. The pixels of each chip vote for the rim that explains them best.

    faces: bets.Face list. top: which of them is the top chip.
    """
    lab = _lab(cv2.resize(crop, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    own = levels[1:n + 1] / np.maximum(levels[1:n + 1].sum(0), 1e-6) * (levels[0] < .5)
    lit = [[_lab(cv2.cvtColor(f.rim[0][None].astype(np.float32), cv2.COLOR_LAB2BGR) * 255 * s) for s in LIGHT] for f in faces]
    out = [faces[top].value]
    for k in range(1, n):
        w = own[k].ravel()
        i = np.flatnonzero(w >= .45)
        best: dict[float, float] = {}
        for f, colours in zip(faces, lit):
            for light, c in zip(LIGHT, colours):
                fit = 0.0
                if len(i) >= 3:
                    d = (((lab[i][:, None] - c[None]) * np.float32((.6, 1, 1))) ** 2).sum(-1)
                    # Neighbouring pixels say the same, so a chip has the weight of 25 at most.
                    fit = (w[i] * np.log((np.exp(-d / 162) * f.rim[1]).sum(1) + 1e-3)).sum() * min(1, 25 / w[i].sum())
                fit -= 1.5 * np.log(light / .75) ** 2 + (0 if f.value == out[-1] else (change if f.value > out[-1] else change + 1) + rare.get(f.value, 0))
                best[f.value] = max(best.get(f.value, -1e9), fit)
        out.append(max(best, key=best.get))
    return out[::-1]


def _lab(bgr):
    return cv2.cvtColor(np.clip(np.asarray(bgr, np.float32), 0, 255).reshape(-1, 1, 3) / 255, cv2.COLOR_BGR2LAB)[:, 0]
