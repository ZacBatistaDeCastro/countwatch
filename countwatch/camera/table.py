"""What the chips on this table look like and what they are worth.

The chip models find a chip whatever its colour, but know only a few colours by
name. A `Table` replaces the naming. It holds small cut-outs from the operator's
own photos, and a new chip gets the value of the cut-out it looks most like.
Nothing is trained, so one photo is enough to start.
"""

from __future__ import annotations

import base64
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

UNKNOWN = "?"
VIEWS = ("top", "side")             # lying flat seen from above, or the edge of a chip in a stack
TOP, TOP_CHIP = 61, 62.4            # px: size of a cut-out from above, and of the chip it was cut from
SIDE, SIDE_CHIP = (112, 9), 130.0   # px: the same for a chip's edge
GUESSES = {"top": 6, "side": 8}   # colours that each model knows by name
LIGHTS = .6, .8, 1.0, 1.25          # each photo is also remembered darker and brighter, as dark pictures look greyer
SURE = {"top": 2.5, "side": 3.0}    # a chip that differs less than this from a photo has that photo's value
CLEAR = 1.0, 2.0                    # in other light it may differ by so much more, if every other value is so much further off
ALIKE = .5                          # two values nearer than this cannot be told apart safely
KEEP = 24                           # cut-outs kept per value and view
_y, _x = np.mgrid[:TOP, :TOP] - TOP // 2
_DISC = _x ** 2 + _y ** 2 < 27 ** 2


@dataclass
class Look:
    """One chip in one photo."""
    patch: np.ndarray               # BGR
    guess: np.ndarray               # the model's own colour probabilities

    def __post_init__(self):
        self.colours = np.stack([colours(self.patch, g) for g in LIGHTS])


def cut(picture: np.ndarray, x: float, y: float, view: str) -> np.ndarray:
    """The chip at (x, y), in a picture already at the scale of that view."""
    return cv2.getRectSubPix(picture, (TOP, TOP) if view == "top" else SIDE, (float(x), float(y)))


def colours(patch: np.ndarray, light: float = 1.0) -> np.ndarray:
    """Which colours the chip has and how much of each, without how bright they are."""
    p = patch[_DISC] if patch.shape[0] == TOP else patch.reshape(-1, 3)
    lab = cv2.cvtColor(np.clip(p[None].astype(np.float32) * (light / 255), 0, 1), cv2.COLOR_BGR2LAB)[0]
    ab = np.clip((lab[:, 1:] + 88) / 8, 0, 21.99)
    h = np.histogram2d(ab[:, 0], ab[:, 1], bins=22, range=((0, 22), (0, 22)))[0].astype(np.float32)
    h = cv2.GaussianBlur(h, (7, 7), 1.6)
    return np.sqrt(h / h.sum()).ravel()


def colourless(im) -> bool:
    """A black and white picture, such as a camera's night mode gives."""
    small = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA).astype(int)
    return bool(np.percentile(small.max(2) - small.min(2), 99.9) < 8)       # one small chip is colour enough


def difference(seen: np.ndarray, guess: np.ndarray, look: Look) -> float:
    """0 for the same chip. The model's own guess tells white from black, which the colours alone do not."""
    doubt = .9 * look.guess + .1 / len(look.guess)
    return 10 * (1 - float((look.colours @ seen).max())) - math.log(float(guess @ doubt) + .02)


def name_of(value: float) -> str:
    return f"{value:g}"


@dataclass
class Table:
    looks: dict[str, dict[str, list[Look]]] = field(default_factory=dict)     # value, as text -> view -> looks
    deck: dict | None = None                                                  # "red" or "black" suit -> what was misread

    @property
    def values(self) -> dict[str, float]:
        return {n: float(n) for n in self.looks}

    def add(self, value: float, view: str, looks: list[Look]) -> None:
        if not (isinstance(value, (int, float)) and math.isfinite(value) and 0 < value <= 1e7):
            raise ValueError("a chip's value must be a number above 0")
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}")
        name = name_of(value)
        if float(name) != value:
            raise ValueError(f"the value {value} has too many digits")
        kept = self.looks.setdefault(name, {v: [] for v in VIEWS})[view]
        kept += looks
        if len(kept) > KEEP:
            kept[:] = [kept[int(i)] for i in np.linspace(0, len(kept) - 1, KEEP)]

    def remove(self, value: float) -> None:
        self.looks.pop(name_of(value), None)

    def has(self, view: str) -> bool:
        return any(v[view] for v in self.looks.values())

    def missing(self, view: str) -> list[str]:
        """Values that were not photographed this way."""
        return [n for n, v in self.looks.items() if not v[view]]

    def rank(self, patch: np.ndarray, guess: np.ndarray, view: str) -> list[tuple[float, str]]:
        """(difference, value) for every value, nearest first."""
        seen = colours(patch)
        out = []
        for name, views in self.looks.items():
            if views[view]:         # the nearest one alone: the others may show the chip in another light
                out.append((min(difference(seen, guess, k) for k in views[view]), name))
        return sorted(out)

    def name(self, patch, guess, view: str) -> str:
        near = self.rank(patch, guess, view)
        if not near:
            return UNKNOWN
        over = near[0][0] - SURE[view]
        lead = near[1][0] - near[0][0] if len(near) > 1 else 0
        return near[0][1] if over < 0 or (over < CLEAR[0] and lead > CLEAR[1]) else UNKNOWN

    def alike(self) -> list[tuple[str, str, str]]:
        """Pairs of values whose photos are too close to tell apart, with the view."""
        out = []
        for view in VIEWS:
            names = [n for n, v in self.looks.items() if v[view]]
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    apart = [_apart(k, self.looks[a][view], self.looks[b][view]) for k in self.looks[a][view]]
                    apart += [_apart(k, self.looks[b][view], self.looks[a][view]) for k in self.looks[b][view]]
                    if np.median(apart) < ALIKE:
                        out.append((a, b, view))
        return out

    def taken_for(self, looks: list[Look], name: str, view: str) -> str | None:
        """The other value that these chips plainly show, when `name` has photos already and they are nothing like them."""
        own = self.looks.get(name, {}).get(view)
        if not own or not looks:
            return None
        def far(others):
            return float(np.median([min(difference(k.colours[LIGHTS.index(1.0)], k.guess, q) for q in others) for k in looks]))
        rivals = [(far(v[view]), n) for n, v in self.looks.items() if n != name and v[view]]
        return min(rivals)[1] if rivals and min(rivals)[0] < SURE[view] and far(own) > min(rivals)[0] + CLEAR[1] else None

    def problems(self) -> list[str]:
        how = {"top": "from above", "side": "from the side"}
        out = [f"The {a} and {b} chips look almost the same {how[v]}. Bets with them may be misread." for a, b, v in self.alike()]
        for v in VIEWS:
            if self.has(v) and self.missing(v):
                out.append(f"No photo {how[v]} of: {', '.join(self.missing(v))}. Seen that way, those chips will be unknown or taken for another value.")
        return out + [f"Deck, {suit} suit: {n}" for suit, notes in (self.deck or {}).items() for n in notes]

    def to_dict(self) -> dict:
        def pack(k: Look) -> dict:
            return {"png": base64.b64encode(cv2.imencode(".png", k.patch)[1]).decode(), "guess": [round(float(g), 4) for g in k.guess]}
        return {"countwatch_table": 1, "deck": self.deck,
                "chips": [{"value": float(n), **{v: [pack(k) for k in views[v]] for v in VIEWS}} for n, views in self.looks.items()]}

    def save(self, path) -> None:
        path = Path(path)
        new = path.with_name(path.name + ".new")            # a crash or a full disk must not cost the old file
        new.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        os.replace(new, path)


def _apart(k: Look, own: list[Look], other: list[Look]) -> float:
    """How much nearer a chip is to its own kind than to the other."""
    seen = k.colours[LIGHTS.index(1.0)]
    return min(difference(seen, k.guess, q) for q in other) - min(difference(seen, k.guess, q) for q in own)


def load(path) -> Table:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["countwatch_table"] != 1:
            raise ValueError
        table = Table(deck=d["deck"])
        if table.deck is not None:
            table.deck = {suit: [str(n) for n in table.deck[suit]] for suit in ("red", "black") if suit in table.deck}
        for c in d["chips"]:
            for view in VIEWS:
                looks = []
                for k in c[view]:
                    patch = cv2.imdecode(np.frombuffer(base64.b64decode(k["png"]), np.uint8), cv2.IMREAD_COLOR)
                    if patch is None or patch.shape[:2] != ((TOP, TOP) if view == "top" else SIDE[::-1]):
                        raise ValueError
                    guess = np.array(k["guess"], np.float32)
                    if guess.shape != (GUESSES[view],) or not np.isfinite(guess).all() or guess.min() < 0:
                        raise ValueError
                    looks.append(Look(patch, guess))
                table.add(c["value"], view, looks)
            if not any(table.looks[name_of(c["value"])].values()):
                raise ValueError
    except (cv2.error, KeyError, TypeError, ValueError, AttributeError):
        raise ValueError(f"{path} is not a table file. Make one with: python -m countwatch setup") from None
    return table
